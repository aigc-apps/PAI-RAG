from io import BytesIO
from time import perf_counter
from unittest.mock import Mock, patch

from bs4 import BeautifulSoup
from pairag.file.models.file_item import FileItem
from pairag.file.readers.html_reader import HtmlReader


def _convert_html_table(html: str):
    table = BeautifulSoup(html, "html.parser").find("table")
    return HtmlReader(file_store=None)._convert_table_to_pai_table(table)


def test_table_with_rowspan_and_colspan_stays_rectangular():
    pai_table, total_cols = _convert_html_table(
        """
        <table>
            <tr><th rowspan="2">Metric</th><th colspan="2">Values</th></tr>
            <tr><th>Current</th><th>Target</th></tr>
            <tr><td>Latency</td><td>10ms</td><td>8ms</td></tr>
        </table>
        """
    )
    assert total_cols == 3
    assert all(len(row) == total_cols for row in pai_table.data)
    assert pai_table.data[1] == ["Metric", "Current", "Target"]


def test_empty_table_converts_to_empty_row():
    pai_table, total_cols = _convert_html_table("<table></table>")

    assert total_cols == 0
    assert pai_table.data == [[]]


def test_colspan_only_table_stays_rectangular():
    pai_table, total_cols = _convert_html_table(
        """
        <table>
            <tr><th colspan="2">Name</th><th>Score</th></tr>
            <tr><td>Alice</td><td>A.</td><td>10</td></tr>
        </table>
        """
    )

    assert total_cols == 3
    assert pai_table.data == [
        ["Name", "Name", "Score"],
        ["Alice", "A.", "10"],
    ]


def test_later_row_can_expand_table_width():
    pai_table, total_cols = _convert_html_table(
        """
        <table>
            <tr><th>Name</th></tr>
            <tr><td>Alice</td><td>10</td><td>Active</td></tr>
        </table>
        """
    )

    assert total_cols == 3
    assert pai_table.data == [
        ["Name", "", ""],
        ["Alice", "10", "Active"],
    ]


def test_malformed_table_is_normalized_by_parser():
    pai_table, total_cols = _convert_html_table(
        """
        <table>
            <tr><th>Name<th>Score
            <tr><td>Alice<td>10
        </table>
        """
    )

    assert total_cols > 0
    assert all(len(row) == total_cols for row in pai_table.data)
    assert "Name" in pai_table.data[0][0]


def test_read_preserves_unclosed_image_markers_without_rescanning():
    text = "![" * 32768
    item = FileItem.from_file("test.html", BytesIO(f"<p>{text}</p>".encode()), "kb")
    reader = HtmlReader(file_store=None)

    start = perf_counter()
    (document,) = reader.read(item)
    assert perf_counter() - start < 2
    assert document.text == text


def test_read_replaces_only_supported_images():
    html = (
        '<p>start<img alt="a[b]" src="https://example.org/a(b).PNG?v=1">middle'
        '<img src="data:image/jpeg;base64,YWJj">end</p>'
    )
    item = FileItem.from_file("test.html", BytesIO(html.encode()), "kb", tenant_id="t")
    store = Mock()
    (document,) = HtmlReader(file_store=store).read(item)

    assert document.text == "startmiddleend"
    store.write.assert_called_once()
    saved = store.write.call_args.kwargs
    assert saved["file"].getvalue() == b"abc"
    assert saved["file_path"] == "kb/images/embedded_image_0.jpeg"
    assert saved["tenant_id"] == "t"


def test_image_replacements_preserve_unrelated_text_and_links():
    text = "![unfinished ![local](./a.png) [link](url) ![file](https://a/b.pdf) "
    reader = HtmlReader(file_store=None)
    result, images = reader._replace_image_paths(
        text + "![photo](https://a/b.webp?c=1)", "kb/{}", "t"
    )
    assert result == text
    assert images == []


@patch("pairag.file.readers.html_reader.get_image_from_url")
def test_captioned_images_are_replaced_in_place(download):
    download.return_value = BytesIO(b"photo"), "photo.jpg"
    captioner = Mock()
    captioner.extract_image.side_effect = ["a\nphoto", "embedded"]
    reader = HtmlReader(file_store=Mock(), image_caption_tool=captioner)
    result, images = reader._replace_image_paths(
        "![a](https://a/b.jpg?size=2)text![](data:image/png;base64,YWJj)", "kb/{}", "t"
    )
    download.assert_called_once_with("https://a/b.jpg?size=2")
    assert images == ["kb/photo.jpg", "kb/embedded_image_0.png"]
    assert (
        result
        == "\n![a photo](kb/photo.jpg)\ntext\n![embedded](kb/embedded_image_0.png)\n"
    )


def test_embedded_images_keep_size_and_count_limits(monkeypatch):
    from pairag.file.readers import html_reader

    monkeypatch.setattr(html_reader, "MAX_BASE64_IMAGE_SIZE", 3)
    monkeypatch.setattr(html_reader, "MAX_BASE64_IMAGE_COUNT", 1)
    store = Mock()
    reader = HtmlReader(file_store=store)
    oversized = "![](data:image/png;base64,YWJjZGVm)"
    valid = "![](data:image/png;base64,YWJj)"
    extra = "![](data:image/png;base64,ZGVm)"
    result, images = reader._replace_image_paths(
        oversized + valid + extra, "kb/{}", "t"
    )
    store.write.assert_called_once()
    assert images == ["kb/embedded_image_1.png"]
    assert result == extra
