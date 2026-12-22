from pathlib import Path
from time import perf_counter
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from tools.search import visit_webpage


def test_cleanup_preserves_unclosed_image_markers_without_rescanning():
    text = "![" * 32768
    start = perf_counter()
    result = visit_webpage.remove_images_and_links(text)
    assert perf_counter() - start < 2
    assert result == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a ![x[y]](https://a/b(c).jpg) \n\t b", "a b"),
        ("[a](url) ![x](local.png) ![](data:image/png;base64,YQ==)", "[a](url)"),
        ("![bad\ntext](url) ![ok](url)", "![bad text](url)"),
        ("![missing](url", "![missing](url"),
        ("![unfinished ![ok](url) after", "![unfinished after"),
    ],
)
def test_cleanup_images_and_whitespace(text, expected):
    assert visit_webpage.remove_images_and_links(text) == expected


@pytest.mark.asyncio
async def test_jina_readpage_with_captured_response():
    # Excerpt from https://r.jina.ai/https://github.com/aigc-apps/PAI-RAG
    raw = Path(__file__).with_name("jina_reader_excerpt.md").read_bytes()

    async def chunks(size):
        # Exercise the decoder across a split UTF-8 character.
        split = raw.index("为".encode()) + 1
        yield raw[:split]
        yield raw[split:]

    session = MagicMock()
    response = session.get.return_value.__aenter__.return_value
    response.status = 200
    response.charset = "utf-8"
    response.content.iter_chunked = chunks
    with patch.object(
        visit_webpage.HttpSessionShared,
        "ensure_session",
        AsyncMock(return_value=session),
    ):
        result = await visit_webpage.jina_readpage(
            "https://github.com/aigc-apps/PAI-RAG"
        )

    assert result == (
        "[](https://github.com/aigc-apps/PAI-RAG/blob/feature/docs/images/demo_compress.gif)"
        " ## 为什么选择 PAI-RAG？"
    )


@pytest.mark.asyncio
async def test_page_limit_stops_reading_before_cleanup(monkeypatch):
    monkeypatch.setattr(visit_webpage, "MAX_CLEANUP_CHARS", 4)

    async def chunks(size):
        yield "文档".encode()
        yield b"abc"
        pytest.fail("read past the cleanup limit")

    response = MagicMock(charset=None)
    response.content.iter_chunked = chunks
    assert await visit_webpage._read_page_text(response) == "文档ab"
    assert visit_webpage.remove_images_and_links("文档abc") == "文档ab"
