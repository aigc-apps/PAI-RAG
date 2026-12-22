from io import BytesIO
from time import perf_counter

from pairag.file.models.file_item import FileItem
from pairag.file.readers.markdown_reader import MarkdownReader

TEST_MARKDOWN_CONTENT = """
# Title

This is a test markdown file.

图片1:
![Image1](./image1.png)

图片2:
![Image2](www.baidu.com/image2.png)

图片3
![Image3](http://www.baidu.com/image3.png)


图片3
![Image4](https://1.com/image4.png)
"""

TEST_HTML_CONTENT = """
<html>
<head>
<title>Title</title>
</head>
<body>
<h1>Title</h1>
<p>This is a test html file.</p>
<img src="./image1.png" alt="Image1">
<img src="www.baidu.com/image2.png" alt="Image2">
<img src="http://www.baidu.com/image3.png" alt="Image3">
<img src="https://1.com/image4.png" alt="Image4">
<img src="https://1.com/image5.png">
</body>
</html>
"""


def test_markdown_reader_preserves_local_images():
    content = "![" * 32768 + "\n" + TEST_MARKDOWN_CONTENT + TEST_HTML_CONTENT
    item = FileItem.from_file("test.md", BytesIO(content.encode()), "kb")
    reader = MarkdownReader(file_store=None)
    start = perf_counter()
    (doc,) = reader.read(item)
    assert perf_counter() - start < 2
    assert doc.text.startswith("![" * 32768)
    assert "![Image1](./image1.png)" in doc.text
    assert "![Image2](www.baidu.com/image2.png)" in doc.text
    assert '<img src="./image1.png" alt="Image1">' in doc.text
    assert '<img src="www.baidu.com/image2.png" alt="Image2">' in doc.text
    assert "http://" not in doc.text
    assert "https://" not in doc.text
