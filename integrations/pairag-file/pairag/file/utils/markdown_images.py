"""Inline Markdown images in HTML conversions and webpage text."""

import re

# Each branch consumes plain text, an escape, or one balanced pair. An unmatched
# opener stops the match instead of scanning the rest of the line at each "![".
# Possessive runs also keep large data URLs out of the regex backtracking stack.
INLINE_IMAGE_PATTERN = re.compile(
    r"!\[(?:[^\[\]\\\n]++|\\.|\[[^\[\]\n]*+\])*+\]"
    r"\((?P<destination>(?:[^()\\\n]++|\\.|\([^()\n]*+\))*+)\)"
)

# Validate only the isolated destination. The path cannot consume the query.
IMAGE_URL_PATTERN = re.compile(
    r"https?://[^\s?]+\.(?:png|jpe?g|gif|bmp|svg|webp|tiff)(?:\?\S*)?",
    re.IGNORECASE,
)
