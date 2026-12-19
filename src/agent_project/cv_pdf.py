"""Rasterize a bounded CV in a separate process (PDFium is not thread-safe)."""

import base64
import io
import json
import math
import sys

import pypdfium2 as pdfium


def render(raw):
    pages = []
    with pdfium.PdfDocument(raw) as document:
        if not 1 <= len(document) <= 3:
            raise ValueError
        for index in range(len(document)):
            page = document[index]
            width, height = page.get_size()
            if not all(math.isfinite(x) and 1 <= x <= 14400 for x in (width, height)):
                raise ValueError
            bitmap = page.render(scale=min(3, 2048 / max(width, height)))
            buf = io.BytesIO()
            bitmap.to_pil().convert("RGB").save(buf, "JPEG", quality=90)
            pages.append(base64.b64encode(buf.getvalue()).decode("ascii"))
            bitmap.close()
            page.close()
    return pages


if __name__ == "__main__":
    print(json.dumps(render(sys.stdin.buffer.read())))
