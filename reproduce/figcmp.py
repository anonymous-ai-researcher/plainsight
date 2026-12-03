"""Pixel comparison of two PDFs (first page, 100 dpi). Usage: figcmp.py a.pdf b.pdf -> prints max abs diff and share of differing pixels."""
import sys
import numpy as np
import pymupdf


def arr(p):
    pg = pymupdf.open(p)[0]
    pm = pg.get_pixmap(dpi=100)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n).astype(int), pg.rect


def compare(a, b):
    A, ra = arr(a)
    B, rb = arr(b)
    if A.shape != B.shape:
        return f"SIZE {ra.width:.1f}x{ra.height:.1f} vs {rb.width:.1f}x{rb.height:.1f}"
    d = np.abs(A - B)
    return "identical" if d.max() == 0 else f"DIFF max {d.max()} share {100 * (d.max(-1) > 8).mean():.3f}%"


if __name__ == "__main__":
    print(compare(sys.argv[1], sys.argv[2]))
