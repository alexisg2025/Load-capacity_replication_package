"""Compares the text of two Word files written by r07: every paragraph and every table cell, in order.

Usage:  python compare_docx.py <reference.docx> <new.docx>
"""
import sys
from docx import Document


def content(path):
    d = Document(path)
    body = []
    for el in d.element.body.iterchildren():
        tag = el.tag.split("}")[1]
        if tag in ("p", "tbl"):
            body.append("".join(t.text or "" for t in el.iter() if t.tag.endswith("}t")))
    return body


if __name__ == "__main__":
    a, b = content(sys.argv[1]), content(sys.argv[2])
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(a) != len(b) or diff:
        print(f"DIFFERENT: {sys.argv[2]} ({len(a)} and {len(b)} blocks; first difference at block {diff[0] if diff else min(len(a), len(b))})")
        sys.exit(1)
    print(f"agree: {sys.argv[2]} ({len(a)} blocks with identical text)")
