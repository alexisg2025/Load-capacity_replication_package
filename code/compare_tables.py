"""Compares two result tables (csv) cell by cell.

Text cells must be identical; numeric cells may differ by at most a relative tolerance (default 1e-9), which
absorbs the last-digit differences of floating-point arithmetic across platforms and BLAS libraries.
Exit status 0 if the tables agree, 1 otherwise.

JSON files are compared value by value with the same rule.

Usage:  python compare_tables.py <reference.csv|json> <new.csv|json> [relative_tolerance]
"""
import csv
import json
import sys


def _walk(x, y, tol, path="$"):
    if isinstance(x, dict) and isinstance(y, dict):
        if sorted(x) != sorted(y):
            return f"different keys at {path}"
        for k in x:
            m = _walk(x[k], y[k], tol, f"{path}.{k}")
            if m:
                return m
        return None
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            return f"different length at {path}"
        for i, (u, v) in enumerate(zip(x, y)):
            m = _walk(u, v, tol, f"{path}[{i}]")
            if m:
                return m
        return None
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        return None if abs(x - y) <= tol * max(1.0, abs(x)) else f"numeric value differs at {path}: {x} and {y}"
    return None if x == y else f"value differs at {path}"


def compare_json(fa, fb, tol=1e-9):
    with open(fa, encoding="utf-8") as f:
        a = json.load(f)
    with open(fb, encoding="utf-8") as f:
        b = json.load(f)
    m = _walk(a, b, tol)
    return (m is None), (m or "values agree within tolerance")


def compare(fa, fb, tol=1e-9):
    with open(fa, encoding="utf-8", newline="") as f:
        a = list(csv.reader(f))
    with open(fb, encoding="utf-8", newline="") as f:
        b = list(csv.reader(f))
    if len(a) != len(b) or a[:1] != b[:1]:
        return False, f"different shape or header ({len(a)} and {len(b)} rows)"
    diff, worst = 0, 0.0
    for ra, rb in zip(a[1:], b[1:]):
        if len(ra) != len(rb):
            return False, "rows of different length"
        for x, y in zip(ra, rb):
            if x == y:
                continue
            try:
                fx, fy = float(x), float(y)
            except ValueError:
                return False, f"text cell differs: {x!r} and {y!r}"
            rel = abs(fx - fy) / max(1.0, abs(fx))
            worst = max(worst, rel)
            diff += 1
            if rel > tol:
                return False, f"numeric cell differs beyond tolerance: {x} and {y}"
    return True, f"{diff} numeric cells differ, largest relative difference {worst:.1e}"


if __name__ == "__main__":
    fn = compare_json if sys.argv[1].endswith(".json") else compare
    ok, msg = fn(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e-9)
    print(("agree" if ok else "DIFFERENT") + f": {sys.argv[2]} ({msg})")
    sys.exit(0 if ok else 1)
