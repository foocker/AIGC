"""Compare protected TeX items in a rewritten chapter against the staged (index) version.

Usage: python scripts/check_protected.py chapters/seedance/m03.tex [more files...]
Exit code 1 if any protected item was lost or changed.
Protected: display math, math environments, labels, hyperref/href targets, verbatim blocks,
tables, figures, includegraphics, moduleinfo, network figures. Numbers in prose are reported
as warnings when their multiset shrinks.
"""
import re
import subprocess
import sys
from collections import Counter

PATTERNS = {
    "display-math": r"\\\[.*?\\\]",
    "math-env": r"\\begin\{(equation|align|aligned|gather|multline)\*?\}.*?\\end\{\1\*?\}",
    "label": r"\\label\{[^}]*\}",
    "hyperref-target": r"\\hyperref\[[^\]]*\]",
    "href-url": r"\\href\{[^}]*\}",
    "url": r"\\url\{[^}]*\}",
    "verbatim": r"\\begin\{verbatim\}.*?\\end\{verbatim\}",
    "table": r"\\begin\{(longtable|tabular)\}.*?\\end\{\1\}",
    "figure": r"\\begin\{figure\}.*?\\end\{figure\}",
    "graphics": r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}",
    "moduleinfo": r"\\moduleinfo\{[^\n]*",
    "network-figure": r"\\seedancenetworkfigure\{[^\n]*",
    "codepath": r"\\codepath\{[^}]*\}",
}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def items(text: str) -> dict:
    out = {}
    for name, pat in PATTERNS.items():
        out[name] = Counter(norm(m.group(0)) for m in re.finditer(pat, text, re.S))
    return out


def numbers(text: str) -> Counter:
    # Strip protected blocks first so numbers there are not double counted.
    for pat in PATTERNS.values():
        text = re.sub(pat, " ", text, flags=re.S)
    return Counter(re.findall(r"\d+(?:\.\d+)?", text))


def main(paths):
    sys.stdout.reconfigure(encoding="utf-8")
    bad = False
    for p in paths:
        rel = p.replace("\\", "/")
        old = subprocess.run(["git", "show", f":{rel}"], capture_output=True).stdout.decode("utf-8")
        new = open(p, encoding="utf-8").read()
        if not old:
            print(f"[skip] {rel}: no staged version")
            continue
        oi, ni = items(old), items(new)
        for name in PATTERNS:
            lost = oi[name] - ni[name]
            for k, c in lost.items():
                bad = True
                print(f"[LOST] {rel} {name} x{c}: {k[:160]}")
        nlost = numbers(old) - numbers(new)
        if nlost:
            print(f"[warn] {rel} numbers removed from prose: {dict(nlost)}")
        if not any(oi[n] - ni[n] for n in PATTERNS):
            print(f"[ok]   {rel}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
