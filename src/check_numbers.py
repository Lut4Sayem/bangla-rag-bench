"""Check that every number in REPORT.md and README.md appears in some results/*.md file.

python -m src.check_numbers   # prints numbers not found; exit code 1 if any
Skipped: fenced code blocks, the References and Licenses sections (years, IDs, dates).
"""
import re
import sys

from src.utils import RESULTS, ROOT

NUM = re.compile(r"\d+(?:,\d{3})+(?:\.\d+)?|\d+\.\d+%?|\d+%|\b\d{3,}\b")
SKIP = ("## 9. References", "## Licenses", "## Credits")


def numbers(path):
    out, code, skip = [], False, False
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("```"):
            code = not code
            continue
        if line.startswith("## "):
            skip = line.startswith(SKIP)
        if not (code or skip):
            out += [(n, m) for m in NUM.findall(line.replace("CC BY 4.0", ""))]  # license, not a result
    return out


def main():
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in RESULTS.glob("*.md"))
    def found(m):  # whole number only: "0.80" must not match inside "0.800"
        return re.search(rf"(?<![\d.]){re.escape(m)}(?![\d]|\.\d)", corpus)

    missing = [(doc, n, m) for doc in ("REPORT.md", "README.md") for n, m in numbers(ROOT / doc) if not found(m)]
    for doc, n, m in missing:
        print(f"{doc}:{n}: {m}")
    print(f"{len(missing)} numbers not found in results/*.md")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
