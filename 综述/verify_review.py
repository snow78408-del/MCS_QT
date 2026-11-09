# -*- coding: utf-8 -*-
import re
import sys

from docx import Document

path = sys.argv[1]
doc = Document(path)
texts = [p.text for p in doc.paragraphs]
all_text = "\n".join(texts)
print("paragraphs:", len(texts))
print("tables:", len(doc.tables))
print("leftover tokens:", all_text.count("[["))
nums = set()
for m in re.finditer(r"\[(\d+(?:,\d+)*)\]", all_text):
    for n in m.group(1).split(","):
        nums.add(int(n))
print("citation numbers:", min(nums), "-", max(nums), "unique:", len(nums))
missing = [n for n in range(1, max(nums) + 1) if n not in nums]
print("missing numbers:", missing)
print("chars:", len(all_text))
heads = [t for t in texts if re.match(r"^\d\s+\S", t) or t == "参考文献"]
print("headings:")
for h in heads:
    print("  ", h)
for i, tb in enumerate(doc.tables):
    print("table", i + 1, "rows", len(tb.rows), "cols", len(tb.columns))
print("last paragraphs:")
for t in texts[-3:]:
    print("  ", t[:120])
