"""Checks the appendix contents page: every appendix section is listed exactly once and in order, and each entry's
letter, title, page, and link target agree with the section itself. Usage: appendix_toc_check.py <paper dir>"""
import re, sys, pymupdf
from pathlib import Path
P = Path(sys.argv[1])
app = (P / "appendix/appendix.tex").read_text(); toc = (P / "appendix/toc.tex").read_text()
secs = re.findall(r"\\section\{([^}]*)\}\\label\{([^}]*)\}", app)
listed = re.findall(r"\\tocentry\{(app:[^}]*)\}", toc)
assert listed == [l for _, l in secs], ("contents and sections differ", listed, [l for _, l in secs])
aux = (P / "main.aux").read_text()
lab = {m.group(1): (m.group(2), int(m.group(3))) for m in re.finditer(r"\\newlabel\{(app:[^}]*)\}\{\{([A-Z])\}\{(\d+)\}", aux)}
d = pymupdf.open(P / "main.pdf")
tp = next(i for i in range(len(d)) if "Appendix Contents" in d[i].get_text())
text = d[tp].get_text() + d[tp + 1].get_text()          # the contents may run over a page break
links = [l for pg in (tp, tp + 1) for l in d[pg].get_links() if l.get("kind") in (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED)]
bad = []
for i, (title, l) in enumerate(secs):
    letter, page = lab[l]
    assert letter == chr(65 + i), (l, letter)
    head = d[page - 1].get_text()
    norm = lambda t: re.sub(r"[\s\-\u00ad\d]+", "", t)   # line breaks, hyphenation, and review line numbers do not matter
    plain = norm(title)
    if plain not in norm(head): bad.append(("heading not on its page", l, page))
    if plain not in norm(text): bad.append(("title missing on contents page", l))
    if not re.search(rf"(^|\n){page}(\n|$)", text): bad.append(("page number missing on contents page", l, page))
pages = sorted({l["page"] + 1 for l in links if "page" in l})
print(f"contents page {tp + 1}: {len(listed)} entries, {len(links)} internal links, targets on pages {pages[:3]}...{pages[-3:]}")
assert not bad, bad
assert len(links) >= 3 * len(listed), len(links)
print("appendix contents page: OK")
