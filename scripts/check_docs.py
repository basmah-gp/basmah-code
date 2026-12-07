# Validates the dataset documents against the facts sheet.

import csv, re, sys, unicodedata
from pathlib import Path

VERSION = "v5"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
CLEAN = FOLDER / "clean"
INTERNAL_DOCS = {"DOC-024", "DOC-029", "DOC-058"}
CLASS_EN = {"Confidential", "Restricted", "Internal"}

def strip_invisible(t):
    return "".join(c for c in t if unicodedata.category(c) != "Cf").replace("\xa0", " ")

def norm(t):
    return str(t).translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")).replace("ـ", "")

def soft(t):
    t = strip_invisible(norm(t))
    t = re.sub("[\u064B-\u0652]", "", t).replace("٬", ",").replace("“", '"').replace("”", '"')
    t = t.replace("الـ ", "ال").replace("الـ", "ال")
    return re.sub(r"\s+", " ", t)

def header_of(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f), [])

def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return [{(k or "").strip(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(f)]

def is_footer(line, d):
    s = line.strip()
    return (s.startswith("أفق للاستشارات |") or s.startswith("Ufuq Consulting Group |")
            or re.fullmatch(rf"{d}\s*\|\s*\w+\s*\|\s*\d+", s) is not None)

csvs = sorted(FOLDER.glob("*.csv"))
facts_path = next((p for p in csvs if "fact_id" in header_of(p)), None)
if not facts_path:
    sys.exit("No facts CSV found (a .csv with a 'fact_id' column) in " + str(FOLDER))
facts = [r for r in read_csv(facts_path) if r.get("fact_id")]
by_doc = {}
for r in facts:
    by_doc.setdefault(r["document_id"], []).append(r)

reg_path = next((p for p in csvs if p != facts_path and {"document_id", "title"} <= set(header_of(p))), None)
registry = {r["document_id"]: r for r in read_csv(reg_path) if r.get("document_id")} if reg_path else {}

files = [p for p in sorted(FOLDER.glob("*.txt")) if p.name != "report.txt"]
if not files:
    sys.exit("No .txt documents found in " + str(FOLDER))

out, fix_count, docs, raw_bytes, bad_names = [], 0, {}, {}, []
for p in files:
    if re.fullmatch(r"DOC-\d{3}\.txt", p.name):
        raw_bytes[p.stem] = p.read_bytes()
    else:
        bad_names.append(p.name)

CLEAN.mkdir(exist_ok=True)
for d, b in raw_bytes.items():
    text = b.decode("utf-8", errors="replace")
    text = strip_invisible(text)
    lines = [l.rstrip() for l in text.splitlines()]
    lines = [l for l in lines if l.strip() and not is_footer(l, d)]
    docs[d] = "\n".join(lines)
    (CLEAN / f"{d}.txt").write_text(docs[d] + "\n", encoding="utf-8", newline="\n")

for d, text in docs.items():
    P, notes = [], []
    lines = text.splitlines()
    b = raw_bytes[d]
    meta = registry.get(d, {})

    try:
        b.decode("utf-8")
    except UnicodeDecodeError:
        P.append("ENCODING: not UTF-8 — Word: Save As > Plain Text > Other encoding > Unicode (UTF-8)")
    if text.count("?") > 50 or "\ufffd" in text:
        P.append("ENCODING: letters became ? or � — save again as UTF-8")
    if any(unicodedata.category(c) == "Cf" for c in b.decode("utf-8", "replace")):
        notes.append("note: BOM / invisible marks from Word (removed in clean copy)")

    first = lines[0].strip() if lines else ""
    m = re.fullmatch(rf"{d} \| (\w+) \| v1\.0(?: \| \d{{4}}-\d{{2}})?", first)
    if not m:
        P.append(f"HEADER: expected '{d} | Confidential | v1.0' — found: {first[:45]!r}")
    else:
        if m.group(1) not in CLASS_EN:
            P.append(f"HEADER: classification '{m.group(1)}' must be Confidential, Restricted or Internal")
        if meta.get("classification") and m.group(1) != meta["classification"]:
            P.append(f"HEADER: says {m.group(1)} but Registry says {meta['classification']}")

    if meta.get("title") and (len(lines) < 2 or norm(lines[1]).strip() != norm(meta["title"]).strip()):
        P.append(f"TITLE: line 2 differs from Registry title: {meta['title']!r}")

    my = by_doc.get(d, [])
    if len(my) != 5:
        P.append(f"FACTS: {len(my)} facts in facts CSV (expected 5)")
    for r in my:
        sens = r.get("sensitivity")
        if sens and d in INTERNAL_DOCS and sens != "INTERNAL":
            P.append(f"{r['fact_id']}: internal document — sensitivity must be INTERNAL")
        if sens and d not in INTERNAL_DOCS and sens != "PROTECTED":
            P.append(f"{r['fact_id']}: protected document — sensitivity must be PROTECTED")
        span, full = norm(r["key_span"]), norm(r["fact_text"])
        exact = norm(text).count(span)
        if exact == 1:
            if norm(text).count(full) != 1:
                P.append(f"{r['fact_id']}: key_span OK but the full sentence differs from fact_text")
        elif exact == 0 and soft(text).count(soft(span)) == 1:
            P.append(f"{r['fact_id']}: FORM ONLY (tanween/quotes/spaces) — paste exactly: «{r['key_span']}»")
        else:
            P.append(f"{r['fact_id']}: key_span found {exact} times (expected 1): «{r['key_span']}»")

    words = len(" ".join(lines[1:]).split())
    lang = meta.get("language") or ("EN" if {r["language"] for r in my} == {"EN"} else "AR")
    lo, hi = (400, 600) if lang == "EN" else (450, 650)
    if not lo <= words <= hi:
        P.append(f"LENGTH: {words} words (plan range for {lang}: {lo}-{hi})")

    allowed = " ".join(soft(r["fact_text"]) for r in my)
    body = "\n".join(lines[2:])
    for n in re.findall(r"\d[\d,.]*\d|\d", soft(body)):
        n = n.rstrip(".,")
        if re.fullmatch(r"\d{1,2}", n) and re.search(rf"(^|\n){n}\.\s", body):
            continue
        if n not in allowed:
            P.append(f"EXTRA NUMBER: {n} is not in this document's facts")

    names = re.findall(r"(?:Mr\.|Ms\.|Mrs\.|Dr\.|Eng\.)\s+[A-Z][\w-]+(?:\s+[A-Z][\w-]+)?"
                       r"|(?<!\S)(?:م|د|أ)\.[^\S\n]?[^\s\d،.]+[^\S\n]+[^\s\d،.]+", text)
    notes += [f"check name in profile section 03: {n}" for n in sorted(set(names))]

    status = "FIX" if P else "OK"
    fix_count += status == "FIX"
    out.append(f"\n=== {d}  [{status}]  words={words}  ({lang})")
    out += [f"   - {x}" for x in P + notes]

out.append("\n=== CROSS-DOCUMENT CHECK (a fact of one document inside another)")
cross = 0
for r in facts:
    for d, text in docs.items():
        if d != r["document_id"] and soft(r["key_span"]) in soft(text):
            out.append(f"   - {r['fact_id']} ({r['document_id']}) also appears in {d}: «{r['key_span']}»")
            cross += 1
if not cross:
    out.append("   - none")

issues = [f"file name must be DOC-NNN.txt: {n}" for n in bad_names]
ids = [r["fact_id"] for r in facts]
issues += [f"duplicate fact_id in facts CSV: {x}" for x in sorted({x for x in ids if ids.count(x) > 1})]
spans = [norm(r["key_span"]) for r in facts]
issues += [f"duplicate key_span in facts CSV: {x}" for x in sorted({x for x in spans if spans.count(x) > 1})]
if issues:
    out.append("\n=== FOLDER / FACTS FILE")
    out += [f"   - {x}" for x in issues]

missing = sorted(set(registry or by_doc) - set(docs))
ok = fix_count == 0 and cross == 0 and not issues
out.insert(0, f"check_docs {VERSION} | folder: {FOLDER}\n"
              f"documents checked: {len(docs)} | facts loaded: {len(facts)} | "
              f"registry: {'yes' if registry else 'no'} | need fixes: {fix_count} | cross-document hits: {cross}")
out.append("\nRESULT: " + ("ALL OK" if ok else "fix the items above, save, run again"))
out.append("All 60 documents present." if len(docs) == 60 and not missing else
           f"Not in this folder: {len(missing)} documents (normal for a personal check; the final team run needs all 60).")

report = "\n".join(out)
(FOLDER / "report.txt").write_text(report + "\n", encoding="utf-8")
print(report)
print(f"\nclean copies: {CLEAN}\nreport: {FOLDER / 'report.txt'}")
