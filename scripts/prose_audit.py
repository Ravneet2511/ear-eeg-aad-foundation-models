"""Prose audit for LaTeX sections (write-my-paper s5 + natural-writing R1-R6 measures).

Usage: python scripts/prose_audit.py DIR [--json out.json] [--md out_dir]
Strips LaTeX to running prose (tables, figures, equations removed), then reports
per-file metrics. --md writes stripped prose as markdown for academic_diagnose.py.
"""
import json
import re
import statistics
import sys
from pathlib import Path

AVOID = ("delve crucial pivotal robust seamless seamlessly landscape tapestry underscore underscores "
         "underscoring showcase showcases notably furthermore moreover additionally ensure ensures "
         "leverage leveraging foster multifaceted holistic comprehensive intricate realm testament "
         "vibrant navigate streamline enhance enhances key challenge clearer dependable echoed matters "
         "practical prioritize quietly steady universally harness unlock elevate revolutionize myriad "
         "plethora cornerstone transformative meticulous vital importantly ultimately overall "
         "cutting-edge groundbreaking unprecedented innovative novel remarkable").split()
AVOID_PHRASES = ["in order to", "serves as", "stands as", "it is important to note", "it is worth",
                 "it should be noted", "not only", "plays a role", "highlight", "in conclusion",
                 "to sum up", "when it comes to", "state-of-the-art", "state of the art"]
HEDGES = "may might could perhaps possibly generally typically often tends likely".split()
CONNECTIVE_OPENERS = ("Furthermore Moreover Additionally Notably Importantly Ultimately Overall").split()


def strip_latex(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    for env in ["table", "table*", "figure", "figure*", "equation", "equation*", "align", "align*", "tabular"]:
        e = re.escape(env)
        t = re.sub(r"\\begin\{" + e + r"\}.*?\\end\{" + e + r"\}", " ", t, flags=re.S)
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\(sub)*section\*?\{([^}]*)\}", r"\n\n## \2.\n\n", t)
    t = re.sub(r"\\paragraph\{([^}]*)\}", r"\1. ", t)
    t = re.sub(r"\\(cite[tp]?|citealp|citeauthor|ref|eqref|label|autoref|url|href)\*?(\[[^\]]*\])*\{[^}]*\}", " [c] ", t)
    t = re.sub(r"\\(textbf|textit|emph|texttt|textsc|mbox|text)\{([^}]*)\}", r"\2", t)
    t = re.sub(r"\\(SI|si|num)\{([^}]*)\}(\{([^}]*)\})?", r"\2 \4", t)
    t = t.replace("~", " ").replace("\\%", "%").replace("--", "–").replace("---", "—")
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)
    t = re.sub(r"[{}]", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t


def sentences(prose):
    out = []
    for para in re.split(r"\n\s*\n", prose):
        para = para.strip()
        if not para or para.startswith("##"):
            continue
        para = re.sub(r"\b(e\.g|i\.e|et al|vs|Fig|Eq|cf|approx)\.", lambda m: m.group(0).replace(".", "§"), para)
        para = re.sub(r"(\d)\.(\d)", r"\1§\2", para)
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(])", para):
            s = s.replace("§", ".").strip()
            if len(s.split()) >= 2:
                out.append(s)
    return out


def numbers(text):
    return sorted(re.findall(r"\d+(?:\.\d+)?", text))


def audit(path):
    raw = Path(path).read_text(encoding="utf-8")
    prose = strip_latex(raw)
    ss = sentences(prose)
    lens = [len(s.split()) for s in ss]
    low = prose.lower()
    words = re.findall(r"[a-z][a-z-]*", low)
    avoid_hits = {w: words.count(w) for w in AVOID if words.count(w)}
    phrase_hits = {p: low.count(p) for p in AVOID_PHRASES if low.count(p)}
    commas = [len(re.findall(r",(?!\d{3})", s)) for s in ss]
    hedges = sum(words.count(h) for h in HEDGES)
    n = max(len(ss), 1)
    return {
        "file": Path(path).name,
        "words": len(words),
        "sentences": len(ss),
        "mean_len": round(statistics.mean(lens), 1) if lens else 0,
        "sd_len": round(statistics.pstdev(lens), 1) if lens else 0,
        "pct_8_20": round(100 * sum(8 <= l <= 20 for l in lens) / n, 1),
        "pct_gt45": round(100 * sum(l > 45 for l in lens) / n, 1),
        "pct_le6": round(100 * sum(l <= 6 for l in lens) / n, 1),
        "commas_per_sent": round(sum(commas) / n, 2),
        "pct_The_openers": round(100 * sum(s.startswith("The ") for s in ss) / n, 1),
        "em_dash": prose.count("—"),
        "en_dash_nonrange": len(re.findall(r"(?<![\d\]])\s?–\s?(?!\d)", prose)),
        "trailing_ing": len(re.findall(r", (?:giving|highlighting|showing|making|leading|suggesting|indicating|reflecting|yielding|resulting)\b", prose)),
        "hedges_per_150w": round(150 * hedges / max(len(words), 1), 2),
        "connective_openers": sum(s.split()[0].rstrip(",") in CONNECTIVE_OPENERS for s in ss),
        "avoid_words": avoid_hits,
        "avoid_phrases": phrase_hits,
        "_prose": prose,
        "_numbers": numbers(re.sub(r"\\(label|ref|cite[tp]?)\{[^}]*\}", "", raw)),
    }


def main():
    d = Path(sys.argv[1])
    files = sorted(d.glob("*.tex"))
    res = [audit(f) for f in files]
    if "--md" in sys.argv:
        od = Path(sys.argv[sys.argv.index("--md") + 1]); od.mkdir(parents=True, exist_ok=True)
        (od / "paper_prose.md").write_text("\n\n".join(r["_prose"] for r in res), encoding="utf-8")
    keys = [k for k in res[0] if not k.startswith("_") and k not in ("avoid_words", "avoid_phrases")]
    print("\t".join(keys))
    for r in res:
        print("\t".join(str(r[k]) for k in keys))
    for r in res:
        if r["avoid_words"] or r["avoid_phrases"]:
            print(r["file"], "AVOID:", r["avoid_words"], r["avoid_phrases"])
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        Path(out).write_text(json.dumps([{k: v for k, v in r.items() if k != "_prose"} for r in res], indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
