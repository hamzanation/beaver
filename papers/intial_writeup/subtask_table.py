"""Numbers for the paper's subtask table (tab:subtasks), 2026-11-14.

Reads the judge caches written by eval/evaluate_subtasks.py:
  subtask_eval/            -- Study 1, original judge run (gpt-5.5-mini, per the author)
  subtask_eval_gpt6luna/   -- gpt-6-luna re-judge of Study 1 S2 and all Study 2 runs (--unescape)
Domain-knowledge recall is computed here, not by the benchmark: on problems with gold domain
knowledge, the share of gold predicates found among the query's extracted filters, after
stripping table prefixes and whitespace and counting a negated form (<>, !=) as present.

Usage (repo root):  beaver-eval/Scripts/python.exe papers/intial_writeup/subtask_table.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from utils.evaluate_extraction_subtasks import extract_predicates_from_evidence  # noqa: E402

F = ROOT / "eval" / "unified-output" / "fewshot"
GOLD = {q["id"]: q for q in json.load(open(ROOT / "data" / "dw" / "dev.json", encoding="utf-8"))}
STUDY1 = {s: sorted((F / "20260731").glob(f"*setting{s}-log-*")) for s in "012"}
STUDY2 = [F / "20261009_harness_fix" / "claude-haiku-4-5-beaver-dw-setting2-maxtok16k-log-20261009"] + \
         [d for d in sorted(F.glob("*setting2-log-2026090*")) if not d.name.startswith("claude-haiku")]
METRICS = ["table_retrieval_f1", "column_mapping_f1", "join_key_f1", "domain_knowledge_f1",
           "dk_recall", "query_decomposition_score"]


def norm(s):
    s = s.upper().strip()
    lhs = re.split(r"<>|!=|=|<|>", s)[0]
    if "." in lhs:
        s = s.split(".", 1)[1]
    return re.sub(r"\s+", "", s).replace("<>", "=").replace("!=", "=").replace('"', "'")


def run_scores(cache):
    rows = [json.load(open(p, encoding="utf-8")) for p in cache.glob("*.json")]
    ok = [r for r in rows if r["status"] == "success"]
    out = {}
    for k in METRICS[:4]:
        v = [r["scores"][k] for r in ok if r["scores"].get(k) is not None]
        out[k] = sum(v) / len(v)
    d = [r["scores"]["query_decomposition_score"] for r in ok if r["scores"].get("query_decomposition_score") is not None]
    out["query_decomposition_score"] = sum(d) / len(d) / 5
    rec = []
    for r in ok:
        gp = extract_predicates_from_evidence(GOLD[Path(r["sql_fn"]).stem].get("domain_knowledge", []))
        if gp:
            g = {norm(s) for s in gp}
            gen = {norm(s) for s in (r["extraction_output"] or {}).get("domain_knowledge", []) or []}
            rec.append(len(g & gen) / len(g))
    out["dk_recall"] = sum(rec) / len(rec)
    return out


def mean_over(runs, cache_name):
    per = [run_scores(r / cache_name) for r in runs]
    return {k: sum(p[k] for p in per) / len(per) for k in METRICS}, per


if __name__ == "__main__":
    cols = {f"S{s} (gpt-5.5-mini)": mean_over(STUDY1[s], "subtask_eval")[0] for s in "012"}
    cols["S2 (gpt-6-luna)"] = mean_over(STUDY1["2"], "subtask_eval_gpt6luna")[0]
    s2, per = mean_over(STUDY2, "subtask_eval_gpt6luna")
    cols["Study 2 (gpt-6-luna)"] = s2
    print(f"{'metric':28s}" + "".join(f"{c:>22s}" for c in cols))
    for k in METRICS:
        print(f"{k:28s}" + "".join(f"{cols[c][k]:22.2f}" for c in cols))
    print("\nStudy 2 per model (gpt-6-luna):")
    for r, p in zip(STUDY2, per):
        print(f"  {r.name.split('-beaver')[0]:18s}" + " ".join(f"{k[:6]}={p[k]:.2f}" for k in METRICS))
