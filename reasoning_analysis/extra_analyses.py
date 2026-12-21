"""Follow-up analyses for the paper (2026-11-11), run after --stage convergence.

1. Permutation test: do same-vendor model pairs share wrong answers more than chance?
   Statistic = (same-vendor rate) - (cross-vendor rate), where a pair's rate is the share of
   problems on which both models were wrong, both queries executed, and the two results
   were identical. Null: within each problem, shuffle which model produced which outcome
   (keeps problem difficulty and answer-group structure, breaks the link to model identity).
2. Move-sequence edit distance: a sequence-aware complement to the move-mix JS divergence.
   Normalized Levenshtein distance between two traces' ordered move sequences, compared
   within problem for same- vs. different-answer pairs (same contrast as convergence.py).

Usage:  ../beaver-eval/Scripts/python.exe extra_analyses.py
Writes: outputs/tables/shared_wrong_permutation.csv, outputs/tables/move_sequence_contrasts.csv
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from src.convergence import within_instance_contrast

TABLES = Path(__file__).resolve().parent / "outputs" / "tables"
FAILED = {"exec_error", "timeout", "no_prediction"}


def vendor(m):
    return "openai" if m.startswith("gpt") else "anthropic"


def shared_wrong_rates(df, models):
    """df: one row per (instance_id, model) with columns ok (correct), ran, cluster."""
    same_k = same_n = cross_k = cross_n = 0
    for _iid, g in df.groupby("instance_id"):
        g = g.set_index("model")
        for a, b in itertools.combinations(models, 2):
            if a not in g.index or b not in g.index:
                continue
            ra, rb = g.loc[a], g.loc[b]
            if ra.ok or rb.ok or not ra.ran or not rb.ran:
                continue
            agree = int(ra.cluster == rb.cluster)
            if vendor(a) == vendor(b):
                same_k += agree
                same_n += 1
            else:
                cross_k += agree
                cross_n += 1
    return same_k / same_n, cross_k / cross_n, same_n, cross_n


def permutation_test(n_perm=5000, exclude=()):
    cl = pd.read_csv(TABLES / "convergence_answer_clusters_unescaped.csv")
    out = pd.read_csv(TABLES / "convergence_prediction_outcomes_unescaped.csv")
    df = cl.merge(out[["model", "instance_id", "error_type"]], on=["model", "instance_id"])
    df = df[~df.model.isin(exclude)]
    df["ok"] = df.correct.astype(bool)
    df["ran"] = ~df.error_type.isin(FAILED)
    models = sorted(df.model.unique())
    s, c, sn, cn = shared_wrong_rates(df, models)
    observed = s - c
    rng = np.random.default_rng(0)
    null = []
    cols = ["ok", "ran", "cluster"]
    for _ in range(n_perm):
        parts = []
        for _iid, g in df.groupby("instance_id"):
            g = g.copy()
            g[cols] = g[cols].values[rng.permutation(len(g))]
            parts.append(g)
        ps, pc, _, _ = shared_wrong_rates(pd.concat(parts), models)
        null.append(ps - pc)
    null = np.array(null)
    p = (1 + (null >= observed).sum()) / (1 + n_perm)
    return {"models": ",".join(models), "same_vendor_rate": s, "cross_vendor_rate": c,
            "same_vendor_pairs": sn, "cross_vendor_pairs": cn, "observed_diff": observed,
            "null_mean": null.mean(), "null_p95": np.percentile(null, 95), "p_one_sided": p, "n_perm": n_perm}


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def move_sequence_contrasts():
    labels = pd.read_csv(TABLES / "move_labels_per_sentence.csv")
    seqs = {k: g.sort_values("sentence_idx").predicted_move.tolist()
            for k, g in labels.groupby(["model", "instance_id"])}
    pairs = pd.read_csv(TABLES / "convergence_pairs_unescaped.csv")

    def dist(r):
        a, b = seqs.get((r.model_a, r.instance_id)), seqs.get((r.model_b, r.instance_id))
        if not a or not b:
            return np.nan
        return levenshtein(a, b) / max(len(a), len(b))

    rng = np.random.default_rng(0)

    def dist_shuffled(r, n=20):
        """Same, with each sequence's order shuffled: keeps length and move mix, drops order."""
        a, b = seqs.get((r.model_a, r.instance_id)), seqs.get((r.model_b, r.instance_id))
        if not a or not b:
            return np.nan
        return np.mean([levenshtein(rng.permutation(a).tolist(), rng.permutation(b).tolist())
                        / max(len(a), len(b)) for _ in range(n)])

    def len_gap(r):
        a, b = seqs.get((r.model_a, r.instance_id)), seqs.get((r.model_b, r.instance_id))
        if not a or not b:
            return np.nan
        return abs(len(a) - len(b)) / max(len(a), len(b))

    pairs["move_seq_edit"] = pairs.apply(dist, axis=1)
    pairs["move_seq_edit_shuffled"] = pairs.apply(dist_shuffled, axis=1)
    pairs["order_effect"] = pairs.move_seq_edit - pairs.move_seq_edit_shuffled
    pairs["length_gap"] = pairs.apply(len_gap, axis=1)
    rows = []
    for metric in ("move_seq_edit", "move_seq_edit_shuffled", "order_effect", "length_gap"):
        for name, ka, kb in [
            ("same_answer vs diff_answer (any)", ["both_correct", "both_wrong_same_answer"],
             ["both_wrong_diff_answer", "one_correct"]),
            ("same_vs_diff_answer (both wrong)", ["both_wrong_same_answer"], ["both_wrong_diff_answer"]),
            ("both_correct vs both_wrong", ["both_correct"], ["both_wrong_same_answer", "both_wrong_diff_answer"]),
        ]:
            rows.append({"metric": metric, "comparison": name,
                         **within_instance_contrast(pairs, metric, ka, kb)})
            if name.startswith("same_answer vs"):
                for label, sub in (("same-vendor pairs only", pairs[pairs.same_brand]),
                                   ("cross-vendor pairs only", pairs[~pairs.same_brand])):
                    rows.append({"metric": metric, "comparison": f"{name}, {label}",
                                 **within_instance_contrast(sub, metric, ka, kb)})
    same_v = pairs[pairs.same_brand].move_seq_edit.mean()
    cross_v = pairs[~pairs.same_brand].move_seq_edit.mean()
    rows.append({"metric": "move_seq_edit", "comparison": "mean, same-vendor pairs", "mean_diff": same_v})
    rows.append({"metric": "move_seq_edit", "comparison": "mean, cross-vendor pairs", "mean_diff": cross_v})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = pd.DataFrame([permutation_test(), permutation_test(exclude=("claude-haiku-4-5",))])
    res.to_csv(TABLES / "shared_wrong_permutation.csv", index=False)
    print(res.T.to_string())
    ms = move_sequence_contrasts()
    ms.to_csv(TABLES / "move_sequence_contrasts.csv", index=False)
    print(ms.to_string())
