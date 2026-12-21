"""A 20-sentence blind check of the reasoning-move classifier (2026-11-11).

  make:   ../beaver-eval/Scripts/python.exe moves_check20.py make
          -> outputs/validation/moves_check20.csv          (label this; no predictions in it)
             outputs/validation/moves_check20_key.csv      (hidden predictions; don't open while labelling)
  score:  ../beaver-eval/Scripts/python.exe moves_check20.py score
          -> prints agreement and writes outputs/tables/moves_check20_agreement.csv

Sample: 2 sentences per predicted move for the 6 common moves, 2 each for the rare
`restate` and `self_correct` (which the earlier check found over-predicted), and 4 human
sentences, which were never validated before. 20 total. Rows are shuffled so the
order gives nothing away. Fill `human_label` with one of the 8 move names below.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.move_taxonomy import MOVES

OUT = Path(__file__).resolve().parent / "outputs"
SAMPLE = OUT / "validation" / "moves_check20.csv"
KEY = OUT / "validation" / "moves_check20_key.csv"


def make(seed=11):
    labels = pd.read_csv(OUT / "tables" / "move_labels_per_sentence.csv")
    labels = labels[labels.sentence.str.split().str.len() >= 4]  # skip fragments
    rng = np.random.default_rng(seed)
    models = labels[labels.model != "human"]
    human = labels[labels.model == "human"]
    if human.empty:
        raise SystemExit("No human rows in move_labels_per_sentence.csv -- run --stage human first.")
    picks = []
    for mv in MOVES:
        pool = models[models.predicted_move == mv]
        picks.append(pool.sample(n=min(2, len(pool)), random_state=int(rng.integers(1e9))))
    picks.append(human.sample(n=4, random_state=int(rng.integers(1e9))))
    s = pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)
    s.insert(0, "check_id", [f"c{i + 1:02d}" for i in range(len(s))])
    s["source"] = np.where(s.model == "human", "human", "model")
    s[["check_id", "source", "instance_id", "sentence"]].assign(human_label="").to_csv(SAMPLE, index=False)
    s[["check_id", "model", "instance_id", "sentence_idx", "predicted_move"]].to_csv(KEY, index=False)
    print(f"wrote {SAMPLE} ({len(s)} rows) and {KEY}")
    print("Valid labels:", ", ".join(MOVES))


def score():
    lab = pd.read_csv(SAMPLE).merge(pd.read_csv(KEY), on="check_id")
    lab = lab[lab.human_label.fillna("").str.strip() != ""]
    lab["human_label"] = lab.human_label.str.strip()
    bad = set(lab.human_label) - set(MOVES)
    if bad:
        raise SystemExit(f"Unknown labels: {bad}. Use one of: {MOVES}")
    from sklearn.metrics import cohen_kappa_score
    rows = []
    for name, sub in (("all", lab), ("model sentences", lab[lab.source == "model"]),
                      ("human sentences", lab[lab.source == "human"])):
        if len(sub):
            rows.append({"subset": name, "n": len(sub),
                         "raw_agreement": (sub.human_label == sub.predicted_move).mean(),
                         "kappa": cohen_kappa_score(sub.human_label, sub.predicted_move) if len(sub) > 1 else np.nan})
    for mv in ("restate", "self_correct"):
        sub = lab[lab.predicted_move == mv]
        rows.append({"subset": f"predicted {mv}", "n": len(sub),
                     "raw_agreement": (sub.human_label == mv).mean() if len(sub) else np.nan, "kappa": np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "tables" / "moves_check20_agreement.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
