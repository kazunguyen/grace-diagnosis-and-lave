"""LAVE and the comparison models on the Devign test split after removing functions whose commit also occurs in train.

The official Devign split is random by function, not by commit: 1,777 of the 2,732 test functions belong to a commit
that also has functions in the train split. Functions of one commit share vocabulary, identifiers, APIs and often the
label, so the SRC-34 base models (fitted on train) and every model built on them can look better on those functions
than on code from a new commit. This script repeats the model comparison of Chapter 5 (tables "kq_chinh" and
"kq_delta") on three subsets of the Devign test split:

    all            every test function (reproduces the Chapter 5 numbers)
    unseen_train   test functions whose commit_id does not occur in the frozen train manifest   (main robustness check)
    unseen_trval   test functions whose commit_id occurs in neither train nor validation        (stricter: LAVE and
                   PQVE are fitted on validation, so this also removes commits shared with their training data)

For each subset it reports AP, AUROC and MCC of LAVE, LAVE-47 (LAVE without the 102 interaction products), PQVE,
SUP-LR, B2 and B0, each at its own validation-selected threshold (no threshold is re-tuned on test), and the paired
deltas LAVE - X with the 95% CI of the paired group bootstrap of common.py (5,000 draws, seed 20261117,
groups = commit). ReVeal is not checkable: its frozen manifests carry no commit_id.

Run (from the repository root):
    python evaluating/model_comparison/models_by_commit.py [--output-dir DIR]
Writes <output-dir>/models_by_commit.json and models_by_commit.md
(default evaluating/results/pen1/model_comparison/).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import DRAWS, LABELS, METRICS, REPO, SEED, Comparison, load_scores, metrics, paired_delta  # noqa: E402

FREEZE = REPO / "GRACE/output/research_freeze_20261101"
DS = "devign"
# (display name, source, column). load_scores fills frames/thresholds for the sources named in a Comparison.
MODELS = [("LAVE", "step7", "P_post"),
          ("LAVE-47", "step8", "ABL_no_interaction_products"),
          ("PQVE", "pqve", "P_pre"),
          ("SUP-LR", "sup", "SUP_LR"),
          ("B2", "step7", "B2"),
          ("B0", "step7", "B0")]
SUBSETS = ("all", "unseen_train", "unseen_trval", "seen_train")


def manifest(split: str) -> list[dict]:
    with (FREEZE / DS / f"{split}_manifest.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> int:
    ap = argparse.ArgumentParser(description="Chapter 5 model comparison on Devign test by commit overlap")
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--output-dir", type=Path,
                    default=Path(__file__).resolve().parents[1] / "results" / "pen1" / "model_comparison")
    args = ap.parse_args()

    # Two Comparison specs are enough to make load_scores check and load every source we need.
    spec_main = Comparison(name="x", title="x", a=("step7", "P_post"), b=("sup", "SUP_LR"))
    frames, taus, lock7, lock_pqve = load_scores(spec_main, REPO / "LAVE/output/test", None, REPO / "PQVE/output/test",
                                                 REPO / "PQVE/output/model/pqve_weights.npz", args.labels.resolve())
    spec_abl = Comparison(name="y", title="y", a=("step7", "P_post"), b=("step8", "ABL_no_interaction_products"))
    f8, t8, _, _ = load_scores(spec_abl, REPO / "LAVE/output/test", REPO / "LAVE_Ablations/output/pen1",
                               REPO / "PQVE/output/test", REPO / "PQVE/output/model/pqve_weights.npz", args.labels.resolve())
    frames["step8:ABL_no_interaction_products"] = f8["step8:ABL_no_interaction_products"]
    taus[("step8", "ABL_no_interaction_products")] = t8[("step8", "ABL_no_interaction_products")]

    truth = pd.read_parquet(args.labels, columns=["id", "dataset", "split", "target_label", "group_id"],
                            filters=[("split", "==", "test"), ("dataset", "==", DS)])
    truth["id"] = truth["id"].astype(str)
    z = truth[["id", "target_label", "group_id"]]
    for name, source, col in MODELS:
        f = frames[f"step8:{col}" if source == "step8" else source]
        z = z.merge(f[f.dataset == DS][["id", col]].rename(columns={col: name}), on="id", validate="one_to_one")
    z = z.sort_values("id").reset_index(drop=True)
    if len(z) != len(truth):
        raise ValueError("test truth/prediction ID mismatch")

    train_commits = {r["commit_id"] for r in manifest("train") if r.get("commit_id")}
    val_commits = {r["commit_id"] for r in manifest("validation") if r.get("commit_id")}
    test_commit = {r["id"]: r.get("commit_id") for r in manifest("test")}
    commit = z.id.map(test_commit)
    if commit.isna().any():
        raise ValueError("some Devign test functions have no commit_id")
    in_train = commit.isin(train_commits).to_numpy()
    in_val = commit.isin(val_commits).to_numpy()
    masks = {"all": np.ones(len(z), bool), "unseen_train": ~in_train,
             "unseen_trval": ~in_train & ~in_val, "seen_train": in_train}

    tau = {name: taus[(source, col)][DS] for name, source, col in MODELS}
    out = {"title": "Chapter 5 model comparison on Devign test by commit overlap with train/validation",
           "dataset": DS, "definition": "delta = M(LAVE) - M(X) within each subset; MCC of every model at its own "
                                        "validation-selected threshold (not re-tuned on the subset)",
           "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "commit, paired"},
           "predictions_sha256": lock7["predictions_sha256"], "pqve_predictions_sha256": lock_pqve["predictions_sha256"],
           "tau": tau, "reveal": {"checkable": False, "reason": "frozen manifests carry no commit_id"}, "subsets": {}}

    md = ["# Devign test: models by commit overlap", ""]
    for sub in SUBSETS:
        s = z[masks[sub]]
        y, g = s.target_label.to_numpy(np.int8), s.group_id.astype(str).to_numpy()
        res = {"n": int(len(s)), "share": float(len(s) / len(z)), "groups": int(len(set(g))),
               "positive_rate": float(y.mean()),
               "metrics": {name: metrics(y, s[name].to_numpy(float), tau[name]) for name, _, _ in MODELS},
               "lave_minus": {}}
        for name, _, _ in MODELS[1:]:
            r = paired_delta(y, g, s["LAVE"].to_numpy(float), s[name].to_numpy(float), tau["LAVE"], tau[name])
            res["lave_minus"][name] = {"valid_bootstrap_draws": r["valid_bootstrap_draws"], "delta": r["delta"]}
        out["subsets"][sub] = res

        md += [f"## {sub}: n={res['n']} ({res['share']:.1%}), commits={res['groups']}, positive={res['positive_rate']:.1%}",
               "", "| Model | tau | AP | AUROC | MCC |", "|---|---|---|---|---|"]
        md += [f"| {n} | {tau[n]:.2f} | " + " | ".join(f"{res['metrics'][n][k]:.4f}" for k in METRICS) + " |"
               for n, _, _ in MODELS]
        md += ["", "| LAVE - X | dAP [CI] | dAUROC [CI] | dMCC [CI] |", "|---|---|---|---|"]
        for n, _, _ in MODELS[1:]:
            d = res["lave_minus"][n]["delta"]
            md.append(f"| {n} | " + " | ".join(f"{d[k]['value']:+.4f} [{d[k]['ci95'][0]:+.4f}; {d[k]['ci95'][1]:+.4f}]"
                                                for k in METRICS) + " |")
        md.append("")
        print(f"{sub}: n={res['n']}  " + "  ".join(
            f"{n} AUROC {res['metrics'][n]['AUROC']:.4f}" for n, _, _ in MODELS), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "models_by_commit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                                           encoding="utf-8")
    (args.output_dir / "models_by_commit.md").write_text("\n".join(md), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
