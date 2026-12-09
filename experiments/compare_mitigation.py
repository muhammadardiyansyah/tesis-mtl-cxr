"""Perbandingan berpasangan mitigasi srcneg vs MTL v2 pada data eksternal TBC.

Rencana: experiments/ANALYSIS_PLAN.md bagian 14 (P14-A dan P14-B), dikunci 9 Des 2026.

Masukan:
  --new-pred   external_predictions.csv dari evaluate_external.py untuk run srcneg
  --old-pred   external_predictions.csv 20 Nov 2026 yang memuat kolom p_resnet18_mtl_frontal_v2_s*
  --eval-dir   folder evaluasi yang berisi <run>/<run>_frozen_thresholds.json untuk kedua jenis run
Keluaran: compare_srcneg_vs_v2_external.json dan .csv di --out-dir.

Kedua berkas prediksi dicocokkan per case_id; skrip berhenti bila himpunan kasus atau labelnya
berbeda. Threshold yang dipakai adalah threshold beku validation internal masing-masing run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_run import BOOTSTRAP_SEED, cluster_weights, delong_paired  # noqa: E402

SEEDS = (42, 43, 44)
NEW = "resnet18_mtl_frontal_srcneg_v1_s{}"
OLD = "resnet18_mtl_frontal_v2_s{}"


def threshold(eval_dir: Path, run: str) -> float:
    path = eval_dir / run / f"{run}_frozen_thresholds.json"
    return float(json.loads(path.read_text())["thresholds"]["tuberculosis"])


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Uji McNemar eksak dua sisi pada pasangan diskordan."""
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(a_only, n, 0.5).pvalue)
    return {"new_correct_only": a_only, "old_correct_only": b_only, "p_value": p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-pred", required=True)
    ap.add_argument("--old-pred", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iterations", type=int, default=1000)
    args = ap.parse_args()
    eval_dir, out = Path(args.eval_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    new = pd.read_csv(args.new_pred)
    old = pd.read_csv(args.old_pred)
    keep_old = ["case_id", "label"] + [f"p_{OLD.format(s)}" for s in SEEDS]
    merged = new.merge(old[keep_old], on="case_id", how="inner", suffixes=("", "_old"))
    if len(merged) != len(new) or len(merged) != len(old):
        raise SystemExit(f"Himpunan kasus berbeda: new={len(new)}, old={len(old)}, cocok={len(merged)}")
    if not (merged["label"] == merged["label_old"]).all():
        raise SystemExit("Label eksternal berbeda antara kedua berkas prediksi.")

    y = merged["label"].to_numpy().astype(int)
    groups = merged["case_id"].to_numpy()
    rows, report = [], {"plan": "experiments/ANALYSIS_PLAN.md bagian 14", "n": int(len(y)),
                        "positive": int(y.sum()), "seeds": {}}
    for s in SEEDS:
        a_run, b_run = NEW.format(s), OLD.format(s)
        pa, pb = merged[f"p_{a_run}"].to_numpy(), merged[f"p_{b_run}"].to_numpy()
        ta, tb = threshold(eval_dir, a_run), threshold(eval_dir, b_run)

        rng = np.random.default_rng(BOOTSTRAP_SEED)
        diffs = [roc_auc_score(y, pa, sample_weight=w) - roc_auc_score(y, pb, sample_weight=w)
                 for w in cluster_weights(groups, rng, args.iterations)]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        dl = delong_paired(y, pa, pb)

        ya, yb = pa >= ta, pb >= tb
        neg, pos = y == 0, y == 1
        spec_a, spec_b = float((~ya[neg]).mean()), float((~yb[neg]).mean())
        sens_a, sens_b = float(ya[pos].mean()), float(yb[pos].mean())
        res = {
            "threshold_new": ta, "threshold_old": tb,
            "auc_new": float(roc_auc_score(y, pa)), "auc_old": float(roc_auc_score(y, pb)),
            "auc_diff": float(dl["difference"]), "auc_diff_ci95": [float(lo), float(hi)],
            "delong_p": float(dl["p_value"]),
            "specificity_new": spec_a, "specificity_old": spec_b,
            "specificity_mcnemar": mcnemar_exact(~ya[neg], ~yb[neg]),
            "sensitivity_new": sens_a, "sensitivity_old": sens_b,
            "sensitivity_mcnemar": mcnemar_exact(ya[pos], yb[pos]),
        }
        report["seeds"][f"s{s}"] = res
        rows.append({"seed": s, **{k: v for k, v in res.items() if not isinstance(v, (dict, list))},
                     "auc_ci_lo": lo, "auc_ci_hi": hi,
                     "spec_p": res["specificity_mcnemar"]["p_value"],
                     "sens_p": res["sensitivity_mcnemar"]["p_value"]})
        print(f"s{s}: AUC {res['auc_new']:.4f} vs {res['auc_old']:.4f}  selisih {dl['difference']:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}] DeLong p={dl['p_value']:.3g} | spes {spec_a:.3f} vs {spec_b:.3f} "
              f"(p={res['specificity_mcnemar']['p_value']:.3g}) | sens {sens_a:.3f} vs {sens_b:.3f} "
              f"(p={res['sensitivity_mcnemar']['p_value']:.3g})")

    table = pd.DataFrame(rows)
    d = table["auc_diff"]
    consistent = bool((d > 0).all() and (table["auc_ci_lo"] > 0).all())
    report["P14A"] = {"improved_all_seeds": consistent, "mean_auc_diff": float(d.mean()),
                      "practically_meaningful": bool(consistent and d.mean() >= 0.05)}
    print(f"\nP14-A: membaik konsisten = {consistent}; rerata selisih AUC = {d.mean():+.4f}")
    table.to_csv(out / "compare_srcneg_vs_v2_external.csv", index=False)
    (out / "compare_srcneg_vs_v2_external.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Tersimpan di {out}")


if __name__ == "__main__":
    main()
