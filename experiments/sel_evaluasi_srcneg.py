# ===================================================================================
# Evaluasi eksperimen mitigasi srcneg (ANALYSIS_PLAN.md bagian 14)
# Tempel sel ini MENGGANTIKAN bagian pelatihan pada salinan notebook pelatihan srcneg.
# Bagian awal (clone repo, symlink data, build split frontal) tetap dipakai apa adanya.
#
# Input notebook yang diperlukan (Add Input):
#   - output pelatihan srcneg (berisi tiga *_best.pt srcneg)
#   - results tesis-eval-final (artefak evaluasi v2: *_frozen_thresholds.json dan prediksi test)
#   - results 3 tesis-external-tb (external_predictions.csv v2, 20 Nov 2026)
#   - dataset Shenzhen + Montgomery (sama seperti bagian 8)
#
# Urutan dipaksa: (1) validation + threshold ketiga run, (2) test sekali per run,
# (3) perbandingan internal + probe, (4) uji eksternal, (5) perbandingan eksternal P14-A/B.
# ===================================================================================
import json, os, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/kaggle/working/tesis-mtl-cxr")
EVAL = Path("/kaggle/working/eval_srcneg")
EXT_OUT = Path("/kaggle/working/external_srcneg")
INPUT = Path("/kaggle/input")
SEEDS = (42, 43, 44)
SRCNEG = [f"resnet18_mtl_frontal_srcneg_v1_s{s}" for s in SEEDS]
MTL_V2 = [f"resnet18_mtl_frontal_v2_s{s}" for s in SEEDS]


def sh(*args):
    print("\n>>>", " ".join(str(a) for a in args[:4]), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=REPO, check=True)


def ev(*args):
    sh("evaluate_run.py", "--out-dir", EVAL, *args)


# Indeks berkas yang dibutuhkan (folder citra dilewati agar cepat)
SKIP = {"images", "imgs", "train", "valid", "test", "cxr_png", "mask", "leftmask", "rightmask", "manualmask"}
INDEX = []
for root, dirs, files in os.walk(INPUT, followlinks=True):
    dirs[:] = [d for d in dirs if d.lower() not in SKIP and not d.lower().startswith("images_")]
    INDEX += [Path(root) / f for f in files
              if f.endswith(("_best.pt", "_frozen_thresholds.json")) or f == "external_predictions.csv"]


def find_one(name):
    hits = sorted(p for p in INDEX if p.name == name)
    if len(hits) != 1:
        raise SystemExit(f"{name}: ditemukan {len(hits)} berkas, harus tepat 1: {hits}")
    return hits[0]


print("Commit:", subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip())
EVAL.mkdir(exist_ok=True)

# 0. Checkpoint srcneg dan artefak evaluasi v2 (v2 hanya dibaca, tidak dihitung ulang)
CKPT = {run: find_one(f"{run}_best.pt") for run in SRCNEG}
for run, p in CKPT.items():
    print(f"{run:45s} {p}")
for run in MTL_V2:
    src = find_one(f"{run}_frozen_thresholds.json").parent
    dst = EVAL / run
    if not dst.exists():
        shutil.copytree(src, dst)
    print("salin", run, "<-", src)

# 1. Validation -> threshold beku (threshold TBC dari TBX11K saja: label asli CSV)
for run in SRCNEG:
    ev("predict", "--run", run, "--checkpoint", CKPT[run], "--split", "val")
    ev("threshold", "--run", run)

# 2. Test internal: satu kali per run
for run in SRCNEG:
    ev("predict", "--run", run, "--checkpoint", CKPT[run], "--split", "test")
    ev("metrics", "--run", run)

# 3a. P14-C: srcneg vs v2 internal (kedua tugas), seed sama
for s in SEEDS:
    a = f"resnet18_mtl_frontal_srcneg_v1_s{s}"
    b = f"resnet18_mtl_frontal_v2_s{s}"
    ev("compare", "--a", a, "--b-cardiomegaly", b, "--b-tuberculosis", b)
    (EVAL / f"compare_{a}_vs_stl.json").rename(EVAL / f"P14C_{a}_vs_mtl_v2.json")
ev("summarize", "--runs", *SRCNEG, "--label", "MTL_srcneg")

# 3b. P14-C probe lintas sumber (tidak lagi independen; lihat keterbatasan c)
test = pd.read_csv(REPO / "data/splits/patient_level_frontal_v1/test.csv")
rows = []
for run in SRCNEG + MTL_V2:
    d = np.load(EVAL / run / f"{run}_test_predictions.npz")
    t = json.loads((EVAL / run / f"{run}_frozen_thresholds.json").read_text())["thresholds"]["tuberculosis"]
    src = test["source"].to_numpy()[d["row_index"]]
    p_tb = d["probabilities"][:, 1]
    for name in ("nih", "chexpert", "tbx11k"):
        m = src == name
        if name == "tbx11k":
            m = m & (test["tb"].to_numpy()[d["row_index"]] == 0)
        rows.append({"run": run, "source": name if name != "tbx11k" else "tbx11k_negatif",
                     "n": int(m.sum()), "threshold_tb": t, "prop_positive_tb": float((p_tb[m] >= t).mean())})
probe = pd.DataFrame(rows)
probe.to_csv(EVAL / "P14C_probe_lintas_sumber.csv", index=False)
print(probe.to_string(index=False))

# 4. Uji eksternal TBC srcneg (prosedur bagian 8, threshold beku)
tbx_root = next(p for p in Path("/kaggle/working/mtl_cxr_data/raw").iterdir() if "tbx" in p.name.lower())
sh("evaluate_external.py", "--search-roots", INPUT, "--tbx-root", tbx_root, "--eval-dir", EVAL,
   "--checkpoint-roots", *sorted({CKPT[r].parent for r in SRCNEG}), "--out-dir", EXT_OUT, "--runs", *SRCNEG)

# 5. P14-A/B: perbandingan eksternal berpasangan dengan prediksi v2 (20 Nov 2026)
old_files = [p for p in INDEX if p.name == "external_predictions.csv"
             and f"p_{MTL_V2[0]}" in pd.read_csv(p, nrows=1).columns]
if not old_files:
    raise SystemExit("external_predictions.csv berisi prediksi v2 tidak ditemukan di /kaggle/input")
cols = ["case_id"] + [f"p_{r}" for r in MTL_V2]
ref = pd.read_csv(old_files[0])[cols].sort_values("case_id").reset_index(drop=True)
for other in old_files[1:]:
    o = pd.read_csv(other)[cols].sort_values("case_id").reset_index(drop=True)
    if not np.allclose(ref.drop(columns="case_id"), o.drop(columns="case_id")):
        raise SystemExit(f"Prediksi v2 berbeda antar-berkas: {old_files}")
print("Prediksi v2 dari:", old_files[0])
sh("experiments/compare_mitigation.py", "--new-pred", EXT_OUT / "external_predictions.csv",
   "--old-pred", old_files[0], "--eval-dir", EVAL, "--out-dir", EXT_OUT)

print("\nSELESAI. Unduh folder eval_srcneg dan external_srcneg.")
