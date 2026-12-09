# Menjalankan eksperimen mitigasi srcneg di Kaggle (ANALYSIS_PLAN bagian 14)

Mitigasi: citra NIH dan CheXpert yang tidak berlabel TBC diberi label TBC = 0 (negatif lemah)
pada data latih dan validation. Selain itu identik dengan run utama `resnet18_mtl_frontal_v2_s*`.

## Sebelum mulai (di komputer Anda)

1. Commit dan push perubahan ini ke GitHub, **sebelum** pelatihan:
   ```
   git add src/datasets/dataset_loader.py src/datasets/dataloaders.py configs/config.kaggle_frontal_srcneg_v1_s4*.yaml experiments/
   git commit -m "Amandemen 14: mitigasi negatif TBC lintas sumber (dikunci sebelum pelatihan)"
   git push
   ```
   Catat hash commit-nya. Commit ini adalah bukti bahwa rencana dikunci sebelum pelatihan.
2. Siapkan notebook Kaggle dengan akselerator **GPU T4 x2**. Salin notebook `tesis-training-runs-b2`
   (persiapan data sama: repo di `/kaggle/working/tesis-mtl-cxr`, data di
   `/kaggle/working/mtl_cxr_data/raw`, split frontal dibangun ulang dengan `build_frontal_split.py`).
   Pastikan repo di-*clone* pada commit langkah 1.

Perkiraan waktu: satu run MTL v2 memerlukan 1,2–2,3 jam di T4. Tiga run, dua paralel: sekitar
4–5 jam, cukup dalam satu sesi Kaggle (batas 12 jam).

## Sel 1: cek commit dan smoke test (beberapa menit)

```python
import subprocess
repo = "/kaggle/working/tesis-mtl-cxr"
print(subprocess.run(["git", "-C", repo, "log", "--oneline", "-3"], capture_output=True, text=True).stdout)
subprocess.run(["python", "run_training.py", "--config", "configs/config.kaggle_frontal_srcneg_v1_s42.yaml",
                "--no-local-config", "--mode", "smoke"], cwd=repo, check=True)
```

Periksa log smoke test:
- nama run `resnet18_mtl_frontal_srcneg_v1_s42`;
- baris `Mitigasi negatif TBC lemah dari ['chexpert', 'nih']: latih ... , validation ... baris diberi label TBC = 0`.
  Jumlah latih seharusnya 206.013 (77.260 NIH + 128.753 CheXpert frontal). Jika angkanya 0 atau
  berbeda jauh, **hentikan** dan kabari saya.

## Sel 2: pelatihan tiga run (GPU 0: s42 lalu s44; GPU 1: s43)

```python
import os, subprocess, time
from pathlib import Path

repo = "/kaggle/working/tesis-mtl-cxr"
logs = Path("/kaggle/working/run_logs"); logs.mkdir(exist_ok=True)

def mtl(seed, resume=False):
    c = ["python", "run_training.py", "--config", f"configs/config.kaggle_frontal_srcneg_v1_s{seed}.yaml",
         "--no-local-config", "--mode", "full"]
    return c + (["--resume"] if resume else [])

JOBS = {
    "0": [("srcneg_s42", mtl(42)), ("srcneg_s44", mtl(44))],
    "1": [("srcneg_s43", mtl(43))],
}

def run_queue(gpu, queue):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    cmd = " && ".join(" ".join(c) + f" > {logs}/{name}.log 2>&1" for name, c in queue)
    return subprocess.Popen(cmd, shell=True, cwd=repo, env=env)

start = time.time()
procs = {gpu: run_queue(gpu, q) for gpu, q in JOBS.items()}
for gpu, p in procs.items():
    p.wait()
    print("GPU", gpu, "selesai, return code", p.returncode)
print("Durasi total (jam):", round((time.time() - start) / 3600, 2))
```

Jika sesi habis sebelum selesai: tambahkan output sesi sebagai *Input*, salin `*_latest.pt` ke
`/kaggle/working/checkpoints_frontal_srcneg`, lalu jalankan `mtl(seed, resume=True)` hanya untuk
run yang sudah sempat berjalan. Jangan mengubah argumen lain.

## Sel 3: simpan keluaran

Unduh `checkpoints_frontal_srcneg`, `outputs_frontal_srcneg`, dan `run_logs`. Simpan juga sebagai
dataset Kaggle (misalnya `tesis-srcneg-checkpoints`) untuk notebook evaluasi.

## Evaluasi (setelah ketiga run selesai)

Buat notebook evaluasi dengan Input: output pelatihan srcneg, `results tesis-eval-final`,
`results 3 tesis-external-tb`, dan dataset Shenzhen + Montgomery. Jalankan isi
`experiments/sel_evaluasi_srcneg.py` sebagai satu sel setelah bagian persiapan data.
Unduh folder `eval_srcneg` dan `external_srcneg`, lalu kirimkan ke saya untuk dianalisis.

Jangan membuka atau melihat prediksi test/eksternal sebelum ketiga run selesai dilatih.
