# Rencana Analisis (dikunci sebelum test set dibuka)

Dokumen ini di-commit **sebelum** prediksi test untuk run final dijalankan
(19 November 2026). Hash commit dokumen ini menjadi bukti bahwa model, threshold,
endpoint, dan uji statistik ditetapkan sebelum hasil test dilihat. Perubahan
setelah test dibuka hanya boleh berupa penambahan analisis yang ditandai
"pasca-hoc" di tesis, bukan pengubahan rencana ini.

## 1. Model yang dievaluasi

Pipeline utama: split `patient_level_frontal_v1`, ResNet18 pralatih ImageNet,
tanpa CLAHE, commit kode `65a34fb`.

| Peran | Run (seed 42, 43, 44) |
|---|---|
| Model utama (MTL) | `resnet18_mtl_frontal_v2_s{seed}` |
| Pembanding STL kardiomegali | `resnet18_stl_cardiomegaly_frontal_v1_s{seed}` |
| Pembanding STL TBC | `resnet18_stl_tuberculosis_frontal_v1_s{seed}` |
| Ablation CLAHE (sekunder) | `resnet18_mtl_frontal_clahe_v1_s{seed}` |

Pipeline utama **tidak diganti** berdasarkan hasil ablation CLAHE, apa pun hasilnya.
Checkpoint yang dievaluasi adalah checkpoint dengan validation loss terendah
(aturan early stopping yang sama untuk MTL dan STL); tidak ada pemilihan epoch lain.

## 2. Threshold

Youden J pada validation set, per run dan per tugas, lalu dibekukan
(`evaluate_run.py threshold`). Tidak ada threshold yang dipilih dari test set.
Test set dievaluasi satu kali per run.

## 3. Endpoint primer (RQ2)

Selisih AUC-ROC (MTL − STL) pada test set, per tugas:

- per seed: bootstrap berpasangan per pasien (1.000 iterasi, seed 42) dan uji DeLong berpasangan;
- lintas seed: mean ± SD dari 3 seed.

Aturan interpretasi (ditetapkan sekarang):
- "MTL lebih baik/lebih buruk" hanya jika arah selisih sama pada ketiga seed **dan**
  CI 95% bootstrap tidak memuat 0 pada ketiga seed;
- selain itu disimpulkan "tidak ada perbedaan yang konsisten";
- sebagai acuan klinis, selisih |ΔAUC| < 0,02 dianggap tidak bermakna secara praktis
  meskipun signifikan secara statistik.

## 4. Endpoint sekunder

Pada threshold beku: sensitivitas, spesifisitas, presisi, NPV, F1, akurasi,
balanced accuracy, confusion matrix; average precision (AUPRC); kalibrasi
(Brier score, ECE 10 bin). Semua dengan CI 95% bootstrap per pasien.
Efisiensi: jumlah parameter dan ukuran berkas satu model MTL vs dua model STL.

## 5. Analisis tambahan yang direncanakan

1. **Per sumber data:** metrik kardiomegali terpisah untuk NIH dan CheXpert (MTL vs STL).
2. **Uji shortcut sumber dataset:** distribusi probabilitas head TBC model MTL pada citra
   non-TBX11K (NIH/CheXpert, tanpa label TBC) dan proporsi di atas threshold beku;
   sebaliknya head kardiomegali pada citra TBX11K. Dilaporkan deskriptif pada validation
   dan test. Probabilitas yang hampir selalu ~0 pada citra non-TBX11K dibaca sebagai
   indikasi model mengenali sumber data, bukan patologi.
3. **Sensitivitas duplikat TBX11K:** `check_duplicates.py` (MD5 + pHash, Hamming ≤ 6)
   dijalankan sebelum test dibuka. Metrik TBC dihitung ulang tanpa citra test yang
   memiliki pasangan duplikat/near-duplicate di train atau val (`metrics --exclude`).
4. **Ablation CLAHE:** MTL+CLAHE vs MTL utama, protokol sama (threshold dari validation,
   test sekali), dilaporkan sebagai analisis sekunder.
5. **XAI (RQ3):** Grad-CAM dan Grad-CAM++ per tugas pada model MTL seed 42 (dipilih a priori),
   dengan kasus TP/TN/FP/FN yang dipilih secara sistematis (probabilitas paling yakin) per
   tugas dan per sumber. Interpretasi kualitatif disertai catatan keterbatasan saliency map.

## 6. Uji eksternal (data RS Universitas Hasanuddin)

Model yang dibawa ke uji eksternal: `resnet18_mtl_frontal_v2_s42` beserta threshold
validation-nya, tanpa penyetelan ulang. Data eksternal tidak dipakai untuk training,
validasi, maupun pemilihan threshold.

## 7. Transparansi

- Test set (publik) pernah dibuka untuk run pendahuluan 17 Sep 2026 (protokol frontal+lateral)
  dan 18 Sep 2026 (`resnet18_mtl_frontal_v1`, checkpoint hilang). Perubahan ke frontal-only
  didorong kriteria inklusi proposal (PA/AP), bukan hasil test. Run final dilatih ulang dengan
  konfigurasi yang sama dan multi-seed.
- Penyimpangan dari proposal yang dilaporkan di Bab III: AdamW (bukan Adam), pos_weight
  kelas, loss total = rata-rata berbobot tugas aktif, augmentasi konservatif tanpa horizontal
  flip, source-balanced sampler, CLAHE dipindah menjadi ablation, NIH versi 224×224,
  implementasi Grad-CAM sendiri, eksklusi artefak berat tidak dilakukan manual.

## 8. Amandemen 20 Nov 2026: uji eksternal TBC (dikunci sebelum dijalankan)

Alasan: analisis 5.2 (uji shortcut) menunjukkan head TBC model MTL memprediksi positif
pada 34-43% citra NIH dan 66-81% citra CheXpert (prevalensi TBC sebenarnya jauh < 1%),
sehingga AUC TBC internal hanya berlaku di dalam TBX11K. Uji eksternal ini adalah opsi
cadangan proposal 2.3.5 (dataset publik lain yang tidak dipakai training).

- Data: Shenzhen (662 citra) dan Montgomery (138 citra), NLM (Jaeger et al., 2014).
  Label dari nama berkas (`CHNCXR/MCUCXR_####_X`, X = 0 normal, 1 TB). Folder `imgs/extra`
  TBX11K tidak pernah dipakai di training/validasi/test internal.
- Cek kebocoran: citra eksternal dengan korelasi thumbnail 32x32 > 0,995 terhadap salah
  satu dari 8.400 citra TBX11K penelitian dikeluarkan dari analisis utama dan dilaporkan;
  pasangan yang ditandai diperiksa visual.
- Model: `resnet18_mtl_frontal_v2_s42` (utama, sesuai bagian 6) dan seluruh seed MTL serta
  STL TBC (pembanding). Threshold = threshold beku validation internal. Tidak ada
  penyetelan threshold, kalibrasi ulang, atau fine-tuning pada data eksternal.
- Endpoint: AUC-ROC, sensitivitas, spesifisitas, AUPRC, kalibrasi per dataset dan gabungan,
  CI 95% bootstrap (1.000); MTL vs STL TBC per seed dengan DeLong + bootstrap berpasangan.
- Interpretasi yang ditetapkan sekarang: penurunan AUC eksternal > 0,05 dibanding internal
  atau spesifisitas eksternal < 0,80 pada threshold beku dinyatakan sebagai kegagalan
  generalisasi head TBC. Hasil dilaporkan apa adanya.
- Catatan: pHash (bagian 5.3) terbukti tidak spesifik untuk CXR (1.082 pasangan "duplikat"
  berlabel berbeda); analisis duplikat utama memakai MD5 (pasca-hoc, ditandai).

## 9. Rencana uji eksternal RS Universitas Hasanuddin (melengkapi bagian 6; dikunci 20 Nov 2026, sebelum data diterima)

Dasar etik: Rekomendasi Persetujuan Etik No. 1276/UN4.6.4.5.31/PP36/2026 (protokol UH26101021),
berlaku 18 Nov 2026 - 18 Nov 2027. Data tidak diunggah ke Kaggle; inferensi dijalankan secara
lokal di lingkungan Universitas Hasanuddin dengan checkpoint dan threshold beku.

**Besar sampel.** Metode Buderer (1996) untuk estimasi sensitivitas/spesifisitas:
n = z^2 * p(1-p) / d^2 per kelompok. Dengan Se = Sp = 0,80, CI 95% (z = 1,96):
presisi +-0,10 -> 62 kasus per kelompok (minimum); presisi +-0,075 -> 110.
Target: >=100 kasus TBC positif, >=100 kasus kardiomegali positif, >=100 citra normal
(total +-300-400 citra), sesuai rekomendasi minimum 100 kejadian untuk uji eksternal
(Collins, Ogundimu, & Altman, 2016). Bila jumlah < 62 per kelompok, hasil dilaporkan sebagai
studi pendahuluan dengan CI lebar.

**Desain pengambilan.** Retrospektif, sampel diperkaya (kasus dan kontrol diambil terpisah).
Konsekuensi: PPV/NPV tidak diestimasi; yang dilaporkan sensitivitas, spesifisitas, AUC, AUPRC,
kalibrasi. Kriteria inklusi: CXR frontal PA/AP dewasa, kualitas diagnostik. Eksklusi: citra
lateral, artefak berat yang menutupi toraks, label tidak dapat dipastikan.

**Standar acuan.** TBC: konfirmasi bakteriologis (GeneXpert/BTA) atau diagnosis klinis dokter
(jenis konfirmasi dicatat per kasus dan dianalisis terpisah). Kardiomegali: CTR > 0,5 menurut
bacaan radiolog. Setiap citra berlabel untuk kedua kondisi; citra "normal" negatif untuk keduanya.

**Model dan analisis.** `resnet18_mtl_frontal_v2_s42` + threshold beku validation internal
(utama); seed lain dan STL sebagai pembanding. Tidak ada fine-tuning, kalibrasi ulang, atau
pemilihan threshold dari data RS. Metrik per tugas dengan CI 95% bootstrap per pasien.

**Hipotesis yang ditetapkan sebelum melihat data** (berdasarkan bagian 5.2 dan 8): head TBC
diperkirakan menghasilkan spesifisitas rendah (banyak positif palsu) pada data RS karena
belajar ciri sumber TBX11K; head kardiomegali diperkirakan menurun sedang dibanding internal.
Hasil dilaporkan apa adanya, termasuk bila hipotesis ini tidak terbukti.

## 10. Amandemen 20 Nov 2026: evaluasi ablation CLAHE (dikunci sebelum dievaluasi)

Run: `resnet18_mtl_frontal_clahe_v1_s{42,43,44}` (sudah dilatih, commit 38e63ca; belum ada
prediksi validation/test yang dilihat). Protokol sama dengan run utama: threshold Youden dari
validation (dengan transform CLAHE), dibekukan, test dibuka sekali.

- Pembanding: MTL utama tanpa CLAHE pada seed yang sama (`resnet18_mtl_frontal_v2_s{seed}`),
  bootstrap berpasangan per pasien + DeLong, per tugas; ringkasan mean ± SD.
- Uji eksternal TBC (Shenzhen + Montgomery, 800 citra; prosedur bagian 8) juga dijalankan
  untuk run CLAHE. Hipotesis a priori: CLAHE mengurangi perbedaan kontras antar-sumber
  sehingga AUC eksternal TBC dapat naik; dinyatakan bermakna hanya bila arah sama pada
  ketiga seed dan CI bootstrap selisih AUC (CLAHE − utama) tidak memuat 0 pada ketiga seed.
- Hasil ablation tidak mengubah pipeline utama (bagian 1).

## 11. Amandemen 20 Nov 2026: analisis XAI (RQ3), dikunci sebelum peta saliency dilihat

Model: `resnet18_mtl_frontal_v2_s42` (bagian 5.5). Lapisan target: `backbone.model.layer4`.
Metode: Grad-CAM dan Grad-CAM++ per head tugas (logit), implementasi manual (`run_xai.py`).

- Kualitatif: kasus TP/TN/FP/FN paling yakin (3 per kategori) per tugas dan per sumber dari
  prediksi test yang sudah ada (threshold beku), ditambah kasus eksternal Shenzhen/Montgomery
  untuk head TBC.
- Kuantitatif (Montgomery, masker paru manual NLM; hanya citra yang geometrinya sejajar dengan
  maskernya): proporsi energi peta di dalam paru (`lung_energy`) dibanding proporsi luas paru;
  pointing game (titik maksimum di dalam paru); proporsi energi pada bingkai luar 8%
  (`border_energy`); untuk head kardiomegali, energi pada proksi mediastinum/jantung (area di
  antara kedua paru pada separuh bawah kotak paru; bukan masker jantung).
- Tafsiran a priori: head TBC dianggap berfokus anatomis bila `lung_energy` rata-rata jelas di atas
  proporsi luas paru dan pointing game > 0,5; dianggap mendukung hipotesis shortcut bila
  `border_energy` melebihi proporsi luas bingkai atau `lung_energy` tidak lebih tinggi dari luas paru.
- Sanity check (randomisasi bobot layer4 + head): korelasi Spearman peta asli vs model teracak;
  rata-rata > 0,5 berarti peta tidak cukup bergantung pada bobot terlatih, sehingga interpretasi
  visual harus dibatasi.
- Keterbatasan yang dinyatakan: saliency map bukan bukti kausal; proksi jantung bukan anotasi jantung.

## 12. Amandemen 26 Nov 2026: eksperimen tambahan paparan data kardiomegali (dikunci sebelum pelatihan)

Dasar: arahan pembimbing utama (Prof. Syafruddin Syarif, 26 Nov 2026: "Tambah satu eksperimen").
Alasan: pada run v2, SourceBalancedBatchSampler menetapkan 368 langkah per epoch (dibatasi TBX11K),
sehingga setiap epoch hanya memakai ±2.944 dari 77.260 citra latih NIH dan ±2.944 dari 128.753
citra latih CheXpert. Pertanyaan: apakah paparan data kardiomegali yang lebih besar mengubah
kinerja kardiomegali dan kesimpulan MTL vs STL?

**Satu-satunya perubahan:** `steps_per_epoch` = 1.472 (4 × 368) untuk MTL dan STL kardiomegali.
Komposisi batch, arsitektur, augmentasi, optimizer, scheduler, epoch maksimum (20), patience (5),
pos_weight, split, dan seed (42, 43, 44) identik dengan v2. Konsekuensi yang diketahui: pada MTL,
TBX11K diulang ±4 kali per epoch.

**Run (nama dikunci):**
- MTL: `resnet18_mtl_frontal_v3_s{42,43,44}` (configs/config.kaggle_frontal_v3_s*.yaml)
- STL kardiomegali: `resnet18_stl_cardiomegaly_frontal_v2_s{42,43,44}`
  (`run_single_task_training_frontal.py --steps-per-epoch 1472 --version v2`)
- STL TBC tidak dilatih ulang (protokolnya tidak berubah).

**Protokol evaluasi:** sama dengan bagian 2–5: threshold Youden dari validation lalu dibekukan;
test internal dievaluasi satu kali setelah keenam run selesai; bootstrap berpasangan per pasien
(1.000) + DeLong. Artefak v2 tidak diubah atau ditimpa.

**Pertanyaan dan aturan tafsiran (ditetapkan sekarang):**
- P12-A (primer): AUC kardiomegali MTL v3 vs MTL v2 pada seed yang sama. "Membaik" hanya bila
  selisih positif dan CI 95% tidak memuat 0 pada ketiga seed; bermakna praktis bila rerata
  selisih ≥ 0,02.
- P12-B: AUC kardiomegali MTL v3 vs STL kardiomegali v2, dengan aturan konsistensi yang sama
  seperti perbandingan utama (subbab 2.9.3 naskah).
- P12-C (sekunder, deskriptif): head TBC MTL v3 pada test internal, uji eksternal Shenzhen +
  Montgomery (prosedur bagian 8), dan probe lintas sumber (proporsi positif pada NIH/CheXpert).
  Dibandingkan dengan MTL v2 dan STL TBC v1 secara deskriptif; tidak ada klaim baru tanpa
  konsistensi tiga seed.
- Kesimpulan utama tesis (RQ2) tetap berdasarkan run v2 yang sudah dikunci; v3 dilaporkan
  sebagai eksperimen tambahan. Hasil v3 tidak dipakai untuk memilih model "terbaik" bagi uji
  RS Unhas; bila v3 ingin diikutsertakan pada uji RS Unhas, keputusan itu harus ditulis sebagai
  amandemen baru sebelum data RS diterima.
- Hasil dilaporkan apa adanya, termasuk bila tidak ada perubahan.

## 13. Amandemen 1 Des 2026: kasus TBC dan kardiomegali bersamaan pada data RS Unhas (dikunci sebelum data diterima)

Latar: kedua kondisi dapat muncul bersamaan, misalnya pada perikarditis TBC yang tampak sebagai
siluet jantung membesar (Reuter, Burgess, & Doubell, 2005) dan pada hipertensi pulmonal terkait
TBC (van Heerden et al., 2024). Data latih tidak memuat satu pun citra yang berlabel untuk kedua
kondisi, sehingga perilaku model pada kasus gabungan belum pernah diuji.

- Citra yang positif untuk kedua kondisi tidak dikeluarkan. Citra tersebut dihitung sebagai
  positif pada evaluasi masing-masing tugas (head TBC dan head kardiomegali) sesuai bagian 9.
- Subkelompok "TBC + kardiomegali" dilaporkan secara deskriptif: jumlah citra, dan proporsi yang
  dinyatakan positif oleh kedua head, hanya head TBC, hanya head kardiomegali, atau tidak keduanya,
  pada threshold beku yang sama dengan bagian 9.
- Tidak ada target jumlah untuk subkelompok ini dan tidak ada uji hipotesis; bila n < 10, hanya
  jumlah dan proporsi yang dilaporkan, tanpa CI.
- Bila catatan klinis menyebut penyebab pembesaran siluet jantung (misalnya efusi perikardium),
  keterangan itu dicatat tetapi tidak dipakai untuk mengubah label kardiomegali (tetap CTR > 0,5
  menurut bacaan radiolog).
- Hasil dilaporkan apa adanya, termasuk bila tidak ada kasus gabungan yang ditemukan.

## 14. Amandemen 9 Des 2026: eksperimen mitigasi negatif TBC lintas sumber (dikunci sebelum pelatihan)

Dasar: keputusan penulis (9 Des 2026) untuk naskah artikel *Informatics and Health*, setelah hasil
bagian 8 menunjukkan head TBC menyatakan 35–81% citra NIH/CheXpert sebagai TBC dan spesifisitas
eksternal 0,10–0,19. Pembimbing diberi tahu sebelum pelatihan. Eksperimen ini bukan bagian dari
rumusan masalah tesis; kesimpulan RQ1–RQ3 tetap berdasarkan run v2.

**Hipotesis mekanisme.** Head TBC hanya pernah melihat citra TBX11K (positif dan negatif), sehingga
keluarannya pada citra dari sumber lain tidak dibatasi (kerancuan tugas–sumber, konsekuensi kedua).
Memberi head TBC negatif dari sumber lain seharusnya membatasi keluaran itu.

**Satu-satunya perubahan terhadap `resnet18_mtl_frontal_v2_s{seed}`:** baris NIH dan CheXpert yang
tidak memiliki label TBC diberi label TBC = 0 (negatif lemah) pada data **latih dan validation**
(`mitigation.tb_negative_sources: ["nih", "chexpert"]`; fungsi `apply_tb_negative_sources`).
Label yang sudah ada tidak ditimpa. Komposisi batch (8 NIH + 8 CheXpert + 16 TBX11K), 368 langkah per
epoch, arsitektur, augmentasi, optimizer, scheduler, epoch maksimum (20), patience (5), pos_weight
(kardiomegali 10,1854; TBC 9,5000, sengaja tidak dihitung ulang), split, dan seed identik dengan v2.
Konsekuensi yang diketahui: setiap batch kini memuat 32 citra berlabel TBC (16 negatif lemah), dan
validation loss TBC didominasi negatif lemah (memengaruhi early stopping).

**Run (nama dikunci):** `resnet18_mtl_frontal_srcneg_v1_s{42,43,44}`
(configs/config.kaggle_frontal_srcneg_v1_s*.yaml). STL TBC dengan negatif lemah tidak dilatih.

**Keterbatasan yang dinyatakan sebelumnya.** (a) Negatif lemah mengandung derau: NIH/CheXpert tidak
diperiksa untuk TBC, sehingga sebagian kecil citra mungkin TBC. (b) Positif TBC tetap hanya dari
TBX11K, sehingga identitas sumber TBX11K kini berasosiasi dengan TBC (prevalensi 9,5% vs 0%); model
dapat belajar "tidak mirip TBX11K → negatif". (c) Probe lintas sumber pada NIH/CheXpert tidak lagi
independen karena sumber itu kini dipakai sebagai negatif saat pelatihan.

**Protokol evaluasi** sama dengan bagian 2–5 dan 8: threshold Youden dari validation **TBX11K saja**
(label asli; NIH/CheXpert tidak ikut, seperti run v2), dibekukan; test internal dibuka sekali setelah
ketiga run selesai; uji eksternal Shenzhen + Montgomery (800 citra, prosedur bagian 8, threshold beku).
Perbandingan dengan v2 memakai prediksi eksternal v2 yang sudah ada (berkas `external_predictions.csv`
20 Nov 2026), dicocokkan per `case_id`; artefak v2 tidak dihitung ulang atau ditimpa.

**Pertanyaan dan aturan tafsiran (ditetapkan sekarang):**
- **P14-A (primer):** AUC TBC eksternal gabungan, srcneg vs v2 pada seed yang sama (DeLong berpasangan
  + bootstrap berpasangan per kasus, 1.000 iterasi). "Membaik" hanya bila selisih positif dan IK 95%
  tidak memuat 0 pada ketiga seed; bermakna praktis bila rerata selisih ≥ 0,05.
- **P14-B (sekunder kunci):** spesifisitas dan sensitivitas eksternal pada threshold beku, srcneg vs v2
  per seed (uji McNemar eksak berpasangan pada 406 citra normal dan 394 citra TBC). Aturan
  konsistensi tiga seed yang sama. Kriteria kegagalan generalisasi bagian 8 (penurunan AUC > 0,05 atau
  spesifisitas < 0,80) dilaporkan untuk setiap run.
- **P14-C (deskriptif):** AUC TBC dan kardiomegali internal vs v2 (perbandingan `compare`); syarat
  "tidak merugikan" kardiomegali: |ΔAUC| < 0,02 pada ketiga seed. Probe lintas sumber (proporsi positif
  pada NIH/CheXpert test) dan ECE eksternal. Per dataset (Shenzhen, Montgomery) dilaporkan terpisah.
- **P14-D (opsional, deskriptif):** evaluasi kuantitatif Grad-CAM head TBC model srcneg s42 pada
  Montgomery dengan metrik dan aturan bagian 11.

**Prediksi a priori:** spesifisitas eksternal naik; sensitivitas eksternal dapat turun (keterbatasan b);
AUC TBC internal tetap ≥ 0,99. Bila AUC eksternal tidak membaik, kesimpulannya adalah negatif lintas
sumber saja tidak cukup dan positif TBC dari lebih dari satu sumber (atau data berlabel lengkap)
diperlukan. Hasil dilaporkan apa adanya, termasuk bila tidak ada perbaikan atau bila sensitivitas
turun. Model srcneg tidak dipakai untuk memilih model uji RS Unhas tanpa amandemen baru.

## 15. Amandemen 10 Des 2026: besar dan komposisi sampel uji RS Unhas (dikunci sebelum data diterima)

Dasar: konfirmasi bagian penelitian RS Unhas (9 Des 2026) bahwa biaya data Rp4.000 per citra
(tarif mahasiswa Unhas). Keputusan penulis (9 Des 2026), diambil sebelum data diterima dan tanpa
melihat hasil apa pun pada data RS. Bagian 9 dan 13 tetap berlaku, kecuali besar sampel di bawah ini.

**Perubahan.** Target bagian 9 (>=100 per kelompok, +-300-400 citra) diganti menjadi **150 citra**:

| Kelompok yang diminta ke RS | n |
|---|---|
| TBC, tanpa kardiomegali | 62 |
| Kardiomegali, tanpa TBC | 62 |
| Normal (negatif untuk keduanya) | 26 |

**Kecukupan menurut Buderer (bagian 9).** Rumus bagian 9 (Se = Sp = 0,80; CI 95%; presisi +-0,10)
memberi minimum 62 untuk *jumlah positif* (estimasi sensitivitas) dan 62 untuk *jumlah negatif*
(estimasi spesifisitas) per tugas. Karena setiap citra berlabel untuk kedua kondisi (bagian 9), satu
citra dipakai pada kedua tugas:
- Head TBC: 62 positif (presisi Se +-0,10); 88 negatif = 62 kardiomegali + 26 normal (presisi Sp +-0,084).
- Head kardiomegali: 62 positif (+-0,10); 88 negatif = 62 TBC + 26 normal (+-0,084).
"Per kelompok" pada bagian 9 dibaca sebagai positif dan negatif per tugas, bukan per kelompok
pengambilan. Target >=100 kejadian per tugas (Collins, Ogundimu, & Altman, 2016) **tidak terpenuhi**;
hal ini dilaporkan sebagai keterbatasan.

**Kasus gabungan (konsisten dengan bagian 13).** Bila bacaan radiolog menunjukkan citra dari kelompok
TBC juga kardiomegali (atau sebaliknya), citra itu tidak dikeluarkan: dihitung positif untuk kedua
tugas dan dilaporkan sebagai subkelompok deskriptif bagian 13. Jumlah negatif tiap tugas menjadi
88 - k (k = jumlah kasus gabungan); minimum 62 negatif tetap terpenuhi selama k <= 26. Jumlah positif
dan negatif yang benar-benar diperoleh dilaporkan per tugas.

**Analisis tambahan (deskriptif).** Spesifisitas tiap head juga dilaporkan menurut jenis negatif:
(a) penyakit lain (kelompok kardiomegali untuk head TBC; kelompok TBC untuk head kardiomegali),
n <= 62; (b) normal, n = 26, tanpa CI dan tanpa uji. Untuk head TBC, (a) sekaligus menjadi probe
lintas penyakit: proporsi citra kardiomegali RS Unhas yang dinyatakan TBC, dibaca bersama probe
lintas sumber NIH/CheXpert (bagian 5 dan 8).

**Batas tafsiran.** Spesifisitas yang diukur adalah spesifisitas terhadap campuran penyakit lain dan
normal (sampel diperkaya, bagian 9), bukan spesifisitas pada populasi skrining. Bila jumlah positif
atau negatif suatu tugas < 62, hasil tugas itu dilaporkan sebagai studi pendahuluan dengan CI lebar
(aturan bagian 9), tanpa menambah citra dari sumber lain.
