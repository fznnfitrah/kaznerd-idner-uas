# Laporan UAS Modifikasi

## Adaptasi Pipeline KazNERD untuk Dataset NER Putusan PN Surabaya (ID_NER)

| Keterangan | Isi |
|---|---|
| Nama | `<isi nama>` |
| NIM | `<NIM>` |
| Mata Kuliah | Ekstraksi Informasi |
| Tanggal | 8 Desember 2026 |
| Repository | `KazNERD` (commit awal `bd4333d`) |
| Dataset baru | `ID_NER/` |
| Kode modifikasi | `ID_NER_models/` + `scripts/build_kaznerd_format.py` |

> **Cara memakai dokumen ini:** ganti `<NIM>` dan `<isi nama>`, lalu simpan/export sebagai `UAS-Modif-<NIM>.pdf`. Nama file contoh: `UAS-Modif-230411100145.pdf`.

---

## Ringkasan Eksekutif

Tugas ini memodifikasi repo **KazNERD** (NER bahasa Kazakh, 25 tipe entitas, 51 label IOB2) agar dapat digunakan pada **dataset NER baru berbahasa Indonesia**, yaitu anotasi token-level putusan Pengadilan Negeri Surabaya. Modifikasi terdiri dari dua lapis:

1. **Modifikasi utama:** membuat `scripts/build_kaznerd_format.py`, yaitu konverter dari CSV anotasi token-level menjadi format IOB2/CoNLL yang kompatibel dengan KazNERD, lengkap dengan segmentasi kalimat, pembersihan footer, perbaikan IOB2, dan split per dokumen.
2. **Modifikasi pendukung:** menyalin kode model (CRF, BiLSTM-CNN-CRF, BERT, XLM-R) ke `ID_NER_models/` dan menyesuaikan label, path, loader dataset, konfigurasi CPU, serta beberapa bug/kompatibilitas.

Hasil full-data pada dataset baru (strict IOB2, entity-level): CRF F1 test **0,7048**, BiLSTM **0,7248**, BERT **0,6416**, XLM-R base **0,6088**. Pada dataset asli KazNERD, CRF mencapai **0,9244** dan BiLSTM **0,9256** pada test. Penurunan ini dianalisis pada Bab 6, dengan catatan penting bahwa baseline BERT/XLM-R asli hanya dijalankan pada 500 kalimat sehingga **tidak setara** dengan hasil ID_NER full-data.

---

## Daftar Isi

1. [Deskripsi Tugas dan Ruang Lingkup](#1-deskripsi-tugas-dan-ruang-lingkup)
2. [Struktur Repository: Asli vs Modifikasi](#2-struktur-repository-asli-vs-modifikasi)
3. [a. Modifikasi yang Dilakukan](#3-a-modifikasi-yang-dilakukan)
4. [b. Tujuan Modifikasi](#4-b-tujuan-modifikasi)
5. [c. Hasil yang Diperoleh](#5-c-hasil-yang-diperoleh)
6. [d. Analisa Perbandingan dengan Code Asli](#6-d-analisa-perbandingan-dengan-code-asli)
7. [Kesimpulan](#7-kesimpulan)
8. [Lampiran](#8-lampiran)
9. [Referensi](#9-referensi)

---

## 1. Deskripsi Tugas dan Ruang Lingkup

Repo KazNERD berisi dataset dan kode tiga pendekatan NER:

- **CRF** (`crf/runCRF_KazNERD.py`)
- **BiLSTM-CNN-CRF** (`BiLSTM_CNN_CRF/`)
- **BERT dan XLM-RoBERTa** (`bert/run_finetune_kaznerd.py`)

Dataset asli berbahasa Kazakh dengan 25 tipe entitas, 51 label (`O` + 25 × `B-/I-`), 112.702 kalimat, dan 1.302.352 token.

Tugas UAS adalah **memodifikasi kode** agar dapat memakai dataset sendiri, lalu melaporkan:

- **a.** modifikasi yang dilakukan,
- **b.** tujuan modifikasi,
- **c.** hasil yang diperoleh,
- **d.** analisa perbandingan hasil modifikasi dengan code asli.

### Definisi "code asli" dan "code modifikasi"

| Istilah | Definisi |
|---|---|
| **Code asli** | Repo KazNERD apa adanya dengan dataset Kazakh. Hanya ada 2 penyesuaian minimal agar bisa jalan di CPU: `BiLSTM_CNN_CRF/run_train_p.sh` diarahkan ke `--device cpu`, dan `batch_size` BERT diubah `128 → 16`. |
| **Code modifikasi** | Pipeline yang sama, tetapi diarahkan ke dataset `ID_NER` (bahasa Indonesia, 25 label) melalui folder `ID_NER_models/` dan `scripts/build_kaznerd_format.py`. Folder asli tidak diubah. |

### Batasan

- Eksperimen dijalankan **CPU-only** (tanpa GPU), RAM 15 GiB.
- Fokus modifikasi adalah **dataset dan penyesuaian pipeline**, bukan pengembangan arsitektur model baru.
- Perbandingan dilakukan secara **as-run** (apa adanya) dan keterbatasan keadilan perbandingan dijelaskan eksplisit pada Bab 6.

---

## 2. Struktur Repository: Asli vs Modifikasi

```text
KazNERD/
├── KazNERD/                     # dataset asli (Kazakh, 51 label)
├── crf/                         # kode CRF asli
├── BiLSTM_CNN_CRF/              # kode BiLSTM asli
├── bert/                        # kode BERT/XLM-R asli
│
├── scripts/
│   └── build_kaznerd_format.py  # [BARU] konverter dataset -> IOB2 KazNERD
├── ID_NER/                      # [BARU] dataset hasil konversi (25 label)
│   ├── IOB2_train.txt
│   ├── IOB2_valid.txt
│   ├── IOB2_test.txt
│   ├── with_sentID/
│   ├── labels.txt
│   ├── stats.json
│   └── Readme.md
├── ID_NER_models/               # [BARU] salinan kode model yang diadaptasi
│   ├── data/                    # symlink ke ../../ID_NER/IOB2_*.txt
│   ├── crf/
│   ├── bilstm_cnn_crf/
│   ├── bert/
│   ├── requirements.txt
│   ├── README.md
│   └── RESULTS.md
├── laporan/                     # [BARU] aset laporan (gambar)
└── UAS-Modif-NIM.md             # dokumen ini
```

Prinsip kerja: **repo asli tetap utuh**, seluruh adaptasi ditempatkan di folder baru. Ini memudahkan reproduksi dan membandingkan kode asli vs modifikasi.

---

## 3. a. Modifikasi yang Dilakukan

### 3.1 Modifikasi utama: pembuat dataset (`scripts/build_kaznerd_format.py`)

File baru berisi ±950 baris untuk mengubah anotasi token-level menjadi format yang dibaca KazNERD.

| Aspek | Sebelum (asli) | Sesudah (modifikasi) |
|---|---|---|
| Sumber data | `KazNERD/IOB2_*.txt` (Kazakh) | `PN-Sby-230411100145-fulltext-token.csv` (Indonesia) |
| Label | 51 label, 25 tipe | 25 label, 12 tipe |
| Format tag | sudah IOB2 | `B_VERN` dinormalisasi menjadi `B-VERN` |
| Segmentasi | sudah per kalimat | segmentasi ulang dari token dokumen |
| Split | sudah tersedia | split per dokumen 80/10/10, seed 42 |
| Footer halaman | tidak ada | dibuang (12.905 baris) |

#### Sumber data

`PN-Sby-230411100145-fulltext-token.csv`:

- 1.994.151 baris token (154 MB)
- kolom: `doc_id, file_sumber, baris_ke, token_ke, token, tag_iob`
- 256 dokumen putusan
- contoh: `"T-1000_Pid.B_2026_PN Sby", ..., "1000/Pid.B/2026/PN", "B_VERN"`

#### Alur konversi

1. **Baca CSV per dokumen** berdasarkan `doc_id`, urut `baris_ke` lalu `token_ke`.
2. **Normalisasi tag**: `B_VERN → B-VERN`, `I_VERN → I-VERN`; validasi terhadap 25 label; error jika tag tak dikenal.
3. **Buang header/footer halaman** dengan regex (mis. nomor halaman dan judul berulang). Hasil: 12.905 baris / 65.924 token dibuang, sebagian besar tag `VERN`.
4. **Segmentasi kalimat**:
   - pecah setelah `. ? !`,
   - **tidak** pecah setelah singkatan (`Sdr.`, `Rp.`, `PT.`, `No.`, `M.H.`, angka urut `1.`, `2.`, dst.),
   - **tidak** pecah jika token berikutnya masih `I-` (di dalam entitas),
   - **tidak** pecah jika token berikutnya huruf kecil,
   - paksa pecah saat `max_tokens=128` hanya bila tidak berada di dalam entitas.
5. **Perbaikan IOB2**: `I-X` di awal kalimat atau tanpa `B-X`/`I-X` sebelumnya diubah menjadi `B-X`. Pada dataset ini tidak ada pelanggaran yang perlu diperbaiki (`iob2_fixes = {}`).
6. **Split per dokumen** 80/10/10 dengan seed 42; dokumen besar dialokasikan lebih dulu; ada assertion agar tidak ada dokumen di dua split.
7. **Tulis output**: `IOB2_{train,valid,test}.txt`, `with_sentID/IOB2_*2.txt`, `labels.txt`, `stats.json`, `Readme.md`.

#### CLI

```text
--token-csv PATH     # CSV anotasi token-level (wajib)
--output-dir DIR     # default: ID_NER
--seed INT           # default: 42
--ratios T V T       # default: 0.8 0.1 0.1
--split-by {doc,sentence}  # default: doc
--max-tokens INT     # default: 128 (0 = tanpa batas)
--drop-footer / --keep-footer
--dry-run
--force
```

#### Perintah regenerasi

```bash
python scripts/build_kaznerd_format.py \
  --token-csv '/home/hujan/Documents/Kuliah/semester-7/Ekstraksi Informasi/Kode Tugas/Dataset/PN-Sby-230411100145-fulltext-token.csv' \
  --output-dir ID_NER \
  --force
```

### 3.2 Format output dataset

Contoh `ID_NER/IOB2_train.txt`:

```text
Pid.I.A.3 O
PUTUSAN O
Nomor O
: O
1007/Pid.B/2026/PN B-VERN
Sby I-VERN
DEMI O
KEADILAN O
```

- Satu baris = `token LABEL`.
- Baris kosong memisahkan kalimat.
- Varian `with_sentID/` menambahkan baris `AID000074 O` di awal setiap kalimat (kompatibel dengan format `with_sentID` KazNERD).

### 3.3 Modifikasi pendukung: adaptasi kode model

Semua file disalin ke `ID_NER_models/` agar repo asli tidak berubah.

| File | Perubahan |
|---|---|
| `ID_NER_models/bert/kaznerd.py` | `_URL` `../KazNERD/` → `../data/`; label 51 → 25; hapus `homepage`; dukung `\r`; emit kalimat terakhir walau tanpa baris kosong |
| `ID_NER_models/bert/run_finetune_idner.py` | `load_metric` → `evaluate.load("seqeval")`; loader script path absolut + `trust_remote_code=True` + `force_redownload`; `max_length=160`; `save_strategy="epoch"` + `load_best_model_at_end`; XLM-R large → base; batch/grad-accum CPU; override lewat env; laporan per-kelas valid+test |
| `ID_NER_models/bert/run_predict_idner.py` | 25 label; alignment subword memakai `word_ids` (gabung subword per kata, lalu decode) |
| `ID_NER_models/crf/runCRF_IDNER.py` | path `../data/`; `max_iter` 550 → 100; buang import tak terpakai; parser baris lebih aman; simpan `crf_idner.joblib`; env `MAX_TRAIN_SENTS`/`MAX_EVAL_SENTS` |
| `ID_NER_models/bilstm_cnn_crf/Config/config.cfg` | path `../data/`; `save_model False → True`; `lstm_hiddens 256 → 128`; `max_char_len 20 → 16`, `char_dim 30 → 16`, `conv_filter_nums 30 → 16`; `lr 0.005 → 0.001`; `num_threads 1 → 4`; `epochs 1000 → 10`; `patience 100 → 3`; `batch_size 1024 → 32`; `log_interval 20 → 50` |
| `ID_NER_models/bilstm_cnn_crf/run_train.sh` (baru) | CPU: `CUDA_VISIBLE_DEVICES=""`, `OMP/MKL_NUM_THREADS=4`; menggantikan `run_train_p.sh` yang memakai CUDA |
| `ID_NER_models/bilstm_cnn_crf/main.py`, `DataUtils/mainHelp.py` | hapus `from imp import reload` (tidak tersedia di Python baru) |
| `ID_NER_models/requirements.txt` | dependensi dikunci (`transformers==4.44.2`, `datasets==2.21.0`, `evaluate==0.4.3`, `seqeval==1.2.2`, `accelerate>=0.21`, dll.) |
| `ID_NER_models/data/` | symlink `IOB2_*.txt` → `../../ID_NER/IOB2_*.txt` |

#### Tabel perbandingan konfigurasi model

| Parameter | Asli | Modifikasi |
|---|---|---|
| CRF `max_iter` | 550 | 100 |
| BiLSTM `lstm_hiddens` | 256 | 128 |
| BiLSTM `batch_size` | 1024 | 32 |
| BiLSTM `epochs` | 1000 | 10 |
| BiLSTM `early_max_patience` | 100 | 3 |
| BERT checkpoint | `bert-base-multilingual-cased` | `bert-base-multilingual-cased` |
| BERT `batch_size` | 128 → 16 (penyesuaian CPU) | 8 (+ grad-accum 2) |
| BERT `epochs` | 8 | 1 |
| XLM-R checkpoint | `xlm-roberta-large` | `xlm-roberta-base` |
| XLM-R `batch_size` | 64 | 4 (+ grad-accum 4) |
| XLM-R `epochs` | 10 | 1 |

### 3.4 Perbaikan bug dan kompatibilitas

| File | Masalah | Perbaikan |
|---|---|---|
| `ID_NER_models/bilstm_cnn_crf/trainer.py:157` | `mask = word > 0` membuang `<unk>` (id 0) dan menganggap `<pad>` (id 1) valid | `mask = word != 1` |
| `ID_NER_models/bilstm_cnn_crf/test.py:169` | sama seperti di atas, saat inferensi | `mask = word != 1` |
| `ID_NER_models/bilstm_cnn_crf/trainer.py:304-306` | seqeval mengembalikan fraksi, tetapi dicetak dengan `%` | nilai dikali 100 saat assignment |
| `run_finetune_idner.py` | `load_metric` sudah dihapus di `datasets` baru | `evaluate.load("seqeval")` |
| `run_finetune_idner.py` | loader script butuh `trust_remote_code` | `trust_remote_code=True` + path absolut |
| `requirements.txt` | `Trainer` butuh `accelerate` | `accelerate>=0.21` |

**Bukti perbaikan mask** (ringkas):

```python
# DataUtils/Alphabet.py: <unk> = id 0, <pad> = id 1
# Sebelum:
mask = word > 0          # <unk> dibuang, <pad> dianggap valid  (salah)
# Sesudah:
mask = word != 1         # hanya <pad> yang di-mask              (benar)
```

### 3.5 File asli yang tidak diubah

- `crf/runCRF_KazNERD.py`, `crf/features.py`, `crf/conlleval.py`
- `BiLSTM_CNN_CRF/*` (kecuali `run_train_p.sh` yang diubah ke CPU)
- `bert/kaznerd.py`, `bert/run_predict_kaznerd.py`
- `bert/run_finetune_kaznerd.py` (kecuali `batch_size 128 → 16`)
- `KazNERD/` (dataset asli)

---

## 4. b. Tujuan Modifikasi

1. **Membangun dataset NER domain hukum Indonesia** dari anotasi token-level putusan PN Surabaya menjadi format IOB2/CoNLL yang kompatibel dengan KazNERD.
2. **Menyelaraskan label, path, dan loader** agar pipeline asli (CRF, BiLSTM-CNN-CRF, BERT, XLM-R) dapat dilatih pada dataset baru tanpa mengubah repo asli.
3. **Menguji generalisasi pipeline NER KazNERD** ketika diterapkan pada bahasa dan domain yang berbeda.
4. **Membuat eksperimen realistis di laptop CPU** dengan pengaturan minimum (tanpa GPU).
5. **Memenuhi tugas UAS**: menunjukkan kode modifikasi, hasil, dan analisa perbandingan dengan code asli.

---

## 5. c. Hasil yang Diperoleh

### 5.1 Lingkungan eksperimen

| Komponen | Nilai |
|---|---|
| CPU | 12th Gen Intel Core i5-1235U (12 thread) |
| RAM | 15 GiB |
| GPU | tidak ada (CPU-only) |
| OS | Ubuntu 24.04.5 LTS |
| Python | 3.11.18 (conda env `idner`) |
| PyTorch | 2.15.0+cpu |
| Transformers | 4.44.2 |
| Datasets | 2.21.0 |
| Evaluate | 0.4.3 |
| Seqeval | 1.2.2 |

### 5.2 Statistik dataset `ID_NER`

| Aspek | Nilai |
|---|---|
| Dokumen | 256 |
| Kalimat | 22.978 |
| Token | 1.928.227 |
| Token sumber | 1.994.151 |
| Token footer dibuang | 65.924 (12.905 baris) |
| Tipe entitas | 12 |
| Label (B/I + O) | 25 |
| Split | 18.380 / 2.306 / 2.292 kalimat |
| Dokumen per split | 156 / 50 / 50 |
| Panjang kalimat | min 1, median 109, rata-rata 83,92, maks 143 |
| Kalimat mencapai `max_tokens` | 10.833 (47,1%) |
| `O` | 1.879.393 (97,47%) |
| Non-`O` | 48.834 (2,53%) |
| Anotasi entitas (`B-`) | 11.961 |

#### Distribusi label

| Tipe | B- | I- | Total B/I | % token |
|---|---:|---:|---:|---:|
| `DEFN` | 6.697 | 20.983 | 27.680 | 1,436% |
| `JUDG` | 991 | 3.295 | 4.286 | 0,222% |
| `CRIA` | 977 | 2.441 | 3.418 | 0,177% |
| `ARTV` | 432 | 2.917 | 3.349 | 0,174% |
| `JUDP` | 503 | 1.654 | 2.157 | 0,112% |
| `REGI` | 473 | 1.313 | 1.786 | 0,093% |
| `VERN` | 833 | 789 | 1.622 | 0,084% |
| `PENA` | 260 | 1.203 | 1.463 | 0,076% |
| `PUNI` | 258 | 949 | 1.207 | 0,063% |
| `PROS` | 247 | 722 | 969 | 0,050% |
| `TIMV` | 266 | 536 | 802 | 0,042% |
| `ADVO` | 24 | 71 | 95 | 0,005% |
| `O` | — | — | 1.879.393 | 97,47% |
| **Total** | **11.961** | **36.873** | **48.834** | **2,53%** |

> Distribusi sangat tidak seimbang: `O` mendominasi 97,47%, sedangkan `ADVO` hanya 95 token. Kelas langka berpotensi memiliki F1 = 0.

### 5.3 Hasil per model pada `ID_NER` (strict IOB2, entity-level)

| Model | Split | Precision | Recall | F1 | Setting |
|---|---|---:|---:|---:|---|
| **CRF** | valid | 0,8782 | 0,7482 | **0,8080** | `max_iter=100`, full data |
| **CRF** | test | 0,8765 | 0,5894 | **0,7048** | `max_iter=100`, full data |
| **BiLSTM-CNN-CRF** | valid | 0,7576 | 0,7931 | **0,7750** | 10 epoch, seqeval |
| **BiLSTM-CNN-CRF** | test | 0,7679 | 0,6862 | **0,7248** | 10 epoch, seqeval |
| **BERT** | valid | 0,6416 | 0,6480 | **0,6448** | 1 epoch, 18.380 kalimat |
| **BERT** | test | 0,6916 | 0,5983 | **0,6416** | 1 epoch, 18.380 kalimat |
| **XLM-R base** | valid | 0,6506 | 0,6139 | **0,6317** | 1 epoch, 18.380 kalimat |
| **XLM-R base** | test | 0,6829 | 0,5492 | **0,6088** | 1 epoch, 18.380 kalimat |

Catatan: angka BiLSTM adalah hasil seqeval yang sudah dikali 100 (persen), diambil pada epoch terbaik (epoch 10). Log BiLSTM juga mencetak metrik internal `EvalPRF` pada baris `The Current Best ...` (dev 77,61 / test 72,99) yang **berbeda** dari seqeval; laporan memakai seqeval agar konsisten dengan model lain. Angka BERT/XLM-R adalah `micro avg` dari classification report seqeval.

#### F1 per kelas pada test set (perbandingan model)

| Tipe | Dukungan | CRF | BERT | XLM-R |
|---|---:|---:|---:|---:|
| `ADVO` | 4 / 2 / 3 | 0,6667 | 0,0000 | 0,0000 |
| `ARTV` | 70 / 50 / 63 | 0,5289 | 0,5037 | 0,3571 |
| `CRIA` | 165 / 115 / 141 | 0,5615 | 0,3313 | 0,5263 |
| `DEFN` | 899 / 637 / 732 | 0,5070 | 0,6316 | 0,6828 |
| `JUDG` | 198 / 142 / 146 | 0,9293 | 0,7868 | 0,5320 |
| `JUDP` | 100 / 69 / 77 | 0,9552 | 0,6000 | 0,0000 |
| `PENA` | 54 / 37 / 46 | 0,7200 | 0,2258 | 0,6720 |
| `PROS` | 49 / 26 / 37 | 0,9263 | 0,0000 | 0,0000 |
| `PUNI` | 49 / 29 / 35 | 0,7273 | 0,0000 | 0,0000 |
| `REGI` | 95 / 69 / 77 | 0,9071 | 0,7750 | 0,0000 |
| `TIMV` | 52 / 33 / 43 | 0,9307 | 0,9375 | 0,7711 |
| `VERN` | 155 / 118 / 133 | 0,9968 | 0,9958 | 0,9813 |

Angka dukungan ditulis berurutan: CRF / BERT / XLM-R. BiLSTM tidak mencetak laporan per kelas di log.

Temuan utama per kelas:

- `VERN`, `TIMV`, `JUDG`, `JUDP`, dan `REGI` relatif mudah dipelajari.
- `DEFN` (kelas terbesar) justru menjadi kelemahan CRF (F1 0,5070; recall 0,3637), sedangkan BERT/XLM-R lebih baik.
- `ADVO`, `PROS`, dan `PUNI` sering F1 = 0 pada model neural karena data sangat sedikit.
- `ADVO` pada CRF (F1 0,6667) **tidak boleh dibanggakan**: hanya 4 entitas uji, sehingga tidak stabil secara statistik.

### 5.4 Waktu training

| Model | Asli (KazNERD) | Modifikasi (ID_NER) |
|---|---|---|
| CRF | ±1 jam 42 menit (`max_iter=550`) | tidak tercatat di log (`max_iter=100`) |
| BiLSTM | ±412 s/epoch, best epoch 35 dari 1000 | ±96 s/epoch × 10 epoch ≈ 16 menit |
| BERT | 356 s untuk 500 kalimat, 1 epoch | 10.152 s ≈ 2 jam 49 menit, 18.380 kalimat, 1 epoch |
| XLM-R | 1.022 s untuk 500 kalimat, 1 epoch (`large`) | 12.037 s ≈ 3 jam 20 menit, 18.380 kalimat, 1 epoch (`base`) |

### 5.5 Bukti hasil (screenshot)

**Dataset ID_NER (modifikasi):**

![CRF pada ID_NER](laporan/img/idner-crf.png)

*Gambar 1. CRF pada ID_NER: valid micro F1 0,8080; test micro F1 0,7048.*

![BiLSTM pada ID_NER](laporan/img/idner-bilstm.png)

*Gambar 2. BiLSTM-CNN-CRF pada ID_NER: best dev seqeval F1 77,50%; best test seqeval F1 72,48% (epoch 10).*

![BERT pada ID_NER](laporan/img/idner-bert.png)

*Gambar 3. BERT mBERT pada ID_NER: valid F1 0,6448; test F1 0,6416 (1 epoch, 18.380 kalimat).*

![XLM-R training pada ID_NER](laporan/img/idner-xlmr-1.png)

*Gambar 4. XLM-R base pada ID_NER: eval F1 0,6317 (1 epoch).*

![XLM-R test pada ID_NER](laporan/img/idner-xlmr-2.png)

*Gambar 5. XLM-R base pada ID_NER: test F1 0,6088.*

**Dataset KazNERD asli (code asli):**

![CRF asli valid](laporan/img/asli-crf-2.png)

*Gambar 6. CRF asli pada KazNERD: halaman evaluasi test. Baseline full-data.*

![BiLSTM asli](laporan/img/asli-bilstm-2.png)

*Gambar 7. BiLSTM-CNN-CRF asli pada KazNERD: best dev 93,13%; best test 92,56% (epoch 35).*

![BERT asli](laporan/img/asli-bert-2.png)

*Gambar 8. BERT asli pada KazNERD: hanya 500 kalimat, 1 epoch (smoke test).*

![XLM-R asli](laporan/img/asli-xlmr-2.png)

*Gambar 9. XLM-R large asli pada KazNERD: hanya 500 kalimat, 1 epoch (smoke test).*

Screenshot lain tersedia di `laporan/img/` dan folder aslinya (`hasil-running-img/`, `ID_NER_models/hasil_running_idner/`).

---

## 6. d. Analisa Perbandingan dengan Code Asli

### 6.1 Perbandingan dataset

| Aspek | KazNERD (asli) | ID_NER (modifikasi) |
|---|---|---|
| Bahasa | Kazakh | Indonesia |
| Domain | berita televisi | putusan pengadilan |
| Kalimat | 112.702 | 22.978 |
| Token | 1.302.352 | 1.928.227 |
| Rata-rata token/kalimat | 11,56 | 83,92 |
| Tipe entitas | 25 | 12 |
| Label (B/I + O) | 51 | 25 |
| Anotasi entitas (`B-`) | 136.337 | 11.961 |
| Kepadatan entitas (non-`O`) | 20,41% | 2,53% |
| Rasio `O` : non-`O` | ±3,9 : 1 | ±38,5 : 1 |
| Split | 90.228 / 11.167 / 11.307 | 18.380 / 2.306 / 2.292 |
| Level split | kalimat | per dokumen (256 dokumen) |
| Anotasi | manual oleh 2 linguis | rule-based + review |

**Implikasi:** ID_NER memiliki kalimat jauh lebih panjang dan entitas jauh lebih jarang. Hanya 2,53% token adalah entitas, dibandingkan 20,41% pada KazNERD. Ini membuat tugas jauh lebih sulit, terutama untuk recall.

### 6.2 Perbandingan metrik (strict IOB2, entity-level)

| Model | Split | KazNERD asli P / R / F1 | ID_NER modifikasi P / R / F1 | Selisih F1 |
|---|---|---|---|---|
| CRF | valid | 0,9354 / 0,9184 / **0,9268** | 0,8782 / 0,7482 / **0,8080** | −0,1188 |
| CRF | test | 0,9324 / 0,9165 / **0,9244** | 0,8765 / 0,5894 / **0,7048** | −0,2196 |
| BiLSTM | valid | — / — / **0,9313** | 0,7576 / 0,7931 / **0,7750** | −0,1563 |
| BiLSTM | test | — / — / **0,9256** | 0,7679 / 0,6862 / **0,7248** | −0,2008 |
| BERT | valid | 0,5786 / 0,6142 / **0,5959** † | 0,6416 / 0,6480 / **0,6448** | +0,0489 † |
| BERT | test | 0,4335 / 0,5224 / **0,4738** † | 0,6916 / 0,5983 / **0,6416** | +0,1678 † |
| XLM-R | valid | 0,2532 / 0,1217 / **0,1654** †‡ | 0,6506 / 0,6139 / **0,6317** | +0,4663 †‡ |
| XLM-R | test | 0,2129 / 0,1655 / **0,1862** †‡ | 0,6829 / 0,5492 / **0,6088** | +0,4226 †‡ |

Keterangan:

- `†` Baseline asli hanya **500 kalimat, 1 epoch** (smoke test), bukan full data.
- `‡` Model asli memakai **XLM-R large**, modifikasi memakai **XLM-R base**.
- Angka baseline asli ditranskrip dari screenshot `hasil-running-img/`; verifikasi ulang sebelum submit.
- Angka ID_NER diambil dari log: `ID_NER_models/crf/crf_train.log`, `.../bilstm_cnn_crf/train_bilstm.log`, `.../bert/train_bert.log`, `.../bert/train_xlmr.log`.

**Interpretasi yang benar:**

- Perbandingan **full-data vs full-data hanya valid untuk CRF dan BiLSTM**.
- Pada kedua model itu, F1 test turun signifikan: CRF −21,96 poin, BiLSTM −20,08 poin.
- BERT/XLM-R **tidak boleh** disimpulkan "modifikasi lebih baik", karena baseline aslinya hanya 500 kalimat (dan XLM-R memakai model berbeda ukuran).

### 6.3 Faktor penyebab perbedaan

1. **Perbedaan domain dan bahasa.** Berita Kazakh vs putusan hukum Indonesia memiliki kosakata, struktur, dan gaya penulisan yang sangat berbeda.
2. **Volume data lebih kecil.** ID_NER hanya 22.978 kalimat (≈20% KazNERD). Semakin sedikit data, semakin sulit model generalisasi.
3. **Kepadatan entitas jauh lebih rendah.** 2,53% vs 20,41%. Model didominasi token `O`, sehingga cenderung memprediksi `O` dan recall turun. Terlihat pada CRF: precision tetap 0,8765, tetapi recall test jatuh ke 0,5894.
4. **Imbalance ekstrem.** `ADVO` hanya 95 token, `PROS` 969, `TIMV` 802. Kelas langka sulit dipelajari dan sering F1 = 0.
5. **Kualitas anotasi berbeda.** KazNERD dianotasi manual oleh dua linguis; ID_NER berasal dari aturan (rule-based) + review, sehingga berpotensi noise.
6. **Segmentasi kalimat.** 47,1% kalimat mencapai batas 128 token. Kalimat hukum sangat panjang sehingga konteks bisa terpotong.
7. **Truncation tokenizer.** BERT `max_length=160` memotong token: test 210.217 token menjadi 151.444 (≈28% hilang). XLM-R: 210.217 → 174.016 (≈17% hilang). Ini menurunkan recall model neural.
8. **Granularitas label.** 12 tipe ID_NER adalah tipe khas dokumen hukum (`DEFN`, `JUDG`, `JUDP`, `VERN`, dst.), berbeda dari 25 tipe KazNERD yang lebih umum.
9. **Perbedaan setting eksperimen.** CRF `max_iter` 550 vs 100; BiLSTM 35 vs 10 epoch; BERT 8 vs 1 epoch; XLM-R `large` vs `base`. Ini confound yang tidak bisa diabaikan.
10. **Ukuran test set berbeda.** 129.824 token (KazNERD) vs 210.217 token (ID_NER), sehingga varians metrik juga berbeda.

### 6.4 Status kesetaraan perbandingan

| Pasangan perbandingan | Status | Alasan |
|---|---|---|
| CRF full KazNERD vs CRF full ID_NER | **Cukup setara** | Sama-sama full data; `max_iter` berbeda (550 vs 100) |
| BiLSTM full KazNERD vs BiLSTM full ID_NER | **Cukup setara** | Sama-sama full data; epoch berbeda (35 vs 10) |
| BERT asli vs BERT ID_NER | **Tidak setara** | Asli 500 kalimat; ID_NER 18.380 kalimat |
| XLM-R asli vs XLM-R ID_NER | **Tidak setara** | 500 vs 18.380 kalimat; `large` vs `base` |

Agar perbandingan lebih adil, opsi yang bisa dilakukan (di luar cakupan laporan ini): menjalankan ulang semua model pada subset 500 kalimat yang sama, atau menjalankan ulang baseline penuh dengan epoch/`max_iter` yang disamakan.

### 6.5 Analisa per model

**CRF**

- Precision test tinggi (0,8765), tetapi recall rendah (0,5894). Artinya model cukup akurat saat memprediksi entitas, tetapi banyak entitas terlewat.
- Kelemahan terbesar pada `DEFN` (F1 0,5070; recall 0,3637) dan `CRIA` (F1 0,5615).
- Kuat pada `VERN` (0,9968), `JUDP` (0,9552), `TIMV` (0,9307), dan `JUDG` (0,9293).
- Penurunan dari 0,9244 → 0,7048 konsisten dengan kombinasi domain shift, imbalance, dan `max_iter` yang lebih rendah.

**BiLSTM-CNN-CRF**

- Test F1 0,7248, sedikit di atas CRF, tetapi masih undertrained (10 epoch; best dev dicapai tepat di epoch terakhir).
- Karena best dev terjadi di epoch 10, ada indikasi model masih bisa meningkat bila epoch ditambah.
- Perbandingan dengan baseline asli (epoch 35) belum sepenuhnya adil.

**BERT (mBERT)**

- Test F1 0,6416 dengan 1 epoch penuh. Precision 0,6916, recall 0,5983.
- Sangat kuat pada `VERN` (0,9958) dan `TIMV` (0,9375), tetapi nol pada `ADVO`, `PROS`, `PUNI`.
- `CRIA` dan `PENA` lemah (0,3313 dan 0,2258).
- Hasil ini **belum** bisa dibandingkan dengan baseline asli karena baseline hanya 500 kalimat.

**XLM-R base**

- Test F1 0,6088. Precision 0,6829, recall 0,5492.
- Kelemahan pada `JUDP`, `REGI`, `ADVO`, `PROS`, `PUNI` (F1 0).
- Model base (bukan large) dan hanya 1 epoch, sehingga hasil belum optimal.

**Peringkat model pada ID_NER (test):** BiLSTM (0,7248) > CRF (0,7048) > BERT (0,6416) > XLM-R (0,6088). Pada valid: CRF (0,8080) > BiLSTM (0,7750) > BERT (0,6448) > XLM-R (0,6317).

### 6.6 Keterbatasan

- Baseline BERT/XLM-R asli bukan full-data, sehingga perbandingan **tidak apple-to-apple**.
- XLM-R asli memakai `large`, modifikasi memakai `base`.
- Hyperparameter ID_NER belum di-tuning; hasil adalah batas bawah (lower bound), bukan performa maksimal.
- CRF dan BiLSTM ID_NER memakai setting lebih kecil daripada asli.
- Test set dievaluasi berulang oleh BiLSTM pada setiap epoch (bukan sekali di akhir).
- Waktu training CRF ID_NER tidak tercatat di log.
- Hasil bergantung pada versi library dan mesin (CPU), sehingga angka bisa sedikit berbeda bila diulang.

---

## 7. Kesimpulan

1. Modifikasi berhasil membuat dataset NER baru (`ID_NER`) dari anotasi token-level putusan PN Surabaya dalam format IOB2 yang kompatibel dengan KazNERD: 25 label, 22.978 kalimat, 1.928.227 token, split per dokumen tanpa kebocoran.
2. Pipeline asli (CRF, BiLSTM-CNN-CRF, BERT, XLM-R) berhasil dijalankan pada dataset baru tanpa mengubah repo asli, melalui folder `ID_NER_models/`.
3. Pada perbandingan full-data yang cukup setara (CRF dan BiLSTM), terjadi penurunan F1 test yang besar: CRF 0,9244 → 0,7048 dan BiLSTM 0,9256 → 0,7248.
4. Penurunan tersebut dapat dijelaskan oleh perbedaan domain/bahasa, volume data lebih kecil, kepadatan entitas jauh lebih rendah (2,53% vs 20,41%), imbalance ekstrem, anotasi rule-based, dan pemotongan kalimat panjang.
5. Perbandingan BERT/XLM-R belum dapat disimpulkan karena baseline asli hanya 500 kalimat dan XLM-R memakai ukuran model berbeda.
6. Secara keseluruhan, modifikasi membuktikan bahwa pipeline KazNERD **dapat digunakan ulang** untuk dataset lain, tetapi performa sangat bergantung pada karakteristik dataset dan setting eksperimen.

---

## 8. Lampiran

### 8.1 Daftar file kode modifikasi

| File | Jenis | Keterangan |
|---|---|---|
| `scripts/build_kaznerd_format.py` | baru | konverter CSV → IOB2 KazNERD |
| `ID_NER_models/bert/kaznerd.py` | adaptasi | loader dataset 25 label |
| `ID_NER_models/bert/run_finetune_idner.py` | adaptasi | training BERT/XLM-R |
| `ID_NER_models/bert/run_predict_idner.py` | adaptasi | inferensi satu kalimat |
| `ID_NER_models/crf/runCRF_IDNER.py` | adaptasi | training CRF |
| `ID_NER_models/crf/features.py` | salinan | fitur CRF (tidak diubah) |
| `ID_NER_models/crf/conlleval.py` | salinan | evaluator CoNLL (tidak diubah) |
| `ID_NER_models/bilstm_cnn_crf/` | salinan + adaptasi | pipeline BiLSTM |
| `ID_NER_models/bilstm_cnn_crf/run_train.sh` | baru | launcher CPU |
| `ID_NER_models/requirements.txt` | baru | dependensi terkunci |

### 8.2 Perintah menjalankan model

Aktivasi environment:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate idner
BASE="/home/hujan/Documents/Kuliah/semester-7/Ekstraksi Informasi/tugas-akhir/code/KazNERD/ID_NER_models"
```

CRF:

```bash
cd "$BASE/crf"
python runCRF_IDNER.py 2>&1 | tee crf_train.log
```

BiLSTM-CNN-CRF:

```bash
cd "$BASE/bilstm_cnn_crf"
bash run_train.sh 2>&1 | tee train_bilstm.log
```

BERT:

```bash
cd "$BASE/bert"
python run_finetune_idner.py bert 2>&1 | tee train_bert.log
```

XLM-R:

```bash
cd "$BASE/bert"
python run_finetune_idner.py roberta 2>&1 | tee train_xlmr.log
```

Prediksi satu kalimat:

```bash
cd "$BASE/bert"
python run_predict_idner.py \
  bert-base-multilingual-cased-finetuned-ner-idner \
  "Terdakwa dijatuhi pidana penjara selama dua tahun." \
  --model bert
```

### 8.3 Potongan kode kunci

**Daftar label 25 (`ID_NER_models/bert/kaznerd.py`):**

```python
LABEL_NAMES = [
    "O",
    "B-ADVO", "I-ADVO",
    "B-ARTV", "I-ARTV",
    "B-CRIA", "I-CRIA",
    "B-DEFN", "I-DEFN",
    "B-JUDG", "I-JUDG",
    "B-JUDP", "I-JUDP",
    "B-PENA", "I-PENA",
    "B-PROS", "I-PROS",
    "B-PUNI", "I-PUNI",
    "B-REGI", "I-REGI",
    "B-TIMV", "I-TIMV",
    "B-VERN", "I-VERN",
]
```

**Normalisasi tag (`scripts/build_kaznerd_format.py`):**

```python
def normalize_tag(raw: str) -> str:
    raw = raw.strip()
    if raw == "O":
        return raw
    if raw.startswith(("B_", "I_")):
        tag = raw.replace("_", "-", 1)
        if tag not in LABEL_SET:
            raise ValueError(f"Tag tidak dikenal: {raw!r}")
        return tag
    if raw in LABEL_SET:
        return raw
    raise ValueError(f"Tag tidak dikenal: {raw!r}")
```

**Segmentasi kalimat (inti):**

```python
boundary = False
if ends_sentence(token) and not inside_entity and not is_abbreviation(token):
    next_core = next_token.lstrip("\"'“‘«([{")
    if not LOWERCASE_RE.match(next_core):
        boundary = True

if max_tokens and len(buf_tokens) >= max_tokens and not inside_entity:
    boundary = True
```

**Perbaikan mask BiLSTM (`trainer.py` dan `test.py`):**

```python
# Sebelum: mask = word > 0   (salah: <unk>=0 dibuang, <pad>=1 dianggap valid)
mask = word != 1             # benar: hanya <pad> yang di-mask
```

**Perbaikan format persen seqeval (`trainer.py`):**

```python
f_seq = seqeval.metrics.f1_score(gold_labels, predict_labels, mode='strict') * 100
p_seq = seqeval.metrics.precision_score(gold_labels, predict_labels, mode='strict') * 100
r_seq = seqeval.metrics.recall_score(gold_labels, predict_labels, mode='strict') * 100
```

### 8.4 Cara membuat PDF

```bash
# Opsi 1: pandoc
pandoc UAS-Modif-NIM.md -o UAS-Modif-NIM.pdf

# Opsi 2: VS Code
# buka file .md -> Command Palette -> "Markdown PDF: Export (pdf)"
```

---

## 9. Referensi

1. Yeshpanov, R., Khassanov, Y., & Varol, H. A. (2022). *KazNERD: Kazakh Named Entity Recognition Dataset*. LREC 2022, hlm. 417–426. <https://aclanthology.org/2022.lrec-1.44>
2. Repo KazNERD: <https://github.com/IS2AI/KazNERD>
3. Dokumentasi Hugging Face `datasets`, `transformers`, dan `evaluate`.
4. Dokumentasi `sklearn-crfsuite` dan `seqeval`.
5. Dataset internal: `PN-Sby-230411100145-fulltext-token.csv` (anotasi token-level putusan PN Surabaya).
