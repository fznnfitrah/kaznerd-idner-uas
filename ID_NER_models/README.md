# ID_NER_models

Salinan kode model KazNERD yang diadaptasi untuk dataset **ID_NER** (25 label, format IOB2).
Folder asli (`crf/`, `BiLSTM_CNN_CRF/`, `bert/`) **tidak diubah**.

## Struktur

```
ID_NER_models/
├── data/                  # symlink ke ../../ID_NER/IOB2_*.txt
├── crf/                   # runCRF_IDNER.py + features.py + conlleval.py
├── bilstm_cnn_crf/        # salinan BiLSTM_CNN_CRF + Config/config.cfg yang disesuaikan
├── bert/                  # kaznerd.py (25 label), run_finetune_idner.py, run_predict_idner.py
├── requirements.txt
└── RESULTS.md
```

## Environment

```bash
conda create -n idner python=3.11 -y
conda activate idner
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`requirements.txt` memakai `datasets==2.21.0` karena loader dataset berbasis script
(`bert/kaznerd.py`) masih didukung di versi itu. `evaluate==0.4.3` dipakai sebagai
pengganti `datasets.load_metric` yang sudah dihapus.

## Data

`data/IOB2_{train,valid,test}.txt` adalah symlink ke `../../ID_NER/`.
Label: 25 (`O` + 12 tipe entitas x `B-`/`I-`).

Statistik: 18.380 / 2.306 / 2.292 kalimat (train/valid/test), 1.928.227 token,
rata-rata 83,92 token/kalimat, maksimum 143 token.

> Distribusi sangat tidak seimbang: `O` = 97,47%, `ADVO` hanya 95 token.
> Skor per-kelas untuk kelas langka bisa 0 atau tidak terdefinisi.

## Model

### 1. CRF

```bash
cd crf
python runCRF_IDNER.py
```

Smoke test cepat:

```bash
cd crf
MAX_TRAIN_SENTS=2000 MAX_EVAL_SENTS=500 MAX_ITER=20 python runCRF_IDNER.py
```

- Default: full data, `max_iter=100`, `c1=0.1`, `c2=0.01`.
- Model disimpan ke `crf_idner.joblib` (ubah dengan `CRF_MODEL_OUT`).
- Jika RAM tidak cukup, turunkan `MAX_TRAIN_SENTS` (mis. 8000).

### 2. BiLSTM-CNN-CRF

```bash
cd bilstm_cnn_crf
bash run_train.sh
```

Semua parameter ada di `Config/config.cfg` (sudah disetel minimum: `batch_size=32`,
`epochs=10`, `lstm_hiddens=128`, `save_model=True`). Untuk smoke test, ubah sementara
`max_count = 200` dan `epochs = 1` di config.

- Checkpoint terbaik: `Save_BModel/ner_model.pt`.
- Data loader menulis `data/IOB2_*.txt.shuffle`; folder `ID_NER/` tetap bersih.

### 3. BERT

```bash
cd bert
python run_finetune_idner.py bert
```

Smoke test:

```bash
cd bert
MAX_TRAIN_SAMPLES=2000 MAX_EVAL_SAMPLES=500 MAX_TEST_SAMPLES=500 EPOCHS=1 \
  python run_finetune_idner.py bert
```

### 4. XLM-RoBERTa (base)

```bash
cd bert
python run_finetune_idner.py roberta
```

Memakai `xlm-roberta-base` (bukan `-large`) agar muat di RAM laptop.
Run pertama akan mengunduh model (~1,1 GB).

### Prediksi satu kalimat

```bash
cd bert
python run_predict_idner.py <checkpoint_dir> "Terdakwa dijatuhi pidana penjara." --model bert
```

## Override umum (BERT/XLM-R)

| Env | Default | Keterangan |
|---|---|---|
| `MAX_TRAIN_SAMPLES` | full | batasi jumlah kalimat train |
| `MAX_EVAL_SAMPLES` | full | batasi valid + test |
| `EPOCHS` | 1 | epoch training |
| `BATCH_SIZE` | 8 (bert) / 4 (roberta) | batch per device |
| `GRAD_ACCUM` | 2 (bert) / 4 (roberta) | gradient accumulation |
| `MAX_SEQ_LEN` | 160 | cukup untuk kalimat terpanjang (143 token) |
| `MODEL_CHECKPOINT` | model default | ganti checkpoint HF |

## Perbedaan dari kode asli

| File | Perubahan |
|---|---|
| `bert/kaznerd.py` | 25 label ID_NER; path `../data/`; yield kalimat terakhir |
| `bert/run_finetune_idner.py` | `evaluate` (bukan `load_metric`); `save_strategy="epoch"`; `max_length=160`; XLM-R base; batch/grad-accum laptop |
| `bert/run_predict_idner.py` | label 25; path checkpoint fleksibel; alignment lebih aman |
| `bilstm_cnn_crf/Config/config.cfg` | path `../data/`, batch 32, epoch 10, hidden 128, `save_model=True` |
| `bilstm_cnn_crf/main.py`, `DataUtils/mainHelp.py` | hapus `from imp import reload` (Python 3.12+) |
| `bilstm_cnn_crf/run_train.sh` | CPU + `OMP/MKL_NUM_THREADS=4` (menggantikan `run_train_p.sh` yang CUDA) |
| `crf/runCRF_IDNER.py` | path `../data/`, `max_iter=100`, simpan model, subsample via env |

## Catatan

- **Default = full data, epoch minimal.** Di CPU, BERT/XLM-R full 1 epoch bisa
  memakan waktu berjam-jam. Estimasi belum diukur; catat hasil nyata di `RESULTS.md`.
- Evaluasi test sebaiknya dilakukan sekali di akhir; gunakan validasi untuk memilih konfigurasi.
- `DataUtils/Embed_From_Pretrained.py` adalah kode legacy yang tidak dipakai (mengimpor
  `hyperparams` yang tidak ada); dibiarkan agar salinan tetap lengkap.
