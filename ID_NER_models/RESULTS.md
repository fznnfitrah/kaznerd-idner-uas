# RESULTS

Catat hasil run nyata di sini. Jangan mengisi angka sebelum benar-benar dijalankan.

## Lingkungan

- Tanggal:
- Mesin/CPU:
- RAM:
- Python / torch / transformers / datasets:
- GPU: tidak ada (CPU)

## Smoke test

| Model | Perintah | Status | Waktu | Catatan |
|---|---|---|---|---|
| CRF | `MAX_TRAIN_SENTS=2000 MAX_ITER=20 ...` | belum | | |
| BiLSTM | `max_count=200 epochs=1` | belum | | |
| BERT | `MAX_TRAIN_SAMPLES=2000 EPOCHS=1 ...` | belum | | |
| XLM-R | `MAX_TRAIN_SAMPLES=2000 EPOCHS=1 ... roberta` | belum | | |

## Full / minimum run

| Model | Split | Precision | Recall | F1 (strict IOB2) | Waktu | Peak RAM |
|---|---|---:|---:|---:|---|---|
| CRF | valid | | | | | |
| CRF | test | | | | | |
| BiLSTM | valid | | | | | |
| BiLSTM | test | | | | | |
| BERT | valid | | | | | |
| BERT | test | | | | | |
| XLM-R | valid | | | | | |
| XLM-R | test | | | | | |

## Catatan

- Kelas langka (`ADVO` 95 token) kemungkinan F1=0.
- Bandingkan hanya metrik yang sama (strict IOB2, entity-level).
