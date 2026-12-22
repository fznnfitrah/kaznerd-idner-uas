# Dataset NER Putusan PN Surabaya (format KazNERD)

Dataset ini dikonversi dari anotasi token-level `PN-Sby-230411100145-fulltext-token.csv`.

## Sumber dan cara membuat ulang

- Sumber: `/home/hujan/Documents/Kuliah/semester-7/Ekstraksi Informasi/Kode Tugas/Dataset/PN-Sby-230411100145-fulltext-token.csv`
- Perintah: `scripts/build_kaznerd_format.py --token-csv '/home/hujan/Documents/Kuliah/semester-7/Ekstraksi Informasi/Kode Tugas/Dataset/PN-Sby-230411100145-fulltext-token.csv' --output-dir ID_NER --force`
- Split: `doc` | seed `42` | rasio `[0.8, 0.1, 0.1]`
- Batas token per kalimat: `128` (0 = tanpa batas)
- Footer halaman dibuang: `True` (12,905 baris, 65,924 token)

## Format

- Satu baris: `token LABEL`
- Baris kosong memisahkan kalimat.
- Label memakai skema IOB2: `O`, `B-<TIPE>`, `I-<TIPE>`.
- Varian `with_sentID/` menambahkan baris `AID<nomor> O` di awal setiap kalimat.

## Statistik

- Sumber token: 1,994,151
- Footer dibuang: 65,924 token
- Token output: 1,928,227
- Kalimat output: 22,978
- Dokumen: 256

| Split | Dokumen | Kalimat | Token |
|---|---:|---:|---:|
| train | 156 | 18,380 | 1,501,204 |
| valid | 50 | 2,306 | 216,806 |
| test | 50 | 2,292 | 210,217 |

## Panjang kalimat

| Metrik | Nilai |
|---|---:|
| Minimum | 1 |
| Median | 109.0 |
| Rata-rata | 83.92 |
| Maksimum | 143 |
| Mencapai batas max_tokens | 10,833 (47.1%) |

## Label

```
O
B-ADVO
I-ADVO
B-ARTV
I-ARTV
B-CRIA
I-CRIA
B-DEFN
I-DEFN
B-JUDG
I-JUDG
B-JUDP
I-JUDP
B-PENA
I-PENA
B-PROS
I-PROS
B-PUNI
I-PUNI
B-REGI
I-REGI
B-TIMV
I-TIMV
B-VERN
I-VERN
```

## Catatan kualitas data

- Anotasi berasal dari aturan (rule-based), bukan anotasi manual penuh.
- Segmentasi dilakukan ulang agar tidak memotong entitas dan singkatan.
- Split dilakukan per dokumen agar tidak ada kebocoran dokumen antar-split.
- Kalimat yang 'mencapai batas max_tokens' adalah potongan paksa, bukan batas kalimat alami. Naikkan `--max-tokens` bila ingin konteks lebih panjang.
- Distribusi label sangat tidak seimbang; kelas langka (mis. `ADVO`) hanya puluhan token dan sulit dipelajari model.
- Kode KazNERD (`bert/kaznerd.py`, `run_predict_kaznerd.py`) masih meng-hardcode 51 label KazNERD. Sesuaikan dengan `labels.txt` (25 label) sebelum training.
