Rencana Analisis Repo KazNERD
1. Tujuan
Repo ini berisi dataset NER bahasa Kazakh dan kode untuk tiga pendekatan: CRF, BiLSTM-CNN-CRF, serta BERT/XLM-RoBERTa. Analisis dan percobaan diarahkan untuk:

Memastikan dataset dan pembagian train/valid/test tersedia.
Memahami cara menjalankan model serta mendapatkan nilai evaluasi.
Menguji apakah eksperimen realistis dijalankan pada laptop yang tersedia.
Mencatat kendala reproduksi sebelum melakukan eksperimen penuh.
Membandingkan hasil eksperimen dengan metrik dan pengaturan yang dilaporkan penelitian.
2. Ringkasan awal
README menyatakan KazNERD berisi 112.702 kalimat, 136.333 anotasi entitas, dan 25 kelas entitas, dengan format label IOB2. File train, validasi, dan test tersedia di repo, jadi dataset dasarnya tidak perlu diunduh terpisah. Jumlah baris kosong sebagai pemisah kalimat pada file utama cocok dengan pembagian 90.228 train, 11.167 validasi, dan 11.307 test.

README juga mengutip hasil penelitian dengan exact-match F1 97,22% pada test set. Angka ini adalah hasil yang dilaporkan penelitian, bukan jaminan bahwa menjalankan kode saat ini akan menghasilkan angka yang sama. Perlu dicocokkan model, konfigurasi, versi pustaka, dan definisi metriknya.

3. Isi repo: fungsi setiap file
Root repo
README.md — gambaran dataset, panduan instalasi dan menjalankan tiga pendekatan, serta sitasi penelitian.
LICENSE.md — informasi lisensi pada tingkat repo.
.gitignore — aturan file yang diabaikan Git.
KazNERD_Annotation_Guidelines.pdf — pedoman anotasi untuk kelas entitas; dokumen berbahasa Kazakh.
Dataset KazNERD/
Readme.md — menjelaskan dataset berformat IOB2/CoNLL dan adanya variasi file yang menyertakan ID kalimat.
IOB2_train.txt — data latih.
IOB2_valid.txt — data validasi untuk pemilihan model dan pemeriksaan performa selama pengembangan.
IOB2_test.txt — data uji untuk evaluasi akhir.
IOB2_train2.txt, IOB2_valid2.txt, dan IOB2_test2.txt — versi split yang menyertakan ID kalimat. Periksa formatnya sebelum dipakai; skrip model utama mengarah ke file IOB2 tanpa ID.
Model BERT/XLM-RoBERTa: bert/
kaznerd.py — loader dataset untuk membaca split KazNERD dan membuat label kelas untuk Hugging Face Datasets.
run_finetune_kaznerd.py — fine-tuning BERT multilingual atau XLM-RoBERTa, lalu menghitung metrik pada validasi dan test.
run_predict_kaznerd.py — prediksi label entitas untuk satu kalimat menggunakan checkpoint yang diberikan.
Model CRF: crf/
runCRF_KazNERD.py — membaca split, membuat fitur, melatih CRF, dan menampilkan laporan evaluasi validasi/test.
features.py — membuat fitur token, seperti bentuk huruf, prefiks/sufiks, dan konteks token di sekitarnya.
conlleval.py — menghitung evaluasi bergaya CoNLL.
Model BiLSTM-CNN-CRF: BiLSTM_CNN_CRF/
README.md — keterangan singkat implementasi BiLSTM-CNN-CRF.
LICENSE — lisensi subproyek ini.
init.py — penanda modul Python.
.gitignore — aturan file yang diabaikan Git pada subproyek.
main.py — entry point untuk membaca argumen, menyiapkan konfigurasi, lalu melatih atau menguji model.
run_train_p.sh — skrip peluncuran training; saat ini memilih cuda:0 dan memanggil pemrosesan data.
trainer.py — loop training, evaluasi, early stopping, dan penyimpanan model.
test.py — memuat checkpoint dan melakukan inferensi/menulis hasil prediksi.
Konfigurasi
Config/README.md — dokumentasi parameter konfigurasi.
Config/config.cfg — nilai parameter model, path dataset, ukuran batch, epoch, dan lokasi penyimpanan.
Config/config.py — pembaca properti konfigurasi. Perlu diperhatikan: konstruktor menulis ulang file konfigurasi saat dijalankan.
Utilitas data dan evaluasi
DataUtils/README.md — ringkasan fungsi utilitas.
DataUtils/init.py — penanda paket Python.
DataUtils/Alphabet.py — membangun kamus token, karakter, dan label.
DataUtils/Batch_Iterator.py — mengubah instance menjadi batch tensor dan melakukan padding.
DataUtils/Batch_Iterator_torch.py — varian iterator batch berbasis tensor PyTorch.
DataUtils/Common.py — konstanta umum, seed, token padding/unknown, dan penamaan perangkat.
DataUtils/Embed.py — memuat pretrained embedding dan menangani kata yang tidak ditemukan.
DataUtils/Embed_From_Pretrained.py — helper lama untuk membuat embedding dari file pretrained; mengimpor hyperparams, yang tidak tampak tersedia dalam daftar file repo.
DataUtils/Load_Pretrained_Embed.py — fungsi alternatif untuk memuat embedding pretrained.
DataUtils/Optim.py — pembungkus optimizer PyTorch dan pengaturan learning rate.
DataUtils/Pickle.py — fungsi simpan/muat objek pickle.
DataUtils/eval.py — menghitung precision, recall, dan F1 berbasis entitas.
DataUtils/eval_bio.py — evaluator BIO yang menyediakan variasi exact, binary, dan proportional.
DataUtils/mainHelp.py — menghubungkan preprocessing, kamus, iterator, model, dan checkpoint.
DataUtils/pickle_test.py — contoh/uji sederhana terkait pickle.
DataUtils/tagSchemeConverter.py — utilitas konversi skema label BIO/IOB/BIOES.
DataUtils/utils.py — fungsi umum, termasuk penyimpanan model dan pemilihan skor terbaik.
Data loader
Dataloader/README.md — ringkasan modul pemuatan data.
Dataloader/DataLoader_NER.py — membaca file token-label, membentuk instance kalimat, dan menulis file .shuffle.
Dataloader/Instance.py — struktur penyimpanan token, karakter, label, dan indeksnya.
Model dan helper model
models/init.py — penanda paket model.
models/BiLSTM.py — encoder BiLSTM berbasis embedding kata.
models/BiLSTM_CNN.py — encoder yang menggabungkan CNN karakter dan BiLSTM.
models/CRF.py — layer CRF untuk menghitung loss urutan dan mendekode label terbaik.
models/Sequence_Label.py — merangkai encoder dan CRF menjadi model sequence labeling.
models/initialize.py — inisialisasi bobot layer.
models/modelHelp.py — helper untuk mengurutkan input berdasarkan panjang urutan.
Tools/README.md — petunjuk penggunaan evaluator CoNLL.
Tools/conlleval — skrip evaluator CoNLL.
4. Cara mendapatkan nilai evaluasi
Pastikan environment dan path data benar. README menyarankan Python 3.8. Untuk BiLSTM dan BERT, dokumentasi menyebut PyTorch 1.7.1; versi pustaka untuk beberapa komponen lain tidak dipatok secara lengkap.
Pilih satu model sebagai percobaan awal. CRF lebih sederhana secara arsitektur, sedangkan BERT/XLM-RoBERTa membutuhkan model pretrained dari internet.
Jalankan training dan simpan log. Catat perintah, konfigurasi, versi pustaka, seed, serta output evaluasi.
Gunakan validasi untuk memilih model. Setelah pilihan model ditetapkan, hitung skor test satu kali sebagai evaluasi akhir agar test set tidak menjadi bahan pemilihan model.
Catat precision, recall, dan exact entity-level F1. Skrip CRF dan BERT menggunakan seqeval dengan mode strict IOB2. BiLSTM-CNN-CRF menampilkan hasil evaluator internal dan seqeval; bandingkan metrik yang sama, bukan sekadar angka yang kebetulan sama-sama disebut F1.
Bandingkan dengan paper. README mengutip F1 exact-match 97,22%, tetapi model dan protokol yang menghasilkan angka tersebut perlu diverifikasi langsung dari artikel penelitian. Jangan menganggap hasil satu eksekusi berbeda model sebagai replikasi angka paper.
5. Kelayakan di laptop
Spesifikasi yang diberikan: Intel Core i5-1235U, RAM 8 GB, tanpa GPU diskret, Ubuntu 23.04.

CRF: secara prinsip dapat berjalan di CPU, tetapi skrip membuat fitur sebagai struktur Python untuk seluruh data. Penggunaan RAM dan waktu training bisa tinggi; risiko kehabisan memori tetap ada.
BiLSTM-CNN-CRF: dapat diarahkan ke CPU, tetapi skrip shell bawaan memilih cuda:0. Konfigurasi juga memakai batch_size = 1024, dan iterator membentuk batch tensor untuk dataset sebelum training. Pada RAM 8 GB, pemrosesan penuh berisiko lambat atau kehabisan memori. Perlu penyesuaian konfigurasi dan uji subset sebelum training penuh.
BERT multilingual: bisa dijalankan secara teori pada CPU dengan pengaturan yang sesuai, tetapi training dataset sebesar ini kemungkinan sangat lambat dan kebutuhan memori perlu dipantau. Konfigurasi saat ini menggunakan batch size 128.
XLM-RoBERTa-large: paling tidak disarankan untuk laptop ini. Tidak ada GPU diskret, RAM hanya 8 GB, dan model pretrained harus diunduh.
Sistem operasi dan dependensi: Ubuntu 23.04 sudah tua/tidak lagi didukung. Kode menargetkan Python dan PyTorch lama, sementara beberapa API Hugging Face dalam kode dapat bermasalah pada versi pustaka yang lebih baru. Jangan langsung memasang versi terbaru tanpa menguji kompatibilitas.
Penyimpanan: file dataset sudah ada, tetapi model pretrained dan artefak eksperimen menambah kebutuhan ruang. “Disk oke” belum cukup untuk menilai kapasitas yang tersedia.
Kesimpulan sementara: menjalankan eksperimen kecil CPU mungkin realistis, tetapi training penuh pada semua model bukan pilihan yang aman atau efisien untuk spesifikasi ini. Mulai dari subset kecil, pantau RAM, dan jangan mulai dengan XLM-RoBERTa-large.

6. Masalah yang perlu diperiksa sebelum menjalankan
run_train_p.sh memilih CUDA, sehingga kemungkinan gagal bila dijalankan tanpa GPU CUDA.
Di konfigurasi BiLSTM, save_model = False; kode penyimpanan model mensyaratkan save_model aktif. Akibatnya checkpoint terbaik mungkin tidak tersimpan meski save_best_model = True.
Config/config.py menulis ulang config.cfg saat konfigurasi dibuat. Simpan salinan konfigurasi sebelum menjalankan eksperimen.
Proses preprocessing BiLSTM menghapus direktori pickle yang ditentukan sebelum membuat ulang data. Data loader juga menulis file .shuffle.
Training CRF tidak tampak menyimpan model checkpoint. Output utamanya adalah laporan metrik ke terminal.
Skrip BERT menggunakan load_metric dan loader dataset berbasis skrip lokal. API ini bergantung pada versi datasets; versi terbaru bisa tidak kompatibel dengan pola kode lama.
Skrip BERT menetapkan save_strategy="no". Periksa apakah hasil training benar-benar disimpan sebelum mencoba memakai run_predict_kaznerd.py, yang memerlukan checkpoint.
Loader dataset mengandalkan pemisah baris kosong untuk menyelesaikan kalimat. Perubahan format file, termasuk versi yang memiliki ID, perlu diverifikasi sebelum dipakai.
Gunakan validation untuk memilih konfigurasi/model dan jangan memakai skor test berulang kali sebagai dasar perubahan eksperimen.
7. Rencana kerja yang disarankan
Baca artikel yang dirujuk README dan catat model, split, metrik, serta konfigurasi yang ingin direplikasi.
Pastikan dataset utama terbaca dan format token-label sesuai IOB2.
Pilih satu baseline yang realistis untuk CPU; coba subset kecil terlebih dahulu.
Periksa apakah skrip menghasilkan checkpoint dan laporan metrik yang diperlukan.
Jika smoke test berhasil, jalankan eksperimen penuh sambil mencatat penggunaan RAM, waktu, konfigurasi, dan log.
Evaluasi test set sekali dengan metrik strict IOB2 yang konsisten.
Bandingkan hasil dengan angka paper dan jelaskan perbedaan lingkungan atau pengaturan sebagai keterbatasan replikasi.
Catatan: ini adalah analisis statis berdasarkan file repo; kode belum dijalankan, jadi kompatibilitas dan nilai evaluasi aktual belum terverifikasi.
