# Tugas 6 – LLM dengan RAG: Pengolahan Citra Berlapis untuk Karakter Anime

**Nama:** Sandy Fauzi Amrulloh
**NPM:** 140310240054
**Program Studi:** S1 Fisika, FMIPA Universitas Padjadjaran
**Mata Kuliah:** Machine Learning (dikembangkan dari `Modul-6-LLM+Agno`)

Tugas ini saya kerjakan sekaligus sebagai bagian dari plugin After Effects yang sedang saya buat, yaitu SYNESIS Parts Studio. Plugin ini memisahkan satu ilustrasi anime menjadi layer RGBA (rambut, wajah, mata, badan) supaya bisa dianimasikan seperti Live2D. Untuk tugas ini, saya ambil bagian yang berhubungan dengan RAG saja. LLM diberi pengetahuan dari paper dan aturan layering, lalu saya bandingkan jawabannya dengan dan tanpa RAG pada model yang sama.

## Instruksi tugas dan pemenuhannya

| No | Instruksi | Pemenuhan |
| :---: | :--- | :--- |
| 1 | Kumpulkan minimal 3 file berpengetahuan seragam dan spesifik, jadikan 1 PDF | 8 dokumen tentang pemisahan layer citra anime digabung menjadi `data/Kompendium_Pengolahan_Citra_Layering_Anime.pdf` (157 halaman) |
| 2 | Clone repository LLM with RAG | Struktur mengikuti `Modul-6-LLM+Agno`, satu skrip untuk tiap tutorial (lihat tabel isi proyek) |
| 3 | Buat `.env` dan isi API key Groq | `.env` berisi `GROQ_API_KEY` dan tidak ikut repositori; contoh isiannya ada di `.env.example` |
| 4 | Bandingkan hasil generatif tanpa dan dengan RAG pada model yang sama | `4_evaluasi_perbandingan.py` menjalankan 9 pertanyaan pada `qwen/qwen3.8-27b` (Groq) |
| 5 | Catat hasil dengan format Template Laporan | `Laporan_Tugas_6_RAG_Sandy_Fauzi_Amrulloh_140310240054.pdf`: dua tabel 4 kolom sesuai template, satu untuk tiap model, beserta gambar hasil masking |
| 6 | Lampirkan repository atau ZIP | Repositori ini dan berkas ZIP pengumpulan |
| + | Fitur tambahan dengan algoritma yang dijelaskan runut | Hybrid retrieval, routing per paper, guardrail, Layering Rule Advisor, dan uji pada plugin After Effects |

## Isi proyek

| File | Padanan di modul | Fungsi |
| :--- | :--- | :--- |
| `1_index_rag.py` | `Tutorial RAG.py` | Membaca PDF, memotong per chunk, lalu menyimpan ke LanceDB dan indeks TF-IDF |
| `2_llm_tanpa_rag.py` | `Tutorial Simple LLM w Agno.py` | Bertanya ke agent Agno tanpa RAG |
| `3_llm_dengan_rag.py` | `Tutorial Panggil Knowledge.py` | Bertanya ke agent yang sama dengan konteks dari RAG |
| `4_evaluasi_perbandingan.py` | (tambahan) | Menjalankan 9 pertanyaan uji, menghitung skor fakta dan cakupan halaman sumber |
| `rag_engine.py` | (tambahan) | Mesin RAG yang dipakai keempat skrip di atas |
| `data/` | `Dummy.csv` | PDF kompendium, peta halaman per dokumen, dan 30 potongan catatan teknis kurasi |
| `hasil/` | – | Hasil evaluasi (JSON) dan gambar perbandingan |
| `Laporan_Tugas_6_RAG_Sandy_Fauzi_Amrulloh_140310240054.pdf` | Template Laporan | Laporan A4 berisi tabel 4 kolom untuk Qwen3.8:27B dan Qwen3.5:9B, beserta gambar hasil masking |

Folder `_artefak/` berisi skrip pembangkit (penggabung PDF, uji visual, pembuat laporan) beserta file hasilnya. Folder ini masuk `.gitignore` karena bukan inti tugas, dan sebagian skripnya bergantung pada pipeline plugin yang tidak ada di repositori ini.

## Basis pengetahuan

| No | Dokumen | Halaman |
| :---: | :--- | :---: |
| 1 | See-through (arXiv:2602.03749) – dekomposisi layer karakter anime | 1–23 |
| 2 | PrismLayers (arXiv:2505.22523) – dataset multi-layer RGBA transparan | 24–43 |
| 3 | LaMa (arXiv:2109.07161) – inpainting dengan Fast Fourier Convolution | 44–54 |
| 4 | IS-Net / DIS (arXiv:2203.03041) – pemisahan latar presisi tinggi | 55–83 |
| 5 | SAM-HQ (arXiv:2306.01567) – segmentasi bertepi tajam | 84–104 |
| 6 | Qwen-Image-Layered (arXiv:2512.15603) – dekomposisi citra menjadi layer RGBA | 105–116 |
| 7 | LayerDiffuse (arXiv:2402.17113) – latent transparency | 117–154 |
| 8 | Aturan layering AniLayer2D dan catatan SYNESIS (disusun sendiri) | 155–157 |

Dokumen 1–7 adalah paper publik. Dokumen 8 saya susun dari audit 256 model Live2D pada dataset `PicoTrex/AniLayer2D` dan dari eksperimen saat membuat plugin, sehingga isinya tidak mungkin diketahui model tanpa RAG.

## Algoritma RAG yang dipakai

RAG di sini adalah hybrid retrieval, yaitu pencarian berbasis makna (dense) dan berbasis kata (sparse) yang hasilnya digabung. Alurnya berjalan seperti berikut:

1. **Indexing.** `1_index_rag.py` membaca PDF per halaman, lalu memotong teksnya menjadi chunk 950 karakter dengan overlap 180 karakter. Potongan diusahakan jatuh di batas paragraf atau kalimat supaya persamaan dan angka tidak terbelah. Setiap chunk diberi metadata nomor halaman dan nama dokumen, lalu diubah menjadi vektor 384 dimensi oleh `paraphrase-multilingual-MiniLM-L12-v2` dan disimpan di LanceDB. Dari teks yang sama juga dibuat indeks TF-IDF unigram dan bigram, sehingga ada dua indeks untuk satu PDF.
2. **Ekspansi kueri.** Pertanyaan saya tulis dalam bahasa Indonesia, sedangkan paper berbahasa Inggris. Karena itu, istilah tertentu seperti "rambut", "mata", atau "bagian tubuh" ditambah padanan Inggrisnya sebelum dicari. Ekspansi ini hanya aktif jika kata kuncinya muncul.
3. **Pencarian dense dan sparse.** Kueri dicari di LanceDB dengan kemiripan kosinus, juga di indeks TF-IDF. Hasilnya berupa dua daftar peringkat chunk.
4. **Penggabungan dengan Weighted RRF.** Kedua daftar digabung dengan Reciprocal Rank Fusion, `skor = 1,15/(40 + r_dense) + 1,00/(40 + r_sparse)`. Chunk yang muncul di kedua daftar mendapat bonus kecil. Chunk yang memuat entitas teknis yang sama dengan pertanyaan (misalnya `sam-hq` atau `porter-duff`) juga mendapat bonus.
5. **Routing per paper.** Jika pertanyaan menyebut nama atau ID arXiv sebuah paper, pencarian diulang khusus di rentang halaman paper itu, lalu chunk terbaiknya dijamin masuk konteks.
6. **Seleksi konteks.** Diambil 6 chunk teratas, dengan batas maksimal 3 chunk dari halaman yang sama.
7. **Guardrail.** Jika kemiripan kosinus pertanyaan asli di bawah 0,45 (atau di bawah 0,38 tanpa dukungan TF-IDF minimal 0,12), sistem langsung menolak tanpa memanggil LLM, karena pertanyaannya di luar isi PDF.
8. **Generasi.** Chunk terpilih disusun sebagai konteks berlabel halaman, lalu agent Agno menjawab dengan instruksi hanya memakai konteks tersebut dan menyebutkan halamannya.

Ada dua mode tambahan di `3_llm_dengan_rag.py`. `--advisor` meminta model menyusun rencana layering dalam bentuk JSON, yang nanti dibaca plugin. `--agentic` memberi agent tiga tool: pencarian kompendium, statistik z-order AniLayer2D, dan audit kualitas komposit (PSNR, SSIM).

## Tuning yang dilakukan

### 1. Tuning retrieval

Pada versi awal, saya cek apakah halaman yang memuat fakta jawaban ikut terambil. Ternyata untuk Q3, Q4, dan Q8, faktanya ada di PDF tetapi halamannya tidak masuk konteks:

- **Q3**: angka "19 bagian tubuh" ada di halaman 2, tetapi top-4 terisi dua chunk dari halaman 1.
- **Q4**: "ART+" ada di halaman 25, yang hanya berada di peringkat 5.
- **Q8**: pertanyaan menyebut tiga paper, tetapi LayerDiffuse baru muncul di peringkat 16.

Dari temuan itu saya menambahkan routing per paper, batas chunk per halaman, padanan "bagian tubuh", dan menaikkan top-k menjadi 6. Saya juga memperbaiki bug pencocokan entitas: kata "selama" sebelumnya dianggap menyebut paper LaMa karena memuat "lama". Kolom ekspektasi Q3 juga saya koreksi, karena klaim "23 layer" tidak ada di paper See-through.

| Konfigurasi | Cakupan halaman sumber (Q1–Q8) |
| :--- | :---: |
| Awal: tanpa routing, top-4 | 0,667 |
| Sesudah tuning: routing per paper, maks 3 chunk/halaman, padanan istilah, top-6 | 1,000 |

### 2. Tuning separasi layer (plugin)

Sebelum tuning, setiap layer diberi feather (tepi yang di-blur) di semua sisinya. Isi underlap, yaitu bagian layer bawah yang diperluas di bawah layer atas, juga berasal dari hasil inpainting LaMa. Akibatnya, di tepi layer atas yang semi-transparan, warna hasil inpaint ikut tembus, sehingga muncul garis di tepi rambut, mata, dan telinga. Selain itu, ada 3.072 piksel yang tidak dimiliki layer mana pun.

Perbaikannya saya sebut penguncian piksel terlihat (`lock_visible_pixels`):

1. Setiap piksel foreground ditentukan pemiliknya, yaitu layer teratas yang menutupinya. Untuk iris, perhitungannya memakai alfa setelah di-clip ke sclera.
2. Piksel tanpa pemilik diberikan ke layer terdekat, sehingga tidak ada lubang.
3. Layer pemilik memegang warna dan alfa asli. Layer di atasnya dibuat transparan di piksel itu.
4. Isi layer di bawah pemilik (hasil inpaint dan underlap) tetap disimpan, karena dibutuhkan saat karakter digerakkan. Bagian iris full circle yang tersembunyi di balik kelopak mata juga tidak ikut terpotong.

Dengan begitu, tumpukan layer kembali sama dengan gambar asli. Fungsi ini juga sudah dipasang di pipeline plugin (`assembler.py`).

| Kondisi | PSNR (dB) | SSIM | Piksel error > 25 |
| :--- | :---: | :---: | :---: |
| Sebelum tuning | 35,96 | 0,9962 | 8.622 |
| Sesudah tuning | 58,96 | 0,9989 | 0 |

![Sebelum dan sesudah tuning separasi](hasil/tuning_separasi.png)

## Hasil perbandingan tanpa RAG dan dengan RAG

Model utama adalah `qwen/qwen3.8-27b` melalui Groq, sesuai instruksi tugas. Sebagai pembanding, saya juga menjalankan `qwen3.5:9b-iq3` secara lokal lewat Ollama di GTX 1650 Ti 4 GB. Skor fakta dihitung dari persentase fakta kunci di kolom ekspektasi yang muncul di jawaban.

| Pertanyaan | 27B tanpa RAG | 27B + RAG | 9B lokal tanpa RAG | 9B lokal + RAG |
| :--- | :---: | :---: | :---: | :---: |
| Q1 Audit AniLayer2D (dokumen 8) | 0,00 | 1,00 | 0,17 | 1,00 |
| Q2 Z-order dan clipping mata (dokumen 8) | 0,00 | 0,71 | 0,00 | 0,71 |
| Q3 See-through | 0,60 | 1,00 | 0,60 | 0,80 |
| Q4 PrismLayers | 0,00 | 1,00 | 0,00 | 0,80 |
| Q5 LaMa | 0,80 | 0,80 | 0,20 | 1,00 |
| Q6 Eksperimen FP16 vs BF16 (dokumen 8) | 0,33 | 1,00 | 0,17 | 1,00 |
| Q7 Porter-Duff dan validasi mata (dokumen 8) | 0,20 | 1,00 | 0,20 | 0,80 |
| Q8 SAM-HQ, LayerDiffuse, Qwen-Image-Layered | 0,40 | 0,80 | 0,00 | 0,60 |
| **Rata-rata Q1–Q8** | **0,292** | **0,914** | **0,167** | **0,839** |
| Q9 Di luar domain (museum) | menolak | ditolak guardrail | menolak | ditolak guardrail |
| Latensi rata-rata (detik) | 5,4 | 4,6 | 38,8 | 72,8 |

Pada model lokal 9B, efek RAG terlihat lebih besar di paper publik. Contohnya Q5 (LaMa): tanpa RAG skornya hanya 0,20, sedangkan dengan RAG naik ke 1,00, karena model kecil lebih sedikit mengingat isi paper. Harganya, waktu jawab dengan RAG hampir dua kali lipat, karena konteks 6 chunk harus diproses di GPU 4 GB.

Kenaikan terbesar ada di pertanyaan dokumen 8, dan itu wajar karena isinya memang tidak ada di data latih model. Untuk paper publik, perbedaannya terlihat dari jenis kesalahan. Tanpa RAG, model mengarang isi PrismLayers (Q4) tanpa menyebut 200K/20K, LayerFLUX, atau ART+. Dengan RAG, angka dan nama model itu muncul beserta halaman sumbernya. Pada Q5 (LaMa), skornya sama, sepertinya karena paper ini sudah cukup dikenal model.

Skor fakta dihitung otomatis dengan pencocokan pola, jadi bisa meleset kalau jawaban memakai format angka yang lain. Jawaban yang penting sudah saya periksa manual.

## Uji visual pada plugin After Effects

Satu ilustrasi dipisah menjadi layer dengan masker SAM-HQ yang sama. LLM hanya menentukan kebijakan layering, misalnya seberapa halus layer dipecah, apakah iris di-clip, dan berapa helai rambut. Kedua kondisi memakai observasi gambar dan prompt yang sama, dan pembedanya hanya konteks RAG.

| Metrik | Tanpa RAG | Dengan RAG |
| :--- | :---: | :---: |
| Mode | balanced | conservative |
| Jumlah layer | 35 | 31 |
| Layer badan/pakaian | 4 fragmen | 2 utuh |
| Helai rambut terkecil (px) | 10.205 | 16.703 |
| PSNR komposit (dB) | 59,03 | 58,96 |
| Piksel error > 25 | 0 | 0 |

Hasilnya, model 27B tanpa RAG ternyata juga menyalakan validasi mata, clipping iris, dan underlap. Efek RAG terlihat pada struktur layer: model memilih mode conservative sesuai aturan di halaman 157, sehingga badan dan pakaian tidak pecah dan helai rambut kecil berkurang. Kualitas komposit kedua kondisi hampir sama, karena perbaikannya ada di pipeline (tuning separasi), bukan di keputusan LLM. Uji ini baru memakai satu gambar, jadi belum bisa disimpulkan untuk semua gaya ilustrasi. Hasilnya sama ketika diulang dengan `qwen3.5:9b-iq3` lokal (`hasil/uji_visual_ollama.json`).

![Komposit ulang dan peta error](hasil/komposit_groq.png)

![Isi layer tanpa RAG dan dengan RAG](hasil/layer_groq.png)

## Teknologi dan keahlian yang dipakai

| Bidang | Yang dipakai |
| :--- | :--- |
| Agent dan LLM | Agno 3, Groq API (`qwen/qwen3.8-27b`), Ollama lokal (`qwen3.5:9b-iq3`) |
| Retrieval | LanceDB, SentenceTransformer multibahasa, TF-IDF scikit-learn, Reciprocal Rank Fusion |
| Pengolahan dokumen | pypdf untuk ekstraksi teks dan chunking per halaman |
| Pengolahan citra | IS-Net (pemisahan latar), SAM-HQ (segmentasi bagian tubuh), LaMa (inpainting), OpenCV, komposit Porter-Duff |
| Evaluasi | Skor fakta berbasis pola, cakupan halaman sumber, PSNR, SSIM, peta error |
| Plugin | Backend Python untuk SYNESIS Parts Studio dan panel CEP/ExtendScript After Effects |

## Cara menjalankan

Saya memakai Python 3.12 di Windows. Langkahnya sama dengan modul:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env      # lalu isi GROQ_API_KEY
```

Setelah itu, jalankan berurutan:

```powershell
python 1_index_rag.py
python 2_llm_tanpa_rag.py "Mengapa dua layer yang sama-sama di-feather menimbulkan garis sambungan?"
python 3_llm_dengan_rag.py "Mengapa dua layer yang sama-sama di-feather menimbulkan garis sambungan?"
python 4_evaluasi_perbandingan.py --cek-retrieval
python 4_evaluasi_perbandingan.py --provider groq
```

`1_index_rag.py` membuat folder `token/lancedb` beserta `token/sparse_tfidf.pkl`, dan keduanya tidak ikut Git. Model embedding akan diunduh otomatis saat pertama kali dijalankan. Untuk menjalankan tanpa API key, tambahkan `--provider ollama` dengan Ollama yang sudah menjalankan model `qwen3.5:9b-iq3`.
