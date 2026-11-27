# Tugas 6 – LLM dengan RAG

Sandy Fauzi Amrulloh – 140310240054
S1 Fisika FMIPA Universitas Padjadjaran, mata kuliah Machine Learning

Tugas ini saya kerjakan sekalian sebagai bagian dari plugin After Effects yang sedang saya buat, yaitu SYNESIS Parts Studio, yang memisahkan ilustrasi anime menjadi layer (rambut, wajah, mata, badan) supaya bisa dianimasikan seperti Live2D. LLM diberi pengetahuan dari paper dan aturan layering lewat RAG, lalu jawabannya dibandingkan dengan LLM yang sama tanpa RAG.

## Instruksi tugas

1. 8 dokumen tentang pemisahan layer citra anime digabung menjadi satu PDF, yaitu `data/Kompendium_Pengolahan_Citra_Layering_Anime.pdf` (157 halaman).
2. Struktur skrip mengikuti repo `Modul-6-LLM+Agno`.
3. API key Groq disimpan di `.env` (tidak ikut repo), contoh isinya ada di `.env.example`.
4. Perbandingan tanpa dan dengan RAG dijalankan pada model yang sama, yaitu `qwen/qwen3.8-27b` (Groq), juga `qwen3.5:9b-iq3` (lokal) sebagai pembanding.
5. Hasilnya dicatat dengan format tabel template di `Laporan_Tugas_6_RAG_Sandy_Fauzi_Amrulloh_140310240054.pdf`.
6. Repo ini dikumpulkan juga dalam bentuk ZIP.

## Isi folder

| File | Fungsi |
| :--- | :--- |
| `1_index_rag.py` | Membaca PDF lalu menyimpannya ke LanceDB (padanan `Tutorial RAG.py`) |
| `2_llm_tanpa_rag.py` | Bertanya ke LLM tanpa RAG (padanan `Tutorial Simple LLM w Agno.py`) |
| `3_llm_dengan_rag.py` | Bertanya ke LLM dengan RAG (padanan `Tutorial Panggil Knowledge.py`) |
| `4_evaluasi_perbandingan.py` | Menjalankan 9 pertanyaan uji dan menghitung skornya |
| `rag_engine.py` | Mesin RAG yang dipakai keempat skrip di atas |
| `data/` | PDF kompendium dan catatan teknis tambahan |
| `hasil/` | Hasil evaluasi (JSON) dan gambar |

Folder `_artefak/` berisi skrip pendukung (penggabung PDF, uji masking, pembuat laporan) dan tidak ikut repo.

## Cara menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env        # lalu isi GROQ_API_KEY

python 1_index_rag.py
python 2_llm_tanpa_rag.py "Mengapa dua layer yang di-feather menimbulkan garis sambungan?"
python 3_llm_dengan_rag.py "Mengapa dua layer yang di-feather menimbulkan garis sambungan?"
python 4_evaluasi_perbandingan.py --provider groq
```

Tambahkan `--provider ollama` jika ingin memakai model lokal tanpa API key.

## Cara kerja RAG

1. PDF dibaca per halaman, lalu dipotong menjadi chunk 950 karakter dengan overlap 180 karakter.
2. Setiap chunk diubah menjadi vektor oleh `paraphrase-multilingual-MiniLM-L12-v2` dan disimpan di LanceDB, juga dibuatkan indeks kata (TF-IDF).
3. Saat ada pertanyaan, istilah Indonesia seperti "rambut" atau "bagian tubuh" ditambah padanan Inggrisnya karena paper berbahasa Inggris.
4. Pertanyaan dicari di kedua indeks, lalu hasilnya digabung dengan Reciprocal Rank Fusion sehingga chunk yang cocok secara makna dan kata naik ke atas.
5. Jika pertanyaan menyebut nama paper, pencarian diulang khusus di halaman paper itu, lalu diambil 6 chunk teratas (maksimal 3 dari halaman yang sama).
6. Jika pertanyaan tidak mirip dengan isi PDF, sistem langsung menolak tanpa memanggil LLM (guardrail).
7. Chunk terpilih dikirim ke LLM sebagai konteks, dan LLM menjawab sambil menyebut halaman sumbernya.

## Tuning yang dilakukan

Pertama retrieval. Awalnya halaman yang berisi jawaban untuk 3 dari 8 pertanyaan tidak ikut terambil, padahal faktanya ada di PDF. Setelah ditambah routing per paper, batas chunk per halaman, dan top-6, semua halaman sumber terambil.

Kedua pemisahan layer di plugin. Sebelumnya tepi setiap layer di-blur, sehingga warna dari layer di bawahnya ikut tembus dan muncul garis di tepi rambut, mata, dan telinga. Sekarang setiap piksel dimiliki satu layer teratas yang memegang warna aslinya, sedangkan isi layer di bawahnya tetap disimpan untuk animasi.

| Tuning | Sebelum | Sesudah |
| :--- | :---: | :---: |
| Halaman sumber yang terambil (Q1–Q8) | 0,667 | 1,000 |
| PSNR tumpukan layer vs gambar asli | 35,96 dB | 58,96 dB |
| Piksel error parah (> 25) | 8.622 | 0 |

![Sebelum dan sesudah tuning](hasil/tuning_separasi.png)

## Hasil

Skor fakta adalah persentase fakta kunci dari kolom ekspektasi yang muncul di jawaban, rata-rata dari Q1–Q8.

| Model | Tanpa RAG | Dengan RAG |
| :--- | :---: | :---: |
| Qwen3.8:27B (Groq) | 0,292 | 0,914 |
| Qwen3.5:9B (lokal) | 0,167 | 0,839 |

Kenaikan paling besar ada di pertanyaan tentang dokumen 8, karena isinya hasil audit dan eksperimen saya sendiri sehingga model memang tidak mungkin tahu tanpa RAG. Pada paper publik, model tanpa RAG cenderung mengarang. Contohnya PrismLayers dijelaskan tanpa menyebut 200K/20K data dan model ART+, sedangkan dengan RAG angka dan nama itu muncul beserta halamannya. Pertanyaan di luar topik (Q9) ditolak oleh guardrail. Skor ini dihitung otomatis dengan pencocokan pola, jadi jawaban yang penting juga saya cek manual.

Untuk uji masking, kedua kondisi memakai gambar dan prompt yang sama, bedanya hanya ada atau tidaknya konteks RAG. Tanpa RAG, model memilih mode balanced dan badan/pakaian terpecah menjadi 4 layer. Dengan RAG, model memilih mode conservative sesuai aturan di halaman 157, sehingga badan/pakaian tetap 2 layer utuh dan helai rambut kecil berkurang. Uji ini baru memakai satu gambar.

![Hasil masking](hasil/layer_groq.png)

## Yang dipakai

Agno, Groq API, Ollama, LanceDB, SentenceTransformer, scikit-learn (TF-IDF), pypdf, serta IS-Net, SAM-HQ, LaMa, dan OpenCV untuk pemisahan layer.
