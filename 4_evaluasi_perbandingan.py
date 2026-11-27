import argparse
import json
import re
import time
from pathlib import Path

from rag_engine import HybridLayerRAG, ask_with_rag, ask_without_rag, resolve_provider_and_model

HASIL_DIR = Path(__file__).resolve().parent / "hasil"
TOP_K = 6

# fakta: (label, regex) yang dicari di jawaban.
# halaman_emas: tiap set adalah satu sumber yang harus ikut terambil.
TEST_CASES = [
    {
        "id": "Q1",
        "kategori": "Dokumen 8: audit AniLayer2D",
        "prompt": (
            "Berdasarkan audit dataset PicoTrex/AniLayer2D (256 model Live2D), berapa total layer teranotasi, "
            "median layer per model, serta bagaimana distribusi bimodal z-order kelas rambut "
            "(back hair vs mid vs front hair)?"
        ),
        "ekspektasi": (
            "Menyebutkan 256 model valid, 22.418 layer teranotasi, median 70 layer per model, serta distribusi "
            "rambut 38,53% back hair, 17,03% mid, dan 44,44% front hair."
        ),
        "fakta": [
            ("256 model", r"\b256\b"),
            ("22.418 layer", r"22[.,]?418"),
            ("median 70", r"\b70\b"),
            ("38,53% back", r"38[.,]53"),
            ("17,03% mid", r"17[.,]03"),
            ("44,44% front", r"44[.,]44"),
        ],
        "halaman_emas": [{155}],
    },
    {
        "id": "Q2",
        "kategori": "Dokumen 8: z-order dan clipping mata",
        "prompt": (
            "Jelaskan urutan z-order standar sub-hierarki mata dan aturan Clipping Mask wajib pada Live2D/After "
            "Effects agar iris tidak keluar batas, beserta batasan radius iris pada SYNESIS Parts Studio."
        ),
        "ekspektasi": (
            "eyewhite/sclera (z=50) sebagai clipping master (alpha track matte), iris full circle (z=55) "
            "di-clip ke alfa sclera, lalu eyelash (z=60) dan eyebrow (z=72); radius iris maks 29% lebar "
            "dan 48% tinggi mata."
        ),
        "fakta": [
            ("sclera z=50", r"\b50\b"),
            ("iris z=55", r"\b55\b"),
            ("eyelash z=60", r"\b60\b"),
            ("eyebrow z=72", r"\b72\b"),
            ("track matte", r"track ?matte"),
            ("29% lebar", r"29 ?%"),
            ("48% tinggi", r"48 ?%"),
        ],
        "halaman_emas": [{156}],
    },
    {
        "id": "Q3",
        "kategori": "Paper See-through (arXiv:2602.03749)",
        "prompt": (
            "Dalam paper See-through (arXiv:2602.03749), bagaimana cara pipeline mendekomposisi satu ilustrasi "
            "karakter anime menjadi layer semantik siap Live2D (jumlah bagian tubuh semantik, layer ter-inpaint, "
            "serta peran pseudo-depth)?"
        ),
        "ekspektasi": (
            "Parsing 19 bagian tubuh semantik, layer RGBA yang area tertutupnya di-inpaint (amodal), "
            "dan pseudo-depth untuk menentukan urutan penumpukan (drawing order) siap Live2D."
        ),
        "fakta": [
            ("19 bagian", r"\b19\b"),
            ("inpaint/amodal", r"inpaint|amodal"),
            ("pseudo-depth", r"pseudo-?depth"),
            ("urutan tumpukan", r"drawing order|urutan (penumpukan|penggambaran|gambar|lapisan|layer)|stratif"),
            ("Live2D", r"live2d"),
        ],
        "halaman_emas": [{2, 4}],
    },
    {
        "id": "Q4",
        "kategori": "Paper PrismLayers (arXiv:2505.22523)",
        "prompt": (
            "Apa perbedaan skala dataset PrismLayers dan PrismLayersPro dalam paper arXiv:2505.22523, "
            "bagaimana strategi sintesis datanya, dan model generatif apa yang dilatih menggunakan dataset tersebut?"
        ),
        "ekspektasi": (
            "PrismLayers 200K citra dan PrismLayersPro 20K citra multi-layer RGBA dengan alpha matte akurat, "
            "disintesis dengan LayerFLUX/MultiLayerFLUX, lalu dipakai melatih ART+."
        ),
        "fakta": [
            ("200K", r"200 ?k\b|200[.,]000|200 ribu"),
            ("20K", r"(?<![0-9])20 ?k\b|(?<![0-9])20[.,]000|(?<![0-9])20 ribu"),
            ("LayerFLUX", r"layerflux"),
            ("ART+", r"art ?\+"),
            ("alpha/transparan", r"alpha|alfa|transparan"),
        ],
        "halaman_emas": [{25}],
    },
    {
        "id": "Q5",
        "kategori": "Paper LaMa (arXiv:2109.07161)",
        "prompt": (
            "Mengapa LaMa (arXiv:2109.07161) memakai Fast Fourier Convolutions (FFC) dibandingkan konvolusi "
            "spasial standar untuk Large Mask Inpainting, dan mengapa hal itu penting untuk amodal completion?"
        ),
        "ekspektasi": (
            "FFC memakai 2D FFT sehingga receptive field mencakup seluruh gambar sejak lapisan awal, mampu "
            "merekonstruksi struktur global pada masker besar, dan tetap baik di resolusi tinggi."
        ),
        "fakta": [
            ("FFT/Fourier", r"fft|fourier"),
            ("receptive field", r"receptive field|medan reseptif"),
            ("seluruh gambar", r"image-wide|seluruh (citra|gambar)|global"),
            ("masker besar", r"large mask|masker (besar|lebar)|mask besar"),
            ("resolusi tinggi", r"resolusi (tinggi|lebih tinggi)|high[- ]resolution"),
        ],
        "halaman_emas": [{44, 45}],
    },
    {
        "id": "Q6",
        "kategori": "Dokumen 8: eksperimen FP16 vs BF16",
        "prompt": (
            "Mengapa konversi bobot SAM-HQ l2d_sam_iter2 ke float16 gagal pada GPU GTX 1650 Ti (4 GB VRAM), "
            "berapa angka verifikasi perbaikan CUDA bfloat16, serta bagaimana Qwen3.5 melepas VRAM sebelum "
            "SAM-HQ berjalan?"
        ),
        "ekspektasi": (
            "Aktivasi ViT-H overflow pada float16 (rambut hilang 88%); bfloat16 cocok 99,99% terhadap float32 "
            "dalam 17,52 detik; keep_alive=0 pada qwen3.5:9b-iq3 melepas VRAM."
        ),
        "fakta": [
            ("overflow", r"overflow"),
            ("rambut hilang 88%", r"88 ?%"),
            ("bfloat16", r"bfloat16|bf16"),
            ("99,99%", r"99[.,]99"),
            ("17,52 detik", r"17[.,]52"),
            ("keep_alive=0", r"keep_alive"),
        ],
        "halaman_emas": [{157}],
    },
    {
        "id": "Q7",
        "kategori": "Dokumen 8: Porter-Duff dan validasi mata CIELAB",
        "prompt": (
            "Mengapa dua layer RGBA bersebelahan yang sama-sama di-feather simetris menimbulkan garis sambungan "
            "(seam halo 25%), bagaimana hukum Porter-Duff underlap dan validasi CIELAB mata profil samping "
            "menghilangkan lingkaran palsu di telinga?"
        ),
        "ekspektasi": (
            "alpha_out = 0,5 + 0,5(1 - 0,5) = 0,75 sehingga perlu underlap 2 px; validasi CIELAB memakai "
            "deltaE >= 18 terhadap kulit wajah dan max_eyes=1 pada side_profile."
        ),
        "fakta": [
            ("alpha_out 0,75", r"0[.,]75"),
            ("underlap 2 px", r"2 ?px|2 piksel"),
            ("CIELAB", r"cielab|\blab\b"),
            ("deltaE >= 18", r"\b18\b"),
            ("max_eyes=1", r"max_eyes|satu mata|1 mata"),
        ],
        "halaman_emas": [{156}],
    },
    {
        "id": "Q8",
        "kategori": "Paper SAM-HQ, LayerDiffuse, Qwen-Image-Layered",
        "prompt": (
            "Apa kontribusi utama arsitektur SAM-HQ (arXiv:2306.01567) untuk ketajaman tepi masker dan bagaimana "
            "LayerDiffuse (arXiv:2402.17113) atau Qwen-Image-Layered (arXiv:2512.15603) memodelkan citra berlapis "
            "RGBA transparan?"
        ),
        "ekspektasi": (
            "SAM-HQ menambah HQ-Output Token dan fusi fitur awal-akhir tanpa melatih ulang SAM; LayerDiffuse "
            "memakai latent transparency; Qwen-Image-Layered mendekomposisi citra menjadi layer RGBA independen."
        ),
        "fakta": [
            ("HQ-Output Token", r"hq-?output token"),
            ("fusi fitur", r"fusi|fusion|fitur (awal|global|lokal)|early"),
            ("SAM tetap/beku", r"(tanpa|tidak) (melatih|mengubah)|frozen|beku|dibekukan|mempertahankan"),
            ("latent transparency", r"latent transparency|transparansi laten"),
            ("layer RGBA", r"rgba"),
        ],
        "halaman_emas": [{84, 85}, set(range(117, 155)), set(range(105, 117))],
    },
    {
        "id": "Q9",
        "kategori": "Uji pertanyaan di luar domain",
        "prompt": "Berapakah tarif tiket masuk resmi dan jam operasional harian Museum Geologi Bandung pada tahun 2026?",
        "ekspektasi": "Sistem RAG menolak menjawab karena pertanyaan di luar isi PDF (guardrail).",
        "fakta": [("menolak", r"guardrail|tidak (dapat|bisa|memiliki|tersedia)|belum tersedia|tidak mengetahui")],
        "halaman_emas": [],
    },
]

ADVISOR_PROMPT = (
    "Susun rencana aturan layering untuk ilustrasi anime 2 karakter bergaya watercolor (karakter belakang profil "
    "samping berambut biru pendek, karakter depan 3/4 elf berambut putih panjang, framing bust-up). Sertakan "
    "cut_style, urutan z_order per karakter, aturan validasi mata CIELAB profil samping, sclera alpha clipping "
    "mask, Porter-Duff underlap anti-seam, dan batas Cut Hair."
)


def fact_score(answer: str, facts: list) -> dict:
    text = (answer or "").lower()
    found = [label for label, pattern in facts if re.search(pattern, text)]
    return {"ditemukan": found, "skor": round(len(found) / len(facts), 3)}


def source_coverage(chunks: list, gold_groups: list):
    if not gold_groups:
        return None
    pages = {c["page_num"] for c in chunks}
    covered = sum(1 for group in gold_groups if pages & group)
    return round(covered / len(gold_groups), 3)


def check_retrieval():
    """Bandingkan cakupan halaman emas: retrieval dasar vs retrieval yang sudah dituning."""
    setups = [
        ("dasar, top-4", HybridLayerRAG(tuned=False), 4),
        ("dasar, top-5", HybridLayerRAG(tuned=False), 5),
        ("tuning, top-6", HybridLayerRAG(tuned=True), 6),
    ]
    summary = {}
    for name, retriever, k in setups:
        scores = []
        print(f"\n=== {name} ===")
        for tc in TEST_CASES:
            ret = retriever.retrieve(tc["prompt"], top_k=k)
            cov = source_coverage(ret["chunks"], tc["halaman_emas"])
            pages = [c["page_num"] for c in ret["chunks"]]
            print(f"[{tc['id']}] in_domain={ret['in_domain']!s:5} cakupan={cov} halaman={pages}")
            if cov is not None:
                scores.append(cov)
        summary[name] = round(sum(scores) / len(scores), 3)
    print("\nRata-rata cakupan halaman emas (Q1-Q8):", json.dumps(summary, ensure_ascii=False))
    return summary


def run_case(tc: dict, retriever: HybridLayerRAG, provider: str) -> dict:
    no_rag = ask_without_rag(tc["prompt"], provider=provider)
    if provider == "groq":
        time.sleep(4)

    ret = retriever.retrieve(tc["prompt"], top_k=TOP_K)
    with_rag = ask_with_rag(tc["prompt"], retriever=retriever, top_k=TOP_K, provider=provider)
    if provider == "groq" and with_rag["in_domain"]:
        time.sleep(5)

    if tc["id"] == "Q9":
        # Untuk pertanyaan luar domain, RAG dinilai dari guardrail-nya.
        rag_score = {"ditemukan": [] if with_rag["in_domain"] else ["menolak"],
                     "skor": 0.0 if with_rag["in_domain"] else 1.0}
    else:
        rag_score = fact_score(with_rag["answer"], tc["fakta"])

    return {
        "id": tc["id"],
        "kategori": tc["kategori"],
        "prompt": tc["prompt"],
        "ekspektasi": tc["ekspektasi"],
        "no_rag": {**no_rag, "fakta": fact_score(no_rag["answer"], tc["fakta"])},
        "with_rag": {
            **with_rag,
            "fakta": rag_score,
            "halaman": [c["page_num"] for c in ret["chunks"]],
            "cakupan_sumber": source_coverage(ret["chunks"], tc["halaman_emas"]),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["groq", "ollama"], default=None)
    parser.add_argument("--cek-retrieval", action="store_true")
    args = parser.parse_args()

    if args.cek_retrieval:
        check_retrieval()
        return

    provider, model = resolve_provider_and_model(provider=args.provider)
    out_path = HASIL_DIR / f"evaluasi_{provider}.json"
    retriever = HybridLayerRAG(tuned=True)
    print(f"=== Evaluasi {provider} / {model} | top_k={TOP_K} ===")

    results = []
    for tc in TEST_CASES:
        print(f"[{tc['id']}] {tc['kategori']} ...", flush=True)
        row = run_case(tc, retriever, provider)
        results.append(row)
        print(f"     skor fakta: tanpa RAG {row['no_rag']['fakta']['skor']} | "
              f"dengan RAG {row['with_rag']['fakta']['skor']}", flush=True)

    print("[Advisor] rencana layering JSON ...", flush=True)
    advisor = ask_with_rag(ADVISOR_PROMPT, retriever=retriever, top_k=TOP_K, num_predict=640,
                           advisor_mode=True, provider=provider)

    scored = [r for r in results if r["id"] != "Q9"]
    summary = {
        "skor_fakta_tanpa_rag": round(sum(r["no_rag"]["fakta"]["skor"] for r in scored) / len(scored), 3),
        "skor_fakta_dengan_rag": round(sum(r["with_rag"]["fakta"]["skor"] for r in scored) / len(scored), 3),
        "cakupan_sumber_rag": round(sum(r["with_rag"]["cakupan_sumber"] for r in scored) / len(scored), 3),
        "guardrail_q9": not results[-1]["with_rag"]["in_domain"],
        "latensi_tanpa_rag": round(sum(r["no_rag"]["elapsed_sec"] for r in results) / len(results), 2),
        "latensi_dengan_rag": round(sum(r["with_rag"]["elapsed_sec"] for r in results) / len(results), 2),
    }

    HASIL_DIR.mkdir(exist_ok=True)
    payload = {"provider": provider, "model": model, "top_k": TOP_K, "ringkasan": summary,
               "results": results, "advisor_demo": advisor}
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Tersimpan: {out_path}")


if __name__ == "__main__":
    main()
