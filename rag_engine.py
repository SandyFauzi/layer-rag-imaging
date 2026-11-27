import json
import os
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent

# HF_HOME / HF_HUB_OFFLINE dibaca saat import huggingface, jadi .env dimuat lebih dulu.
load_dotenv(PROJECT_ROOT / ".env")

import lancedb
import numpy as np
from agno.agent import Agent
from agno.models.ollama import Ollama
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_DIR = PROJECT_ROOT / "data"
TOKEN_DIR = PROJECT_ROOT / "token"
LANCEDB_URI = TOKEN_DIR / "lancedb"
TABLE_NAME = "layering_imaging_rag"
SPARSE_INDEX_PATH = TOKEN_DIR / "sparse_tfidf.pkl"

DEFAULT_PDF = DATA_DIR / "Kompendium_Pengolahan_Citra_Layering_Anime.pdf"
META_JSON = DATA_DIR / "kompendium_metadata.json"
CURATED_KB_JSON = DATA_DIR / "synesis_knowledge_curated.json"

# Sumber opsional milik proyek SYNESIS; jika kosong, fitur terkait dilewati.
SYNESIS_KB_DIR = Path(os.getenv("SYNESIS_KB_DIR", "")) if os.getenv("SYNESIS_KB_DIR") else None
ANILAYER_STATS_JSON = (
    Path(os.getenv("ANILAYER_STATS_JSON", "")) if os.getenv("ANILAYER_STATS_JSON") else None
)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:9b-iq3").strip()
EMBEDDER_MODEL = os.getenv(
    "EMBEDDER_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
).strip()

SOURCE_TYPES = ("paper", "layer_rules", "synesis_knowledge")

# Padanan istilah ID -> EN, hanya ditambahkan jika kata kuncinya muncul di pertanyaan.
BILINGUAL_DOMAIN_SYNONYMS: Dict[str, str] = {
    "rambut": "hair front_hair back_hair strands bimodal",
    "mata": "eyes sclera eyewhite iris eyelash eyebrow clipping track matte",
    "sklera": "sclera eyewhite clipping master track matte",
    "telinga": "ears side_profile ear false-positive warmth chromaticity",
    "profil samping": "side_profile visible_eye_count single eye ear rejection",
    "wajah": "face amodal completion inpainting",
    "pakaian": "clothes topwear outfit body conservative",
    "jubah": "cloak topwear outfit body conservative",
    "lubang": "amodal inpainting completion occlusion hole",
    "garis sambungan": "seam halo underlap under-bleed Porter-Duff alpha",
    "artefak": "artifact seam halo circle overflow clipping PSNR SSIM",
    "kliping": "clipping mask track matte sclera alpha",
    "kedalaman": "z-order drawing_order depth stratification AniLayer2D",
    "transparan": "alpha matte RGBA transparent layer LayerDiffuse latent transparency",
    "konvolusi fourier": "Fast Fourier Convolutions FFC 2D FFT LaMa receptive field",
    "pemisahan latar": "dichotomous image segmentation DIS IS-Net DIS5K cutout",
    "segmentasi": "segmentation SAM-HQ HQ-Output Token HQSeg-44K IS-Net",
    "dekomposisi": "layer decomposition Qwen-Image-Layered VLD-MMDiT RGBA-VAE",
    "komposit": "composite PSNR SSIM MAE Porter-Duff under-bleed alpha track matte",
    "dataset": "AniLayer2D PrismLayersPro MuLAn anime-segmentation DIS5K HQSeg-44K",
    "bagian tubuh": "body parts semantic classes",
}

# Halaman padat (dokumen 8) butuh lebih dari satu chunk, tapi tidak boleh memenuhi semua slot.
MAX_CHUNKS_PER_PAGE = 3

# Entitas teknis yang memberi bonus kecil saat muncul di pertanyaan dan di chunk.
TECH_ENTITIES = [
    "see-through", "2602.03749", "prismlayers", "prismlayerspro", "2505.22523",
    "lama", "2109.07161", "ffc", "2d fft", "is-net", "dis5k", "2203.03041",
    "sam-hq", "hq-output", "hqseg-44k", "2306.01567",
    "qwen-image-layered", "vld-mmdit", "2512.15603",
    "layerdiffuse", "latent transparency", "2402.17113",
    "anilayer2d", "bfloat16", "float16", "porter-duff", "under-bleed", "underlap",
    "sclera", "eyewhite", "clipping", "track matte", "warmth", "side_profile",
    "psnr", "ssim", "synesis", "conservative", "cut hair", "min_area_ratio",
    "keep_alive", "watershed", "2-stage",
]

_EMBEDDER_CACHE: Optional[SentenceTransformer] = None


# Nama/ID paper yang, jika disebut di pertanyaan, dijamin mendapat slot konteks sendiri.
PAPER_ALIASES: Dict[str, List[str]] = {
    "2602.03749": ["see-through", "2602.03749"],
    "2505.22523": ["prismlayers", "prismlayerspro", "2505.22523"],
    "2109.07161": ["lama", "2109.07161"],
    "2203.03041": ["is-net", "isnet", "2203.03041"],
    "2306.01567": ["sam-hq", "2306.01567"],
    "2512.15603": ["qwen-image-layered", "2512.15603"],
    "2402.17113": ["layerdiffuse", "2402.17113"],
}


def _contains_term(text: str, term: str) -> bool:
    """Cocokkan istilah utuh, supaya "lama" (LaMa) tidak tertangkap di kata "selama"."""
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None


def expand_query_bilingual(query: str) -> str:
    q_low = query.lower()
    # Substring biasa: imbuhan Indonesia ("mendekomposisi", "rambutnya") tetap harus cocok.
    extras = [eng for indo_key, eng in BILINGUAL_DOMAIN_SYNONYMS.items() if indo_key in q_low]
    if not extras:
        return query
    return f"{query} | {' '.join(extras)}"


def query_synesis_kb(query: str, domain: str = "imaging_layering", k: int = 2) -> List[Dict]:
    """Ambil resep kurasi dari /synesis-knowledge (BM25) bila foldernya tersedia."""
    if SYNESIS_KB_DIR is None or not (SYNESIS_KB_DIR / "query.py").exists():
        return []

    if str(SYNESIS_KB_DIR) not in sys.path:
        sys.path.insert(0, str(SYNESIS_KB_DIR))

    try:
        import query as skb_query  # type: ignore

        rows = skb_query.load()
        hits = skb_query.search(rows, query, domain=domain, k=k)
    except Exception:
        return []

    return [
        {
            "id": row["id"],
            "target": row["target"],
            "score": round(float(score), 3),
            "intent": row.get("intent", ""),
            "note": row.get("note", "")[:700],
        }
        for score, row in hits
    ]


def get_embedder() -> SentenceTransformer:
    global _EMBEDDER_CACHE
    if _EMBEDDER_CACHE is None:
        _EMBEDDER_CACHE = SentenceTransformer(EMBEDDER_MODEL)
    return _EMBEDDER_CACHE


def resolve_provider_and_model(
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
) -> Tuple[str, str]:
    """Groq dipakai jika diminta dan GROQ_API_KEY ada; selain itu jatuh ke Ollama lokal."""
    prov = (provider or os.getenv("LLM_PROVIDER", LLM_PROVIDER)).strip().lower()
    if prov == "groq" and os.getenv("GROQ_API_KEY"):
        return "groq", (model_id or os.getenv("GROQ_MODEL", GROQ_MODEL))
    return "ollama", (model_id or OLLAMA_MODEL)


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def build_llm_model(
    model_id: Optional[str] = None,
    temperature: float = 0.1,
    num_predict: int = 520,
    keep_alive: str = "15m",
    provider: Optional[str] = None,
):
    prov, mid = resolve_provider_and_model(provider=provider, model_id=model_id)

    if prov == "groq":
        from agno.models.groq import Groq

        return Groq(
            id=mid,
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=temperature,
            max_tokens=max(256, int(num_predict)),
        )

    return Ollama(
        id=mid,
        host=OLLAMA_HOST,
        keep_alive=keep_alive,
        options={
            "temperature": temperature,
            "num_ctx": 4096,
            "num_predict": num_predict,
        },
        request_params={"think": False},
    )


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _page_to_source(page_num: int, sources: List[Dict]) -> Tuple[str, str]:
    for src in sources:
        if src["start_page"] <= page_num <= src["end_page"]:
            return src["source_label"], src.get("source_type", "paper")
    return "Kompendium Pengolahan Citra", "paper"


def chunk_page_text(text: str, chunk_size: int = 950, overlap: int = 180) -> List[str]:
    """Potong teks per halaman dengan overlap, memotong di batas paragraf/kalimat bila bisa."""
    text = _clean_text(text)
    if len(text) < 40:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(n, start + chunk_size)

        if end < n:
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > int(chunk_size * 0.45):
                end = start + cut + 1

        piece = text[start:end].strip()
        if len(piece) >= 40:
            chunks.append(piece)

        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _pdf_records(pdf_path: Path, chunk_size: int, overlap: int) -> Tuple[List[Dict], int]:
    sources = []
    if META_JSON.exists():
        sources = json.loads(META_JSON.read_text(encoding="utf-8")).get("sources", [])

    reader = PdfReader(pdf_path)
    records: List[Dict] = []

    for page_num, page in enumerate(reader.pages, start=1):
        src_label, src_type = _page_to_source(page_num, sources)
        raw = page.extract_text() or ""

        for piece in chunk_page_text(raw, chunk_size=chunk_size, overlap=overlap):
            records.append({
                "page_num": page_num,
                "source_doc": src_label,
                "source_type": src_type,
                "text": piece,
            })

    return records, len(reader.pages)


def _curated_kb_records() -> List[Dict]:
    if not CURATED_KB_JSON.exists():
        return []

    kb_data = json.loads(CURATED_KB_JSON.read_text(encoding="utf-8"))
    records = []

    for ch in kb_data.get("chunks", []):
        domain = ch.get("domain", "kb")
        title = ch.get("title", "SYNESIS Pattern")
        body = (
            f"[SYNESIS-KB | domain={domain} | id={ch.get('kb_id', '')}] {title}\n"
            f"{ch.get('note', '')}\n\n"
            f"Kode referensi ({ch.get('lang', 'python')}):\n{ch.get('code', '')}"
        ).strip()

        records.append({
            "page_num": 0,
            "source_doc": f"SYNESIS-KB [{domain}] {title[:55]}",
            "source_type": "synesis_knowledge",
            "text": body[:1450],
        })

    return records


def build_rag_index(
    pdf_path: Path = DEFAULT_PDF,
    chunk_size: int = 950,
    overlap: int = 180,
    include_synesis_kb: bool = True,
) -> Dict:
    """Indeks PDF (+ chunk kurasi) ke LanceDB (dense) dan TF-IDF unigram+bigram (sparse)."""
    t0 = time.perf_counter()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF kompendium tidak ditemukan: {pdf_path}")

    records, total_pages = _pdf_records(pdf_path, chunk_size, overlap)
    pdf_chunks = len(records)
    if include_synesis_kb:
        records.extend(_curated_kb_records())
    if not records:
        raise RuntimeError("Tidak ada teks yang berhasil diekstrak.")

    for chunk_id, rec in enumerate(records):
        rec["chunk_id"] = chunk_id

    texts = [r["text"] for r in records]
    vectors = get_embedder().encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
    )
    for rec, vec in zip(records, vectors):
        rec["vector"] = vec.astype(np.float32).tolist()

    TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(LANCEDB_URI))
    db.create_table(TABLE_NAME, data=records, mode="overwrite")

    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=45000, sublinear_tf=True)
    tfidf_matrix = tfidf.fit_transform(texts)
    meta_keys = ("chunk_id", "page_num", "source_doc", "source_type", "text")
    with SPARSE_INDEX_PATH.open("wb") as f:
        pickle.dump({
            "vectorizer": tfidf,
            "matrix": tfidf_matrix,
            "meta": [{k: r[k] for k in meta_keys} for r in records],
        }, f)

    stats = {
        "pdf_path": str(pdf_path),
        "total_pages": total_pages,
        "pdf_chunks": pdf_chunks,
        "synesis_kb_chunks": len(records) - pdf_chunks,
        "total_chunks": len(records),
        "embedding_dim": int(vectors.shape[1]),
        "embedder_model": EMBEDDER_MODEL,
        "lancedb_uri": str(LANCEDB_URI),
        "table_name": TABLE_NAME,
        "tfidf_vocab_size": len(tfidf.vocabulary_),
        "rrf_k": 40,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (TOKEN_DIR / "index_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


class HybridLayerRAG:
    """
    Retrieval dense (LanceDB) + sparse (TF-IDF) yang digabung dengan Weighted RRF.
    tuned=True menambah routing per paper yang disebut dan batas satu chunk per halaman.
    """

    def __init__(
        self,
        rrf_k: int = 40,
        dense_threshold: float = 0.45,
        sparse_threshold: float = 0.12,
        tuned: bool = True,
    ):
        self.rrf_k = rrf_k
        self.dense_threshold = dense_threshold
        self.sparse_threshold = sparse_threshold
        self.tuned = tuned

        self.table = lancedb.connect(str(LANCEDB_URI)).open_table(TABLE_NAME)
        with SPARSE_INDEX_PATH.open("rb") as f:
            sparse = pickle.load(f)
        self.vectorizer: TfidfVectorizer = sparse["vectorizer"]
        self.tfidf_matrix = sparse["matrix"]
        self.meta_by_id: Dict[int, Dict] = {m["chunk_id"]: m for m in sparse["meta"]}
        self.embedder = get_embedder()
        self.paper_ranges = self._load_paper_ranges()

    @staticmethod
    def _load_paper_ranges() -> Dict[str, Tuple[int, int]]:
        if not META_JSON.exists():
            return {}

        sources = json.loads(META_JSON.read_text(encoding="utf-8")).get("sources", [])
        ranges = {}
        for paper_id in PAPER_ALIASES:
            for src in sources:
                if paper_id in src["source_label"]:
                    ranges[paper_id] = (src["start_page"], src["end_page"])
        return ranges

    def _dense_search(
        self, text: str, limit: int, source_type: str, page_range: Optional[Tuple[int, int]] = None
    ) -> List[Tuple[int, float]]:
        vec = self.embedder.encode([text], normalize_embeddings=True)[0].astype(np.float32)
        search = self.table.search(vec.tolist()).metric("cosine")

        filters = []
        if source_type in SOURCE_TYPES:
            filters.append(f"source_type = '{source_type}'")
        if page_range:
            filters.append(f"page_num >= {page_range[0]} AND page_num <= {page_range[1]}")
        if filters:
            search = search.where(" AND ".join(filters), prefilter=True)

        hits = []
        for row in search.limit(limit).to_list():
            sim = max(0.0, 1.0 - float(row.get("_distance", 1.0)))
            hits.append((int(row["chunk_id"]), sim))
        return hits

    def _dense_ranks(self, query: str, expanded_q: str, pool_size: int, source_type: str, page_range=None):
        dense_ranks: Dict[int, Tuple[int, float]] = {}
        raw_hits = self._dense_search(query, pool_size, source_type, page_range)
        for rank, (cid, sim) in enumerate(raw_hits, start=1):
            dense_ranks[cid] = (rank, sim)
        raw_dense_max = max((sim for _, sim in raw_hits), default=0.0)

        if expanded_q == query:
            return dense_ranks, raw_dense_max

        # Pass kedua memakai kueri yang sudah diperluas; peringkatnya sedikit diturunkan.
        expanded_hits = self._dense_search(expanded_q, pool_size // 2, source_type, page_range)
        for rank, (cid, sim) in enumerate(expanded_hits, start=1):
            if cid not in dense_ranks:
                dense_ranks[cid] = (rank + 4, sim)
            else:
                old_rank, old_sim = dense_ranks[cid]
                dense_ranks[cid] = (min(old_rank, rank + 2), max(old_sim, sim))

        return dense_ranks, raw_dense_max

    def _sparse_ranks(self, query: str, expanded_q: str, pool_size: int, source_type: str, page_range=None):
        raw_sparse_max = float(
            cosine_similarity(self.vectorizer.transform([query]), self.tfidf_matrix)[0].max()
        )
        sims = cosine_similarity(self.vectorizer.transform([expanded_q]), self.tfidf_matrix)[0]

        sparse_ranks: Dict[int, Tuple[int, float]] = {}
        rank = 1
        for idx in np.argsort(sims)[::-1]:
            if sims[idx] <= 0.0 or rank > pool_size:
                break

            meta = self.meta_by_id[int(idx)]
            if source_type in SOURCE_TYPES and meta.get("source_type") != source_type:
                continue
            if page_range and not page_range[0] <= meta["page_num"] <= page_range[1]:
                continue

            sparse_ranks[int(idx)] = (rank, float(sims[idx]))
            rank += 1

        return sparse_ranks, raw_sparse_max

    def _mentioned_papers(self, query: str) -> List[str]:
        q_low = query.lower()
        return [
            paper_id
            for paper_id, aliases in PAPER_ALIASES.items()
            if paper_id in self.paper_ranges and any(_contains_term(q_low, a) for a in aliases)
        ]

    def _select_tuned(
        self, query: str, expanded_q: str, fused: List[Dict], top_k: int, pool_size: int, source_type: str
    ) -> List[Dict]:
        selected: List[Dict] = []
        per_page: Dict = {}

        def take(chunk: Dict) -> bool:
            # Chunk SYNESIS-KB tidak punya halaman, jadi dikelompokkan lewat judulnya.
            key = chunk["page_num"] if chunk["page_num"] > 0 else chunk["source_doc"]
            if chunk in selected or per_page.get(key, 0) >= MAX_CHUNKS_PER_PAGE:
                return False
            selected.append(chunk)
            per_page[key] = per_page.get(key, 0) + 1
            return True

        # Setiap paper yang disebut mendapat satu slot dari pencarian di dalam halamannya sendiri.
        if source_type in ("all", "paper"):
            for paper_id in self._mentioned_papers(query):
                page_range = self.paper_ranges[paper_id]
                dense, _ = self._dense_ranks(query, expanded_q, pool_size, source_type, page_range)
                sparse, _ = self._sparse_ranks(query, expanded_q, pool_size, source_type, page_range)
                for chunk in self._fuse(query, dense, sparse):
                    if take(chunk):
                        break

        for chunk in fused:
            if len(selected) >= top_k:
                break
            take(chunk)

        return selected[:top_k]

    def _fuse(self, query: str, dense_ranks: Dict, sparse_ranks: Dict) -> List[Dict]:
        q_low = query.lower()
        active_entities = [ent for ent in TECH_ENTITIES if _contains_term(q_low, ent)]

        fused = []
        for cid in set(dense_ranks) | set(sparse_ranks):
            d_rank, d_sim = dense_ranks.get(cid, (None, 0.0))
            s_rank, s_sim = sparse_ranks.get(cid, (None, 0.0))

            score = 0.0
            if d_rank is not None:
                score += 1.15 / (self.rrf_k + d_rank)
            if s_rank is not None:
                score += 1.00 / (self.rrf_k + s_rank)
            if d_rank is not None and s_rank is not None:
                score += 0.004

            meta = self.meta_by_id[cid]
            if active_entities:
                chunk_low = (meta["source_doc"] + " " + meta["text"]).lower()
                hits = sum(1 for ent in active_entities if _contains_term(chunk_low, ent))
                score += min(0.012, 0.004 * hits)

            fused.append({
                "chunk_id": cid,
                "page_num": meta["page_num"],
                "source_doc": meta["source_doc"],
                "source_type": meta.get("source_type", "paper"),
                "text": meta["text"],
                "dense_sim": round(d_sim, 4),
                "sparse_sim": round(s_sim, 4),
                "rrf_score": round(score, 5),
                "dense_rank": d_rank,
                "sparse_rank": s_rank,
            })

        fused.sort(key=lambda x: (x["rrf_score"], x["dense_sim"]), reverse=True)
        return fused

    def retrieve(self, query: str, top_k: int = 5, pool_size: int = 30, source_type: str = "all") -> Dict:
        expanded_q = expand_query_bilingual(query)
        dense_ranks, raw_dense_max = self._dense_ranks(query, expanded_q, pool_size, source_type)
        sparse_ranks, raw_sparse_max = self._sparse_ranks(query, expanded_q, pool_size, source_type)
        fused = self._fuse(query, dense_ranks, sparse_ranks)

        if self.tuned:
            top_chunks = self._select_tuned(query, expanded_q, fused, top_k, pool_size, source_type)
        else:
            top_chunks = fused[:top_k]

        # Guardrail memakai skor kueri mentah agar sinonim tidak meloloskan pertanyaan luar domain.
        in_domain = raw_dense_max >= self.dense_threshold or (
            raw_dense_max >= self.dense_threshold - 0.07 and raw_sparse_max >= self.sparse_threshold
        )

        max_dense = max((c["dense_sim"] for c in top_chunks), default=raw_dense_max)
        max_sparse = max((c["sparse_sim"] for c in top_chunks), default=0.0)

        return {
            "query": query,
            "expanded_query": expanded_q if expanded_q != query else "",
            "source_type": source_type,
            "in_domain": in_domain,
            "max_dense_sim": round(max(raw_dense_max, max_dense), 4),
            "raw_dense_max": round(raw_dense_max, 4),
            "max_sparse_sim": round(max_sparse, 4),
            "raw_sparse_max": round(raw_sparse_max, 4),
            "chunks": top_chunks,
        }


def compute_composite_metrics(orig_rgba: np.ndarray, comp_rgba: np.ndarray) -> Dict:
    """PSNR, SSIM, MAE, dan jumlah piksel error >25/255 pada area foreground."""
    import cv2

    fg = orig_rgba[:, :, 3] > 30
    if fg.sum() == 0:
        return {
            "psnr_db": 0.0, "ssim": 0.0, "mae_255": 255.0,
            "artifact_px_gt25": 0, "artifact_pct_gt25": 0.0, "fg_pixels": 0,
        }

    def _flatten(rgba: np.ndarray) -> np.ndarray:
        rgb = rgba[:, :, :3].astype(np.float32)
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
        return rgb * alpha + 255.0 * (1.0 - alpha)

    o_flat = _flatten(orig_rgba)
    c_flat = _flatten(comp_rgba)

    diff = np.abs(o_flat - c_flat)
    mae = float(diff[fg].mean())
    mse = float(((o_flat[fg] - c_flat[fg]) ** 2).mean())
    psnr = 99.0 if mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse))

    per_px_err = diff.mean(axis=2)
    art_gt25 = int((per_px_err[fg] > 25.0).sum())

    ys, xs = np.where(fg)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    o_y = cv2.cvtColor(o_flat[y0:y1, x0:x1].astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    c_y = cv2.cvtColor(c_flat[y0:y1, x0:x1].astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

    def _blur(img: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(img, (11, 11), 1.5)

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1, mu2 = _blur(o_y), _blur(c_y)
    s1_sq = _blur(o_y * o_y) - mu1 * mu1
    s2_sq = _blur(c_y * c_y) - mu2 * mu2
    s12 = _blur(o_y * c_y) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / (
        (mu1 ** 2 + mu2 ** 2 + c1) * (s1_sq + s2_sq + c2) + 1e-8
    )

    return {
        "psnr_db": round(psnr, 2),
        "ssim": round(float(ssim_map[fg[y0:y1, x0:x1]].mean()), 4),
        "mae_255": round(mae, 3),
        "artifact_px_gt25": art_gt25,
        "artifact_pct_gt25": round(100.0 * art_gt25 / float(fg.sum()), 3),
        "fg_pixels": int(fg.sum()),
    }


def build_agno_layer_tools(retriever: Optional[HybridLayerRAG] = None) -> List:
    """Tiga tool Agno untuk mode --agentic."""
    ret = retriever or HybridLayerRAG()

    def search_layering_knowledge(query: str, source_type: str = "all", top_k: int = 4) -> str:
        """Cari pengetahuan teknis pengolahan citra berlapis dari kompendium PDF dan /synesis-knowledge."""
        res = ret.retrieve(query, top_k=max(1, min(8, int(top_k))), source_type=source_type)
        if not res["in_domain"]:
            return (
                f"[OUT-OF-DOMAIN] raw_dense={res['raw_dense_max']}, raw_sparse={res['raw_sparse_max']}. "
                "Tidak ada sumber relevan dalam kompendium."
            )

        blocks = []
        for idx, ch in enumerate(res["chunks"], 1):
            loc = f"Hal. {ch['page_num']}" if ch["page_num"] > 0 else "SYNESIS-KB"
            header = f"[{idx}] {ch['source_doc']} ({loc} | cos={ch['dense_sim']:.3f} | rrf={ch['rrf_score']:.4f})"
            blocks.append(f"{header}\n{ch['text'][:550]}")
        return "\n\n---\n\n".join(blocks)

    def lookup_anilayer2d_zorder(part_name: str) -> str:
        """Ambil statistik z-order empiris (mean, median, P25, P75, count) dari 256 model Live2D AniLayer2D."""
        if ANILAYER_STATS_JSON is None or not ANILAYER_STATS_JSON.exists():
            return "File statistik empiris AniLayer2D tidak tersedia (atur ANILAYER_STATS_JSON di .env)."

        stats = json.loads(ANILAYER_STATS_JSON.read_text(encoding="utf-8"))
        rows = stats.get("semantic_z_order_stats", [])
        q = part_name.strip().lower()
        matches = [r for r in rows if q in r["label"].lower()]
        if not matches:
            available = ", ".join(r["label"] for r in rows)
            return f"Kelas '{part_name}' tidak ditemukan. Kelas tersedia: {available}"

        out = {
            "models": stats["valid_models"],
            "total_layers": stats["total_annotated_layers"],
            "matches": matches,
        }
        if "hair" in q:
            out["hair_bimodal_distribution"] = stats["hair_bimodal_distribution"]
        return json.dumps(out, ensure_ascii=False, indent=2)

    def audit_composite_quality(original_png: str, composite_png: str) -> str:
        """Ukur PSNR, SSIM, MAE, dan piksel artefak >25 antara cutout asli dan komposit layer."""
        from PIL import Image

        p1, p2 = Path(original_png), Path(composite_png)
        if not p1.exists() or not p2.exists():
            return f"Berkas tidak ditemukan: {original_png} atau {composite_png}"

        orig = np.array(Image.open(p1).convert("RGBA"))
        comp = Image.open(p2).convert("RGBA")
        if comp.size != (orig.shape[1], orig.shape[0]):
            comp = comp.resize((orig.shape[1], orig.shape[0]), Image.Resampling.LANCZOS)

        metrics = compute_composite_metrics(orig, np.array(comp))
        passed = metrics["psnr_db"] >= 36.0 and metrics["ssim"] >= 0.985
        metrics["verdict"] = "LULUS" if passed else "PERLU PERBAIKAN ARTEFAK"
        return json.dumps(metrics, ensure_ascii=False, indent=2)

    return [search_layering_knowledge, lookup_anilayer2d_zorder, audit_composite_quality]


def _run_agent_with_retry(agent: Agent, prompt: str, provider: str, max_retries: int = 5):
    """Jalankan agent; untuk Groq free tier, tunggu lalu ulangi saat kena 429."""
    for attempt in range(1, max_retries + 1):
        try:
            return agent.run(prompt)
        except Exception as exc:
            msg = str(exc).lower()
            rate_limited = "429" in msg or "rate_limit" in msg or "too many requests" in msg
            if provider != "groq" or not rate_limited or attempt == max_retries:
                raise

            hint = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", msg)
            wait_s = float(hint.group(1)) + 2.5 if hint else 12.0 * attempt
            wait_s = min(65.0, max(6.0, wait_s))
            print(f"     [Groq 429, percobaan {attempt}/{max_retries}] tunggu {wait_s:.1f} d...", flush=True)
            time.sleep(wait_s)


def ask_without_rag(
    query: str,
    model_id: Optional[str] = None,
    num_predict: int = 520,
    provider: Optional[str] = None,
) -> Dict:
    t0 = time.perf_counter()
    prov, mid = resolve_provider_and_model(provider=provider, model_id=model_id)

    agent = Agent(
        model=build_llm_model(model_id=mid, num_predict=num_predict, provider=prov),
        instructions=[
            "Jawab pertanyaan secara teknis, padat (maksimal 150 kata), jelas, dan tuntas "
            "hingga akhir kalimat dalam bahasa Indonesia baku.",
            "Jawab langsung berdasarkan pengetahuan bawaan Anda tanpa mengarang referensi palsu.",
        ],
        markdown=False,
    )
    resp = _run_agent_with_retry(agent, query, provider=prov)

    return {
        "answer": _strip_think_tags(resp.content or ""),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "provider": prov,
        "model": mid,
    }


def _guardrail_response(ret: Dict, threshold: float, prov: str, mid: str, t0: float) -> Dict:
    answer = (
        "[GUARDRAIL OUT-OF-DOMAIN] Pertanyaan tidak tercakup dalam kompendium "
        f"(raw_dense_sim={ret['raw_dense_max']:.3f} < ambang {threshold}, "
        f"raw_sparse_sim={ret['raw_sparse_max']:.3f}). "
        "Sistem menolak mengarang jawaban di luar basis pengetahuan."
    )
    return {
        "answer": answer,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "provider": prov,
        "model": mid,
        "in_domain": False,
        "max_dense_sim": ret["raw_dense_max"],
        "max_sparse_sim": ret["raw_sparse_max"],
        "citations": [],
    }


def _system_instructions(advisor_mode: bool) -> List[str]:
    if advisor_mode:
        return [
            "Anda adalah Layering Rule Advisor untuk Live2D Cubism dan SYNESIS Parts Studio v1.2 (After Effects).",
            "Gunakan HANYA konteks RAG terverifikasi dan /synesis-knowledge di bawah untuk menyusun rencana "
            "aturan layering JSON yang ringkas namun LENGKAP (tutup semua kurung kurawal) mencakup: "
            "cut_style, z_order_stack, eye_validation_rules, clipping_rules, anti_seam_underbleed, "
            "amodal_targets, quality_gate, dan citations.",
        ]
    return [
        "Anda adalah asisten teknis Pengolahan Citra Digital & Layering Anime berbasis Tuned Hybrid RRF RAG.",
        "Jawab dalam bahasa Indonesia baku secara padat (maksimal 160 kata), akurat, tuntas hingga akhir "
        "kalimat, HANYA berdasarkan KONTEKS TERVERIFIKASI berikut.",
        "Pertahankan seluruh angka, persentase, nama model, persamaan, dan parameter persis seperti pada konteks.",
        "Akhiri dengan kalimat lengkap dan sitasi sumber/halaman, misalnya (Sumber: Hal. 155-157, SYNESIS-KB).",
    ]


def ask_with_rag(
    query: str,
    retriever: HybridLayerRAG,
    model_id: Optional[str] = None,
    top_k: int = 5,
    num_predict: int = 520,
    advisor_mode: bool = False,
    source_type: str = "all",
    agentic_tools: bool = False,
    use_synesis_kb: bool = True,
    provider: Optional[str] = None,
) -> Dict:
    t0 = time.perf_counter()
    prov, mid = resolve_provider_and_model(provider=provider, model_id=model_id)
    ret = retriever.retrieve(query, top_k=top_k, source_type=source_type)

    if not ret["in_domain"]:
        return _guardrail_response(ret, retriever.dense_threshold, prov, mid, t0)

    # Chunk PDF maksimal 950 karakter; chunk SYNESIS-KB dipendekkan agar muat di limit token Groq.
    chunk_cap = 1000 if prov == "groq" else 1450
    ctx_blocks, citations = [], []
    for idx, ch in enumerate(ret["chunks"], start=1):
        loc = f"Hal. {ch['page_num']}" if ch["page_num"] > 0 else "SYNESIS-KB"
        tag = f"[{idx}] {ch['source_doc']} ({loc} | cos={ch['dense_sim']:.3f} | rrf={ch['rrf_score']:.4f})"
        ctx_blocks.append(f"{tag}\n{ch['text'][:chunk_cap]}")
        citations.append(f"{loc} ({ch['source_doc']}, cos={ch['dense_sim']:.3f})")

    if use_synesis_kb and advisor_mode:
        for hit in query_synesis_kb(query, domain="imaging_layering", k=2):
            ctx_blocks.append(
                f"[SYNESIS-KB BM25:{hit['id']} | score={hit['score']}] {hit['target']}\n{hit['note'][:500]}"
            )

    augmented_prompt = (
        "KONTEKS TERVERIFIKASI (Hybrid Dense LanceDB + Sparse TF-IDF, RRF k=40):\n"
        + "\n\n---\n\n".join(ctx_blocks)
        + f"\n\nPERTANYAAN PENGGUNA:\n{query}\n\nJAWABAN BERBASIS KONTEKS:"
    )

    agent = Agent(
        model=build_llm_model(model_id=mid, num_predict=num_predict, provider=prov),
        instructions=_system_instructions(advisor_mode),
        tools=build_agno_layer_tools(retriever) if agentic_tools else [],
        markdown=False,
    )
    resp = _run_agent_with_retry(agent, augmented_prompt, provider=prov)

    return {
        "answer": _strip_think_tags(resp.content or ""),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "provider": prov,
        "model": mid,
        "in_domain": True,
        "max_dense_sim": ret["max_dense_sim"],
        "max_sparse_sim": ret["max_sparse_sim"],
        "citations": citations,
    }
