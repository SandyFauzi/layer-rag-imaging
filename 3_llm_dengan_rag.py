import argparse

from rag_engine import HybridLayerRAG, ask_with_rag

DEFAULT_PROMPT = (
    "Mengapa dua layer RGBA bersebelahan yang sama-sama di-feather menimbulkan garis sambungan "
    "(seam), dan bagaimana cara menghilangkannya?"
)


def main():
    parser = argparse.ArgumentParser(description="Agno + LLM dengan Hybrid RAG")
    parser.add_argument("prompt", nargs="*", help="Pertanyaan")
    parser.add_argument("--provider", choices=["groq", "ollama"], default=None)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--advisor", action="store_true", help="Keluarkan rencana layering JSON")
    parser.add_argument("--agentic", action="store_true", help="Beri agent 3 tool tambahan")
    parser.add_argument("--dasar", action="store_true", help="Matikan tuning retrieval (pembanding)")
    args = parser.parse_args()

    prompt = " ".join(args.prompt).strip() or DEFAULT_PROMPT
    retriever = HybridLayerRAG(tuned=not args.dasar)
    res = ask_with_rag(
        prompt,
        retriever=retriever,
        top_k=args.top_k,
        advisor_mode=args.advisor,
        agentic_tools=args.agentic,
        provider=args.provider,
    )

    domain = "dalam domain" if res["in_domain"] else "DI LUAR DOMAIN (guardrail)"
    print(f"=== DENGAN RAG | {res['provider']} / {res['model']} | {res['elapsed_sec']} d | {domain} ===")
    print(f"Pertanyaan: {prompt}")
    print(f"Skor kemiripan: dense={res['max_dense_sim']} | sparse={res['max_sparse_sim']}")
    for cit in res["citations"]:
        print(f"  sumber: {cit}")
    print()
    print(res["answer"])


if __name__ == "__main__":
    main()
