import argparse

from rag_engine import ask_without_rag

DEFAULT_PROMPT = (
    "Mengapa dua layer RGBA bersebelahan yang sama-sama di-feather menimbulkan garis sambungan "
    "(seam), dan bagaimana cara menghilangkannya?"
)


def main():
    parser = argparse.ArgumentParser(description="Agno + LLM tanpa RAG")
    parser.add_argument("prompt", nargs="*", help="Pertanyaan")
    parser.add_argument("--provider", choices=["groq", "ollama"], default=None)
    args = parser.parse_args()

    prompt = " ".join(args.prompt).strip() or DEFAULT_PROMPT
    res = ask_without_rag(prompt, provider=args.provider)

    print(f"=== TANPA RAG | {res['provider']} / {res['model']} | {res['elapsed_sec']} d ===")
    print(f"Pertanyaan: {prompt}\n")
    print(res["answer"])


if __name__ == "__main__":
    main()
