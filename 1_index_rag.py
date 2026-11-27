import json

from rag_engine import DEFAULT_PDF, build_rag_index


def main():
    print(f"Mengindeks: {DEFAULT_PDF.name}")
    stats = build_rag_index(pdf_path=DEFAULT_PDF, chunk_size=950, overlap=180)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
