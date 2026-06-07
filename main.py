import argparse
import sys

from rag_system import RAGPipeline
from logger import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run the RAG system.")
    parser.add_argument("--build", action="store_true", help="Build the FAISS and Redis index from PDFs.")
    parser.add_argument("--query", type=str, help="Ask a question against the indexed documents.")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top candidates to retrieve.")
    args = parser.parse_args()

    pipeline = RAGPipeline()

    if args.build:
        try:
            count = pipeline.build_index()
            logger.info("Index built successfully with %d chunks.", count)
        except Exception as exc:
            logger.exception("Failed to build index: %s", exc)
            sys.exit(1)

    if args.query:
        try:
            result = pipeline.query(args.query, top_k=args.top_k)
            print("\nRetrieved Context:\n")
            print(result["context"])
            print("\nSources:\n")
            for source in result["sources"]:
                print(f"- {source['source']} page {source['page']} chunk {source['chunk_id']} score {source['score']:.4f}")
            print("\nDebug Prompt:\n")
            print(result["prompt"])
        except Exception as exc:
            logger.exception("Failed to answer query: %s", exc)
            sys.exit(1)

    if not args.build and not args.query:
        parser.print_help()


if __name__ == "__main__":
    main()