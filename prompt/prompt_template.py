from typing import List, Dict

class PromptTemplate:
    TEMPLATE = (
        "You are a retrieval-augmented generation assistant. "
        "Answer the question using ONLY the provided context. "
        "Cite sources using the source, page, and chunk information. "
        "If the answer cannot be found in the context, say that the information is not available.\n\n"
        "Context:\n{context}\n\n"
        "Question: {query}\n"
        "Answer:"
    )

    def build_prompt(self, query: str, context: str) -> str:
        if not context:
            context = "No context was retrieved."
        return self.TEMPLATE.format(query=query.strip(), context=context.strip())

    def build_context_list(self, sources: List[Dict]) -> str:
        citation_lines = [
            f"- source: {item['source']}, page: {item['page']}, chunk: {item['chunk_id']}, score: {item['score']:.4f}"
            for item in sources
        ]
        return "\n".join(citation_lines)
