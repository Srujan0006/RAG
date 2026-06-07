from typing import List, Dict

from config import MAX_CONTEXT_TOKENS, MAX_MERGE_WORDS


class ContextBuilder:
    def estimate_tokens(self, text: str) -> int:
        return len(text.split())

    def _merge_neighbors(self, chunks: List[Dict]) -> List[Dict]:
        merged = []
        for item in chunks:
            if (
                merged
                and item["source"] == merged[-1]["source"]
                and item["page"] == merged[-1]["page"]
                and item["position"] == merged[-1]["position"] + 1
                and self.estimate_tokens(merged[-1]["text"]) + self.estimate_tokens(item["text"]) <= MAX_MERGE_WORDS
            ):
                merged[-1]["text"] += "\n\n" + item["text"]
                merged[-1]["chunk_ids"].append(item["chunk_id"])
            else:
                merged.append({
                    **item,
                    "chunk_ids": [item["chunk_id"]],
                })
        return merged

    def build_context(self, retrieved_chunks: List[Dict]) -> Dict:
        unique = []
        seen = set()
        for item in retrieved_chunks:
            if item["chunk_id"] in seen:
                continue
            seen.add(item["chunk_id"])
            unique.append(item)

        unique.sort(key=lambda x: x["score"], reverse=True)
        merged = self._merge_neighbors(unique)

        context_parts = []
        total_tokens = 0
        sources = []
        for item in merged:
            candidate = f"[source={item['source']}|page={item['page']}|chunk={item['chunk_id']}]\n{item['text']}"
            current_tokens = self.estimate_tokens(candidate)
            if total_tokens + current_tokens > MAX_CONTEXT_TOKENS:
                break
            context_parts.append(candidate)
            total_tokens += current_tokens
            sources.append({
                "source": item["source"],
                "page": item["page"],
                "chunk_id": item["chunk_id"],
                "score": item["score"],
            })

        return {
            "context": "\n\n".join(context_parts),
            "sources": sources,
            "total_tokens": total_tokens,
        }
