import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

from config import EMBEDDING_MODEL_NAME


class EmbeddingModel:
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_transformers = "bge" in model_name.lower() or model_name.startswith("BAAI/")

        if self.use_transformers:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True,
                use_fast=True,
            )
            self.model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                device_map="auto" if self.device == "cuda" else None,
            )
            self.model.eval()
        else:
            self.model = SentenceTransformer(model_name)

    def _mean_pool(self, model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9
        )

    def encode(self, texts, batch_size: int = 32):
        if self.use_transformers:
            embeddings = []
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                tokens = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=512,
                ).to(self.device)
                with torch.no_grad():
                    outputs = self.model(**tokens)
                pooled = self._mean_pool(outputs, tokens["attention_mask"])
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                embeddings.append(normalized.cpu().numpy())
            return np.vstack(embeddings)

        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return embeddings / norms