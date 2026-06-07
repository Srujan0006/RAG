import json
from typing import List

import redis

from config import REDIS_DB, REDIS_HOST, REDIS_PORT


class RedisStore:

    def __init__(self):
        self.db = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            decode_responses=True,
        )

    def _chunk_key(self, chunk_id: str) -> str:
        return f"chunk:{chunk_id}"

    def save_chunk(self, chunk_id: str, metadata: dict) -> None:
        self.db.set(self._chunk_key(chunk_id), json.dumps(metadata))

    def get_chunk(self, chunk_id: str) -> dict:

        data = self.db.get(self._chunk_key(chunk_id))

        return json.loads(data) if data is not None else {}

    def get_all_chunks(self) -> List[dict]:
        keys = list(self.db.scan_iter(match="chunk:*"))
        sorted_keys = sorted(keys, key=lambda key: int(key.split(":", 1)[1]))
        return [json.loads(self.db.get(key)) for key in sorted_keys]

    def clear(self) -> None:
        for key in self.db.scan_iter(match="chunk:*"):
            self.db.delete(key)
