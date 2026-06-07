import re
from typing import List


class Chunker:
    def __init__(self, chunk_size: int = 900, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _recursive_split(self, text: str) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]

        delimiters = ['. ', '\n', '? ', '! ', '; ', ', ']
        for delimiter in delimiters:
            if delimiter in text:
                pieces = [segment.strip() for segment in text.split(delimiter) if segment.strip()]
                if len(pieces) > 1:
                    output = []
                    buffer = ''
                    for piece in pieces:
                        candidate = f'{buffer} {piece}'.strip()
                        if len(candidate) <= self.chunk_size:
                            buffer = candidate
                        else:
                            if buffer:
                                output.append(buffer)
                            buffer = piece
                    if buffer:
                        output.append(buffer)

                    if len(output) > 1:
                        chunks = []
                        for item in output:
                            chunks.extend(self._recursive_split(item))
                        return chunks

        return [text[i:i+self.chunk_size] for i in range(0, len(text), self.chunk_size - self.overlap)]

    def chunk(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []

        segments = self._recursive_split(text)
        final_chunks = []
        for segment in segments:
            if len(segment) <= self.chunk_size:
                final_chunks.append(segment)
            else:
                for start in range(0, len(segment), self.chunk_size - self.overlap):
                    final_chunks.append(segment[start:start + self.chunk_size])

        return final_chunks