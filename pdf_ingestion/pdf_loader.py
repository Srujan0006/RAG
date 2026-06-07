import os
from typing import List, Dict

try:
    import fitz
except ImportError as exc:
    raise ImportError(
        "PyMuPDF is required for PDF extraction. Install with `pip install pymupdf`."
    ) from exc


class PDFLoader:
    def extract(self, pdf_path: str) -> List[Dict[str, str]]:
        doc = fitz.open(pdf_path)
        pages = []

        for page_number in range(len(doc)):
            page = doc[page_number]
            blocks = page.get_text("blocks")
            blocks = sorted(blocks, key=lambda block: (block[1], block[0]))
            text_blocks = [block[4].strip() for block in blocks if block[4].strip()]

            page_text = "\n".join(text_blocks)
            pages.append({
                "source": os.path.basename(pdf_path),
                "page_number": page_number + 1,
                "text": page_text
            })

        doc.close()
        return pages
