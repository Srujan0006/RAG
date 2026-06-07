import re
import unicodedata


class TextPreprocessor:
    def __init__(self, lowercase: bool = True):
        self.lowercase = lowercase

    def clean(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)

        text = text.replace("\u2028", " ").replace("\u2029", " ")
        text = text.replace("\x0c", " ").replace("\r", "\n")
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[ ]*\n[ ]*", "\n", text)
        text = re.sub(r"[^\w\s\.,!\?;:\(\)\-\[\]\"']", "", text)

        text = text.strip()

        if self.lowercase:
            text = text.lower()

        return text