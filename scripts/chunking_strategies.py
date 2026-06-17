"""
Denenecek farkli chunking stratejileri.
Instagram lost&found postlari kisa oldugu icin chunking'in etkisini
karsilastirmali olarak gormek amaclanir.
"""
import re


def chunk_none(text: str) -> list[str]:
    """Hic bolme yapma, post'un tamamini tek chunk olarak kullan."""
    return [text] if text.strip() else []


def chunk_fixed_size(text: str, size: int = 100, overlap: int = 20) -> list[str]:
    """Sabit karakter uzunlugunda, overlap'li bolme."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def chunk_by_sentence(text: str) -> list[str]:
    """Noktalama isaretlerine gore cumle bazli bolme."""
    text = text.strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_sentence_groups(text: str, group_size: int = 2) -> list[str]:
    """Cumleleri grup_size kadar grupla, kisa metinlerde baglam kaybini azaltir."""
    sentences = chunk_by_sentence(text)
    if not sentences:
        return []
    return [
        " ".join(sentences[i:i + group_size])
        for i in range(0, len(sentences), group_size)
    ]


STRATEGIES = {
    "none": chunk_none,
    "fixed_100_20": lambda t: chunk_fixed_size(t, size=100, overlap=20),
    "fixed_200_40": lambda t: chunk_fixed_size(t, size=200, overlap=40),
    "sentence": chunk_by_sentence,
    "sentence_group_2": lambda t: chunk_sentence_groups(t, group_size=2),
}
