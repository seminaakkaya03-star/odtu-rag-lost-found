"""
Tamamen lokal calisan ODTU Kayip/Buluntu RAG ajani.
- Internet/Gemini API'ye bagimliligi yok.
- Hybrid (BM25 + embedding) retrieval + Cross-Encoder Reranker kullanir.
- Sohbet / ilan ekleme / arama (RAG) modlarini basit niyet siniflandirmasiyla ayirir.

Calistirmadan once:
    pip install chromadb sentence-transformers rank_bm25 pandas

Veri kaynagi: data/ocr_results.csv (filename, text kolonlari)
"""
import os
import re

import chromadb
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

OCR_CSV_PATH = "data/ocr_results.csv"
DB_PATH = "./odtu_rag_db"
COLLECTION_NAME = "lf_sentence_mpnet_local"

EMBED_MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

HYBRID_ALPHA = 0.3  # BASAMAK 3'teki optimizasyon: BM25'e daha fazla agirlik
MIN_CHUNK_LEN = 15
RETRIEVE_K = 10
RERANK_TOP_N = 3


# ---------------------------------------------------------------------------
# Veri hazirlama: chunking + index kurma
# ---------------------------------------------------------------------------

def chunk_by_sentence(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) >= MIN_CHUNK_LEN]


def simple_tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\sçğıöşü]", " ", text)
    return text.split()


def load_posts(csv_path: str = OCR_CSV_PATH) -> list[dict]:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]

    posts = []
    for idx, row in df.iterrows():
        posts.append({
            "post_id": f"post{idx}",
            "file_name": row["filename"],
            "url": row.get("url", ""),
            "text": str(row["text"]),
        })
    return posts


class LostFoundIndex:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        self.reranker = CrossEncoder(RERANKER_MODEL_NAME)

        self.client = chromadb.PersistentClient(path=DB_PATH)
        self.collection = self._build_or_load_collection()

        all_data = self.collection.get()
        self.bm25_docs = all_data["documents"]
        self.bm25_metadatas = all_data["metadatas"]
        self.bm25 = BM25Okapi([simple_tokenize(d) for d in self.bm25_docs])

    def _build_or_load_collection(self):
        existing = [c.name for c in self.client.list_collections()]
        if COLLECTION_NAME in existing:
            return self.client.get_collection(COLLECTION_NAME)

        print("Index bulunamadi, sifirdan kuruluyor (bu islem birkac dakika surebilir)...")
        posts = load_posts()
        collection = self.client.create_collection(
            COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )

        ids, docs, metadatas = [], [], []
        for post in posts:
            for i, chunk in enumerate(chunk_by_sentence(post["text"])):
                ids.append(f"{post['post_id']}_{i}")
                docs.append(chunk)
                metadatas.append({
                    "post_id": post["post_id"],
                    "file_name": post["file_name"],
                    "url": post["url"],
                    "chunk_index": i,
                })

        embeddings = self.embedder.encode(docs, show_progress_bar=True).tolist()
        collection.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)
        print(f"Index kuruldu: {len(docs)} chunk.")
        return collection

    def hybrid_search(self, query: str, k: int = RETRIEVE_K, alpha: float = HYBRID_ALPHA):
        import numpy as np

        query_embedding = self.embedder.encode([query])[0]
        all_embeddings = np.array(self.collection.get(include=["embeddings"])["embeddings"])
        sem_dists = np.linalg.norm(all_embeddings - query_embedding, axis=1)
        sem_scores = 1 / (1 + sem_dists)
        sem_norm = (sem_scores - sem_scores.min()) / (sem_scores.max() - sem_scores.min() + 1e-9)

        bm25_scores = np.array(self.bm25.get_scores(simple_tokenize(query)))
        bm25_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-9)

        combined = alpha * sem_norm + (1 - alpha) * bm25_norm
        top_idx = np.argsort(combined)[::-1][:k]
        return [
            (self.bm25_docs[i], float(combined[i]), self.bm25_metadatas[i])
            for i in top_idx
        ]

    def search_and_rerank(self, query: str) -> list[dict]:
        candidates = self.hybrid_search(query, k=RETRIEVE_K)
        pairs = [(query, doc) for doc, _, _ in candidates]
        rerank_scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True
        )
        results = []
        for (doc, hybrid_score, meta), rerank_score in ranked[:RERANK_TOP_N]:
            results.append({
                "text": doc,
                "hybrid_score": hybrid_score,
                "rerank_score": float(rerank_score),
                "file_name": meta["file_name"],
                "url": meta.get("url", ""),
            })
        return results


# ---------------------------------------------------------------------------
# Niyet siniflandirma (kural bazli, LLM gerektirmez)
# ---------------------------------------------------------------------------

GREETING_PATTERNS = [
    "merhaba", "selam", "kimsin", "naber", "nasılsın", "günaydın", "iyi günler",
]
ADD_LISTING_PATTERNS = [
    "ilan eklemek", "ilan vermek", "yeni ilan", "eşya kaybettim ekle",
    "buldum bildirmek", "ilan oluştur", "sisteme eklemek",
]


def classify_intent(message: str) -> str:
    msg = message.lower()
    if any(p in msg for p in GREETING_PATTERNS):
        return "chat"
    if any(p in msg for p in ADD_LISTING_PATTERNS):
        return "add_listing"
    return "search"


# ---------------------------------------------------------------------------
# Yanit ureten fonksiyonlar (sablona dayali, API'siz)
# ---------------------------------------------------------------------------

def handle_chat(message: str) -> str:
    return (
        "Merhaba! Ben ODTÜ Kayıp & Buluntu Asistanı'yım. Kampüste kaybettiğin "
        "veya bulduğun eşyalarla ilgili sorularını yanıtlamak için buradayım. "
        "Bana ne kaybettiğini ya da ne bulduğunu yazabilirsin."
    )


def handle_add_listing(message: str) -> str:
    return (
        "Yeni bir ilan eklemek için şu bilgilere ihtiyacım var:\n"
        "1) Ne kaybettin/buldun? (eşya adı)\n"
        "2) Nerede ve ne zaman?\n"
        "3) Sana nasıl ulaşılabilir?\n"
        "Bu bilgileri tek mesajda paylaşabilirsin, ilanı kaydedeceğim."
    )


def handle_search(message: str, index: LostFoundIndex) -> str:
    results = index.search_and_rerank(message)
    if not results:
        return "Aradığın eşleşen bir kayıp/buluntu ilanı bulamadım."

    top = results[0]
    lines = [f"Sorunla en alakalı bulduğum ilan:\n\n\"{top['text']}\""]
    if top["url"]:
        lines.append(f"\nInstagram linki: {top['url']}")
    else:
        lines.append(f"\nKaynak görsel: {top['file_name']}")

    if len(results) > 1:
        lines.append("\nDiğer olası eşleşmeler:")
        for r in results[1:]:
            lines.append(f"- {r['text']}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Etkilesimli ajan dongusu
# ---------------------------------------------------------------------------

def run_agent():
    print("ODTU Kayip & Buluntu Ajani (tamamen lokal). Cikmak icin 'q' yaz.\n")
    index = LostFoundIndex()

    while True:
        message = input("Sen: ").strip()
        if message.lower() in ("q", "quit", "exit"):
            break

        intent = classify_intent(message)
        if intent == "chat":
            answer = handle_chat(message)
        elif intent == "add_listing":
            answer = handle_add_listing(message)
        else:
            answer = handle_search(message, index)

        print(f"\nAjan: {answer}\n")


if __name__ == "__main__":
    run_agent()
