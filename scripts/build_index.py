"""
Kalici (diskte saklanan) Chroma index'i kurar.
chromadb.PersistentClient kullanildigi icin veriler SSD/HDD'de
./odtu_multilingual_db klasorune yazilir; islem/runtime kapansa da
index tekrar embed edilmeden ayni klasordan yuklenir.

Calistirmadan once:
    pip install chromadb sentence-transformers pandas

Veri kaynagi: data/ocr_results.csv (filename, text kolonlari)
"""
from chunking_strategies import chunk_by_sentence
from nlp_agent_rag import load_posts
import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "./odtu_multilingual_db"
COLLECTION_NAME = "lf_sentence_mpnet_multilingual"
EMBED_MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
MIN_CHUNK_LEN = 15


def build_index() -> None:
    client = chromadb.PersistentClient(path=DB_PATH)

    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        print(f"'{COLLECTION_NAME}' zaten '{DB_PATH}' altinda mevcut, yeniden kurulmadi.")
        return

    print(f"'{DB_PATH}' altinda '{COLLECTION_NAME}' kuruluyor...")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    posts = load_posts()
    ids, docs, metadatas = [], [], []
    for post in posts:
        chunks = [c for c in chunk_by_sentence(post["text"]) if len(c) >= MIN_CHUNK_LEN]
        for i, chunk in enumerate(chunks):
            ids.append(f"{post['post_id']}_{i}")
            docs.append(chunk)
            metadatas.append({
                "post_id": post["post_id"],
                "file_name": post["file_name"],
                "url": post.get("url", ""),
                "chunk_index": i,
            })

    embeddings = embedder.encode(docs, show_progress_bar=True).tolist()
    collection.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)
    print(f"Index kuruldu: {len(docs)} chunk, '{DB_PATH}' klasorune kaydedildi.")


if __name__ == "__main__":
    build_index()
