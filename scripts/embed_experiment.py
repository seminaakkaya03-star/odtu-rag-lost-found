"""
3. ADIM: Farkli chunking + embedding kombinasyonlarini deneyip
ayri Chroma collection'larina kaydet, ardindan ornek sorgularla karsilastir.
"""
import json

import chromadb
from sentence_transformers import SentenceTransformer

from chunking_strategies import STRATEGIES

OCR_JSON_PATH = "data/ocr_results.json"
DB_PATH = "./odtu_rag_db"

# Turkce destekli, hafif modeller. Daha guclu sonuc icin
# "intfloat/multilingual-e5-base" da denenebilir (daha yavas).
EMBEDDING_MODELS = {
    "minilm": "paraphrase-multilingual-MiniLM-L12-v2",
    "mpnet": "paraphrase-multilingual-mpnet-base-v2",
}

SAMPLE_QUERIES = [
    "kutuphanenin onunde ogrenci kartimi kaybettim",
    "kafeteryada beyaz kulaklik bulundu",
    "anahtarimi kaybettim",
]


def load_posts() -> list[dict]:
    with open(OCR_JSON_PATH, "r", encoding="utf-8") as f:
        return [p for p in json.load(f) if p["text"].strip()]


def build_collections(posts: list[dict]) -> None:
    client = chromadb.PersistentClient(path=DB_PATH)

    for strategy_name, chunk_fn in STRATEGIES.items():
        for model_key, model_name in EMBEDDING_MODELS.items():
            collection_name = f"lf_{strategy_name}_{model_key}"
            print(f"\n=== Olusturuluyor: {collection_name} ===")

            model = SentenceTransformer(model_name)
            client.delete_collection(collection_name) if collection_name in [
                c.name for c in client.list_collections()
            ] else None
            collection = client.create_collection(collection_name)

            ids, docs, metadatas = [], [], []
            for post in posts:
                chunks = chunk_fn(post["text"])
                for i, chunk in enumerate(chunks):
                    ids.append(f"{post['post_id']}_{i}")
                    docs.append(chunk)
                    metadatas.append({
                        "post_id": post["post_id"],
                        "file_name": post["file_name"],
                        "chunk_index": i,
                    })

            if not docs:
                print("  (Bu post setinde chunk yok, atlandi)")
                continue

            embeddings = model.encode(docs, show_progress_bar=False).tolist()
            collection.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)
            print(f"  {len(docs)} chunk eklendi.")


def compare_queries() -> None:
    client = chromadb.PersistentClient(path=DB_PATH)
    models_cache = {key: SentenceTransformer(name) for key, name in EMBEDDING_MODELS.items()}

    for query in SAMPLE_QUERIES:
        print(f"\n################ SORGU: '{query}' ################")
        for strategy_name in STRATEGIES:
            for model_key in EMBEDDING_MODELS:
                collection_name = f"lf_{strategy_name}_{model_key}"
                try:
                    collection = client.get_collection(collection_name)
                except Exception:
                    continue

                query_embedding = models_cache[model_key].encode([query]).tolist()
                result = collection.query(query_embeddings=query_embedding, n_results=3)

                print(f"\n--- {collection_name} ---")
                for doc, dist in zip(result["documents"][0], result["distances"][0]):
                    print(f"  [{dist:.4f}] {doc}")


if __name__ == "__main__":
    posts = load_posts()
    print(f"{len(posts)} post yuklendi (bos OCR sonuclari atlandi).")

    build_collections(posts)
    compare_queries()
