"""Bir Chroma collection'inin icerigini ekrana yazdirir (debug amacli)."""
import sys

import chromadb

DB_PATH = "./odtu_rag_db"


def main(collection_name: str) -> None:
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(name=collection_name)
    data = collection.get()

    print(f"--- {collection_name} ({len(data['ids'])} kayit) ---\n")
    for i in range(len(data["ids"])):
        print(f"ID: {data['ids'][i]}")
        print(f"Metin: {data['documents'][i]}")
        print(f"Metadata: {data['metadatas'][i]}")
        print("-" * 50)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "lf_none_minilm"
    main(name)
