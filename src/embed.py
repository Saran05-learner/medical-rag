import os, json, logging
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS_FILE      = os.path.join(BASE_DIR, "data", "processed", "chunks.json")
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "index", "faiss.index")
METADATA_PATH    = os.path.join(BASE_DIR, "index", "metadata.json")
EMBEDDING_MODEL = "NeuML/pubmedbert-base-embeddings"

def load_chunks(path: str) -> list:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing chunks file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    if not chunks:
        raise ValueError("chunks.json is empty.")
    return chunks

def build_index(embeddings: np.ndarray) -> faiss.Index:
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index

def main():
    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    chunks = load_chunks(CHUNKS_FILE)

    logger.info("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [c["text"] for c in chunks]
    logger.info(f"Encoding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True).astype("float32")

    index = build_index(embeddings)
    faiss.write_index(index, FAISS_INDEX_PATH)

    metadata = [{"chunk_id": i, "source": c["source"], "text": c["text"]} for i, c in enumerate(chunks)]
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info("Indexing complete ✅")

if __name__ == "__main__":
    main()