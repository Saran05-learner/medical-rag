import os, json, logging
import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "index", "faiss.index")
METADATA_PATH    = os.path.join(BASE_DIR, "index", "metadata.json")
EMBEDDING_MODEL = "NeuML/pubmedbert-base-embeddings"
GENERATION_MODEL = "google/flan-t5-large"
TOP_K            = 7
MIN_SCORE        = 0.25
MAX_CHUNKS = 2 


class MedicalRAG:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        self.embedder  = SentenceTransformer(EMBEDDING_MODEL)
        self.tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
        self.generator = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL).to(self.device)

        self.index = faiss.read_index(FAISS_INDEX_PATH)
        print(f"Index type: {type(self.index)}")
        print(f"Total vectors in index: {self.index.ntotal}")
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        assert len(self.metadata) == self.index.ntotal, (
            "Metadata and FAISS index are out of sync — re-run embed.py"
        )

    def answer(self, query: str) -> tuple[str, list[str]]:
        query = query.strip()
        if not query:
            raise ValueError("Query must not be empty.")

        # Embed + normalize query
        q_emb = self.embedder.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(q_emb)

        distances, indices = self.index.search(q_emb, TOP_K)

        print(f"\n📌 Query: {query}")
        print(f"{'─'*60}")
        for rank, (score, idx) in enumerate(zip(distances[0], indices[0])):
            print(f"Rank #{rank+1}")
            print(f"  Score : {score:.4f}")
            print(f"  Source: {self.metadata[idx]['source']}")
            print(f"  Chunk : {self.metadata[idx]['text'][:300]}...")
        print()
        print(f"{'─'*60}\n")

        MIN_SCORE = 0.25  # keep chunks with cosine similarity above this

        chunks, sources = [], set()
        for score, idx in zip(distances[0], indices[0]):
            if score < MIN_SCORE:       # filter OUT low scores
                continue
            if len(chunks) >= MAX_CHUNKS:   # stop after 2 chunks
                break
            chunks.append(self.metadata[idx]["text"])
            sources.add(self.metadata[idx]["source"])

        if not chunks:
            return "No relevant information found in the knowledge base.", []

        context = "\n".join(chunks)
        # ✅ Replace current prompt
        # ✅ Revert to this
        prompt = (
            f"You are a medical assistant. "
            f"Using ONLY the information in the context below, "
            f"list all symptoms and details mentioned clearly and in full sentences. "
            f"Do not summarize. Do not skip details. "
            f"If the answer is not in the context, "
            f"say 'Not found in provided documents'.\n\n"
            f"Question: {query}\n\n"
            f"Context:\n{context}\n\n"
            f"Answer:"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        if inputs["input_ids"].shape[1] == 1024:
            logger.warning("Prompt truncated to 1024 tokens")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.generator.generate(
            **inputs,
            max_new_tokens=200,     
            num_beams=2,            # keep for speed
            early_stopping=False,   # don't stop early
            no_repeat_ngram_size=3,
            length_penalty=2.0
)

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True), list(sources)


if __name__ == "__main__":
    rag = MedicalRAG()
    print("\n🩺 Medical RAG System Ready. Type 'exit' to quit.\n")

    while True:
        query = input("Ask a medical question: ").strip()
        if not query:
            continue
        if query.lower() == "exit":
            break

        answer, sources = rag.answer(query)
        print(f"\n🧠 Answer:\n{answer}")
        print(f"\n📚 Sources:\n" + "\n".join(f"- {s}" for s in sources))