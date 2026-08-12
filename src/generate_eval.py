# src/generate_eval.py
# Auto-generates eval dataset from your existing chunks.json

import json, os, random

import re

def clean_reference(text: str) -> str:
    # Remove all caps words (headers like PHYSICIANS, FOR PATIENTS)
    text = re.sub(r'\b[A-Z]{2,}\b', '', text)
    # Remove numbered list markers
    text = re.sub(r'^\d+[\.\)]\s*', '', text, flags=re.MULTILINE)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def find_best_chunk(chunks, keyword):
    matches = [
        c for c in chunks
        if keyword.lower() in c["source"].lower()
        or keyword.lower() in c["text"].lower()
    ]
    if not matches:
        return None, None

    best = max(matches, key=lambda c: c["text"].lower().count(keyword.lower()))

    # ✅ Clean the reference before returning
    cleaned = clean_reference(best["text"][:500])
    return cleaned, best["source"]

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS_FILE = os.path.join(BASE_DIR, "data", "processed", "chunks.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "data", "eval_dataset.json")

# Define queries per disease — just the questions, no manual answers needed
QUERY_TEMPLATES = [
    ("diabetes",       "What are the symptoms of diabetes?"),
    ("diabetes",       "How is diabetes managed?"),
    ("parkinsons",     "What medications are used for Parkinsons?"),
    ("parkinsons",     "What causes Parkinsons disease?"),
    ("alzheimers",     "What are the symptoms of Alzheimers?"),
    ("hypertension",   "How is hypertension diagnosed?"),
    ("asthma",         "What triggers an asthma attack?"),
    ("malaria",        "What causes malaria?"),
    ("heart",          "What are early signs of heart attack?"),
    ("stroke",         "What are the symptoms of stroke?"),
    ("cancer",         "What are the symptoms of cancer?"),
    ("tuberculosis",   "How is tuberculosis treated?"),
    ("dementia",       "What diseases cause memory loss?"),
    ("epilepsy",       "What are the symptoms of epilepsy?"),
    ("fever",          "What causes fever?"),
    ("flu",            "How is flu different from common cold?"),
    ("diarrhea",       "How is diarrhea treated?"),
    ("pneumonia",      "What causes pneumonia in children?"),
]

def find_best_chunk(chunks, keyword):
    # Find most relevant chunk for keyword as reference answer
    matches = [
        c for c in chunks
        if keyword.lower() in c["source"].lower()
        or keyword.lower() in c["text"].lower()
    ]
    if not matches:
        return None, None
    # Pick chunk with most keyword mentions
    best = max(matches, key=lambda c: c["text"].lower().count(keyword.lower()))
    return best["text"][:500], best["source"]  # first 500 chars as reference

def main():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    eval_data = []
    skipped   = []

    for keyword, query in QUERY_TEMPLATES:
        ref_answer, source = find_best_chunk(chunks, keyword)

        if not ref_answer:
            skipped.append(query)
            continue

        eval_data.append({
            "query":            query,
            "relevant_sources": [source],
            "reference_answer": ref_answer
        })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2, ensure_ascii=False)

    print(f"Generated {len(eval_data)} eval entries")
    if skipped:
        print(f"Skipped {len(skipped)} — no matching chunks found:")
        for q in skipped:
            print(f"  - {q}")

if __name__ == "__main__":
    main()