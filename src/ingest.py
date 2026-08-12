import os, json, logging
import pdfplumber
import re

def clean_text(text: str) -> str:

    # 1. Remove webpage navigation boilerplate (WHO, CDC, NIH pages)
    text = re.sub(
        r'(Donate|Home|Newsroom|Fact\s*sheets?|Detail|Skip to|'
        r'CDC Home|Centers for Disease Control|'
        r'National Institutes of Health|'
        r'Quick Reference Guide)[^\n]*\n',
        '', text, flags=re.IGNORECASE
    )

    # 2. Remove multilingual navigation
    # (Arabic, Chinese, French, Russian, Spanish links on WHO pages)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)

    # 3. Remove URLs and DOI links
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'doi:\s*\S+', '', text, flags=re.IGNORECASE)

    # 4. Remove page numbers and headers
    # e.g. "Page 38", "Page 3 of 12", "- 3 -"
    text = re.sub(r'Page\s*\d+(\s*of\s*\d+)?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'-\s*\d+\s*-', '', text)

    # 5. Remove copyright and legal lines
    text = re.sub(
        r'(©|Copyright|All rights reserved|'
        r'This document is|Reproduction prohibited)[^\n]*\n',
        '', text, flags=re.IGNORECASE
    )

    # 6. Remove reference list lines (e.g. "[1] Smith et al...")
    text = re.sub(r'\[\d+\][^\n]*\n', '', text)
    text = re.sub(r'\(\d+\)\s+\w+.*?\n', '', text)

    # 7. Remove figure and table captions
    text = re.sub(
        r'(Figure|Fig|Table)\s*\d+[^\n]*\n',
        '', text, flags=re.IGNORECASE
    )

    # 8. Remove repeated dashes, underscores, or equal signs (dividers)
    text = re.sub(r'[-_=]{3,}', '', text)

    # 9. Remove standalone numbers (lone page numbers)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

    # 10. Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DOCS_DIR = os.path.join(BASE_DIR, "data", "raw_docs")
OUTPUT_DIR  = os.path.join(BASE_DIR, "data", "processed")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "chunks.json")

CHUNK_SIZE   = 200
OVERLAP      = 40
MIN_WORDS    = 100
MIN_CHUNK_WORDS = 50


def extract_text_from_pdf(pdf_path: str) -> str:
    pages = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages.append(page_text)
    except Exception as e:
        logger.warning(f"Failed to read {pdf_path}: {e}")
    return "\n".join(pages).strip()


def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=OVERLAP) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunk_words = words[start : start + chunk_size]
        if len(chunk_words) < MIN_CHUNK_WORDS:
            break
        chunks.append(" ".join(chunk_words))
        start += chunk_size - overlap
    return chunks


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pdf_files = [f for f in os.listdir(RAW_DOCS_DIR) if f.endswith(".pdf")]

    if not pdf_files:
        logger.error("No PDF files found in raw_docs/")
        return

    all_chunks = []

    for pdf_file in pdf_files:
        logger.info(f"Processing: {pdf_file}")
        text = extract_text_from_pdf(os.path.join(RAW_DOCS_DIR, pdf_file))

        text = clean_text(text)

        if len(text.split()) < MIN_WORDS:
            logger.warning(f"Skipping {pdf_file} — insufficient text")
            continue

        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": pdf_file,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "word_count": len(chunk.split())
            })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    logger.info(f"Ingestion complete — {len(all_chunks)} chunks saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()