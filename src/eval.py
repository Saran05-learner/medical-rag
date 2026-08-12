# =========================================
# MODULE: Evaluation Metrics
# Purpose: Measure retrieval + answer quality
# =========================================

import os
import json
import time
import logging
import numpy as np
from nltk.tokenize import word_tokenize
from rouge_score import rouge_scorer
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Import your RAG system
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from query import MedicalRAG

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
logger = logging.getLogger(__name__)

# -------- PATHS --------
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DATA_PATH  = os.path.join(BASE_DIR, "data", "eval_dataset.json")
REPORTS_DIR     = os.path.join(BASE_DIR, "reports")
REPORT_PATH     = os.path.join(REPORTS_DIR, "eval_report.json")
CM_PATH         = os.path.join(REPORTS_DIR, "confusion_matrix.png")


# =========================================
# METRIC 1 — Token F1, Precision, Recall
# =========================================
def compute_token_f1(prediction: str, reference: str) -> dict:
    pred_tokens = set(word_tokenize(prediction.lower()))
    ref_tokens  = set(word_tokenize(reference.lower()))

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    common = pred_tokens & ref_tokens

    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(ref_tokens)
    f1        = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4)
    }


# =========================================
# METRIC 2 — ROUGE Score
# =========================================
def compute_rouge(prediction: str, reference: str) -> dict:
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )
    scores = scorer.score(reference, prediction)
    return {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4)
    }


# =========================================
# METRIC 3 — Retrieval Metrics
# =========================================
def compute_retrieval_metrics(
    retrieved_sources: list,
    relevant_sources:  list,
    k: int = 5
) -> dict:

    retrieved_k = retrieved_sources[:k]

    # Precision@K — how many retrieved are relevant
    hits      = sum(1 for s in retrieved_k if s in relevant_sources)
    precision = hits / len(retrieved_k) if retrieved_k else 0.0

    # Recall@K — how many relevant were retrieved
    recall    = hits / len(relevant_sources) if relevant_sources else 0.0

    # F1
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    # Hit Rate — was at least 1 relevant source retrieved
    hit_rate  = 1.0 if hits > 0 else 0.0

    # MRR — Mean Reciprocal Rank
    mrr = 0.0
    for rank, source in enumerate(retrieved_k, start=1):
        if source in relevant_sources:
            mrr = 1.0 / rank
            break

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k":    round(recall,    4),
        "f1_at_k":        round(f1,        4),
        "hit_rate":       round(hit_rate,  4),
        "mrr":            round(mrr,       4)
    }


# =========================================
# METRIC 4 — Confusion Matrix
# =========================================
def compute_confusion_matrix(results: list) -> None:
    y_true, y_pred = [], []

    for r in results:
        expected = r["relevant_sources"][0].replace(".pdf", "").lower()
        predicted = (
            r["retrieved_sources"][0].replace(".pdf", "").lower()
            if r["retrieved_sources"] else "none"
        )
        y_true.append(expected)
        y_pred.append(predicted)

    labels = sorted(set(y_true + y_pred))

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(14, 10))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Retrieval Confusion Matrix — Top Source vs Expected Source")
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=150)
    logger.info(f"Confusion matrix saved to {CM_PATH}")


# =========================================
# MAIN EVALUATION PIPELINE
# =========================================
def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # Load eval dataset
    with open(EVAL_DATA_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    logger.info(f"Loaded {len(eval_data)} eval queries")

    # Load RAG system
    rag = MedicalRAG()

    results      = []
    all_f1       = []
    all_precision = []
    all_recall   = []
    all_rouge1   = []
    all_rougeL   = []
    all_ret_precision = []
    all_ret_recall    = []
    all_ret_f1        = []
    all_mrr           = []
    all_hit_rate      = []
    all_response_times = []

    for i, item in enumerate(eval_data):
        query            = item["query"]
        relevant_sources = item["relevant_sources"]
        reference_answer = item["reference_answer"]

        logger.info(f"Evaluating [{i+1}/{len(eval_data)}]: {query}")

        # Time the response
        start = time.time()
        answer, sources = rag.answer(query)
        elapsed = round(time.time() - start, 3)

        # Compute metrics
        token_metrics = compute_token_f1(answer, reference_answer)
        rouge_metrics = compute_rouge(answer, reference_answer)
        ret_metrics   = compute_retrieval_metrics(sources, relevant_sources)

        # Collect for averages
        all_f1.append(token_metrics["f1"])
        all_precision.append(token_metrics["precision"])
        all_recall.append(token_metrics["recall"])
        all_rouge1.append(rouge_metrics["rouge1"])
        all_rougeL.append(rouge_metrics["rougeL"])
        all_ret_precision.append(ret_metrics["precision_at_k"])
        all_ret_recall.append(ret_metrics["recall_at_k"])
        all_ret_f1.append(ret_metrics["f1_at_k"])
        all_mrr.append(ret_metrics["mrr"])
        all_hit_rate.append(ret_metrics["hit_rate"])
        all_response_times.append(elapsed)

        results.append({
            "query":            query,
            "reference_answer": reference_answer,
            "generated_answer": answer,
            "relevant_sources": relevant_sources,
            "retrieved_sources": sources,
            "response_time_sec": elapsed,
            "token_metrics":    token_metrics,
            "rouge_metrics":    rouge_metrics,
            "retrieval_metrics": ret_metrics
        })

    # ---- Aggregate Summary ----
    summary = {
        "total_queries": len(eval_data),
        "answer_quality": {
            "avg_f1":        round(np.mean(all_f1),        4),
            "avg_precision": round(np.mean(all_precision), 4),
            "avg_recall":    round(np.mean(all_recall),    4),
            "avg_rouge1":    round(np.mean(all_rouge1),    4),
            "avg_rougeL":    round(np.mean(all_rougeL),    4)
        },
        "retrieval_quality": {
            "avg_precision_at_k": round(np.mean(all_ret_precision), 4),
            "avg_recall_at_k":    round(np.mean(all_ret_recall),    4),
            "avg_f1_at_k":        round(np.mean(all_ret_f1),        4),
            "avg_mrr":            round(np.mean(all_mrr),           4),
            "avg_hit_rate":       round(np.mean(all_hit_rate),      4)
        },
        "performance": {
            "avg_response_time_sec": round(np.mean(all_response_times), 3),
            "min_response_time_sec": round(np.min(all_response_times),  3),
            "max_response_time_sec": round(np.max(all_response_times),  3)
        }
    }

    # ---- Save Report ----
    report = {"summary": summary, "results": results}
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # ---- Confusion Matrix ----
    compute_confusion_matrix(results)

    # ---- Print Summary ----
    print("\n" + "="*60)
    print("         MEDICAL RAG EVALUATION REPORT")
    print("="*60)

    print("\n📊 ANSWER QUALITY")
    print(f"  Avg F1 Score    : {summary['answer_quality']['avg_f1']}")
    print(f"  Avg Precision   : {summary['answer_quality']['avg_precision']}")
    print(f"  Avg Recall      : {summary['answer_quality']['avg_recall']}")
    print(f"  Avg ROUGE-1     : {summary['answer_quality']['avg_rouge1']}")
    print(f"  Avg ROUGE-L     : {summary['answer_quality']['avg_rougeL']}")

    print("\n🔍 RETRIEVAL QUALITY")
    print(f"  Precision@K     : {summary['retrieval_quality']['avg_precision_at_k']}")
    print(f"  Recall@K        : {summary['retrieval_quality']['avg_recall_at_k']}")
    print(f"  F1@K            : {summary['retrieval_quality']['avg_f1_at_k']}")
    print(f"  Hit Rate        : {summary['retrieval_quality']['avg_hit_rate']}")
    print(f"  MRR             : {summary['retrieval_quality']['avg_mrr']}")

    print("\n⚡ PERFORMANCE")
    print(f"  Avg Response    : {summary['performance']['avg_response_time_sec']}s")
    print(f"  Fastest Query   : {summary['performance']['min_response_time_sec']}s")
    print(f"  Slowest Query   : {summary['performance']['max_response_time_sec']}s")

    print("\n" + "="*60)
    print(f"Full report saved to: {REPORT_PATH}")
    print(f"Confusion matrix saved to: {CM_PATH}")


if __name__ == "__main__":
    main()