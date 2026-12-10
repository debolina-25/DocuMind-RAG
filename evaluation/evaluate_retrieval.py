import argparse
import json
from pathlib import Path
from app.rag.pipeline import retrieve

def main():
    parser = argparse.ArgumentParser(description="Evaluate source-document retrieval using Hit Rate@K and Recall@K.")
    parser.add_argument("--questions", default="evaluation/sample_questions.json")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if not cases:
        raise SystemExit("No evaluation questions found.")
    hit_total = 0
    recall_total = 0.0
    usable = 0
    for case in cases:
        expected = set(case.get("relevant_sources", []))
        if not expected:
            continue
        results = retrieve(case["question"], args.k)
        retrieved = {doc.metadata.get("source") for doc, _ in results}
        hits = expected & retrieved
        hit_total += int(bool(hits))
        recall_total += len(hits) / len(expected)
        usable += 1
        print(f"Q: {case['question']}")
        print(f"  expected={sorted(expected)} retrieved={sorted(retrieved)} hit={bool(hits)}")
    if not usable:
        raise SystemExit("Add relevant_sources to at least one question in the evaluation JSON.")
    print(f"\nEvaluated: {usable}")
    print(f"Hit Rate@{args.k}: {hit_total / usable:.3f}")
    print(f"Recall@{args.k}: {recall_total / usable:.3f}")

if __name__ == "__main__":
    main()
