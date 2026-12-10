# Evaluation plan

## Retrieval evaluation

Create a representative set of questions for your PDFs. For each question, list the filename(s) that contain the answer in `evaluation/sample_questions.json`.

Run:

```bash
python -m evaluation.evaluate_retrieval --questions evaluation/sample_questions.json --k 4
```

- **Hit Rate@K:** fraction of questions for which at least one relevant source document appears in the top K.
- **Recall@K:** fraction of known relevant source documents retrieved, averaged over questions.

This is document-level evaluation. For a stronger experiment, label relevant page numbers or chunk IDs and calculate page/chunk-level Recall@K, MRR and nDCG.

## Answer review

For each question, inspect the returned answer and evidence. Score each dimension from 1 to 5 in `answer_review_template.csv`.

1. Faithfulness: every claim is supported by the retrieved context.
2. Relevance: answer directly addresses the question.
3. Citation accuracy: cited filename and page support the statement.
4. Completeness: answer includes the key information without irrelevant detail.

Report the number of test questions, embedding model, chunk size, overlap, top-k, LLM model, retrieval metrics, and average human scores in your project README or report. Never claim evaluation scores until you have run the experiment on your own documents.
