
import json
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from app.config import settings, INDEX_DIR
from app.rag.ingestion import extract_pdf_pages, split_documents
from app.rag.llm import get_llm, SYSTEM_PROMPT
from app.rag.metrics import analyze_information_gain


_vector_store: FAISS | None = None
_embeddings: HuggingFaceEmbeddings | None = None


def get_embeddings():
    global _embeddings

    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    return _embeddings


def extract_structured_dataset(context: str) -> dict:
    """Extract categorical dataset records using Gemini."""

    extraction_prompt = f"""
Extract the complete categorical dataset from the document context.

Return ONLY valid JSON:

{{
    "target": "class_column_name",
    "attributes": ["attribute_1", "attribute_2"],
    "expected_record_count": 14,
    "records": [
        {{
            "attribute_1": "value",
            "attribute_2": "value",
            "class_column_name": "class_value"
        }}
    ]
}}

Rules:
1. Extract only records explicitly present in the context.
2. Do not invent, infer, or reconstruct missing records.
3. Do not include test records when extracting training data.
4. Preserve original column names and values.
5. Remove duplicate rows caused by overlapping chunks.
6. Set expected_record_count only if explicitly stated.
7. If the count is not stated, use null.
8. Include every available training record.

DOCUMENT CONTEXT:
{context}
"""

    response = get_llm().invoke(extraction_prompt)
    content = response.content

    if isinstance(content, list):
        content = "\n".join(
            block if isinstance(block, str)
            else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type") == "text")
        )

    if not isinstance(content, str):
        raise ValueError("Gemini returned an invalid extraction response.")

    content = content.strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[1]
        content = content.rsplit("```", 1)[0].strip()

    try:
        dataset = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Could not parse the extracted dataset as JSON."
        ) from exc

    required_keys = {
        "target",
        "attributes",
        "records",
        "expected_record_count",
    }

    if not isinstance(dataset, dict) or not required_keys.issubset(dataset):
        raise ValueError("Extracted dataset is missing required fields.")

    if not isinstance(dataset["records"], list) or not dataset["records"]:
        raise ValueError("No dataset records were extracted.")

    if not isinstance(dataset["attributes"], list) or not dataset["attributes"]:
        raise ValueError("No dataset attributes were extracted.")

    return dataset


def validate_structured_dataset(dataset: dict) -> None:
    """Validate extracted records before numerical calculations."""

    target = dataset["target"]
    attributes = dataset["attributes"]
    records = dataset["records"]
    expected_count = dataset["expected_record_count"]

    if not isinstance(target, str) or not target.strip():
        raise ValueError("Invalid target column.")

    if not isinstance(attributes, list) or not attributes:
        raise ValueError("Invalid attribute list.")

    if any(not isinstance(attr, str) or not attr.strip() for attr in attributes):
        raise ValueError("Attribute names must be non-empty strings.")

    if len(attributes) != len(set(attributes)):
        raise ValueError("Duplicate attributes detected.")

    if target in attributes:
        raise ValueError("Target column cannot also be an attribute.")

    if not isinstance(records, list) or not records:
        raise ValueError("Dataset contains no records.")

    if expected_count is not None:
        if (
            isinstance(expected_count, bool)
            or not isinstance(expected_count, int)
            or expected_count <= 0
        ):
            raise ValueError("Invalid expected record count.")

        if len(records) != expected_count:
            raise ValueError(
                f"Incomplete dataset: expected {expected_count} records, "
                f"but extracted {len(records)}."
            )

    required_fields = set(attributes) | {target}

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index + 1} is not a valid object.")

        missing = required_fields - record.keys()

        if missing:
            raise ValueError(
                f"Record {index + 1} is missing fields: {sorted(missing)}"
            )

        for field in required_fields:
            value = record[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, (str, int, float))
            ):
                raise ValueError(
                    f"Invalid value in record {index + 1}, field '{field}'."
                )

            if isinstance(value, str) and not value.strip():
                raise ValueError(
                    f"Empty value in record {index + 1}, field '{field}'."
                )


def build_index(pdf_paths: list[Path]) -> dict:
    global _vector_store

    all_pages: list[Document] = []

    for path in pdf_paths:
        all_pages.extend(extract_pdf_pages(path))

    if not all_pages:
        raise ValueError(
            "No extractable text found. The PDFs may be scanned; OCR is not included yet."
        )

    chunks = split_documents(all_pages)

    _vector_store = FAISS.from_documents(chunks, get_embeddings())

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    _vector_store.save_local(str(INDEX_DIR))

    return {
        "indexed_files": sorted(
            {doc.metadata["source"] for doc in all_pages}
        ),
        "pages_extracted": len(all_pages),
        "chunks_created": len(chunks),
    }


def load_index():
    global _vector_store

    if _vector_store is None and (INDEX_DIR / "index.faiss").exists():
        _vector_store = FAISS.load_local(
            str(INDEX_DIR),
            get_embeddings(),
            allow_dangerous_deserialization=True,
        )

    return _vector_store


def retrieve(question: str, top_k: int = 8):
    store = load_index()

    if store is None:
        raise ValueError(
            "No index found. Upload PDFs and index documents first."
        )

    return store.similarity_search_with_score(question, k=top_k)


def analyze_document_information_gain(
    question: str,
    top_k: int = 8,
) -> dict:
    """
    Extract a dataset from retrieved PDF passages,
    validate it, and calculate entropy and information gain using Python.
    """

    results = retrieve(question, top_k)

    if not results:
        raise ValueError("No relevant document passages were retrieved.")

    context_parts = []
    sources = []

    for doc, score in results:
        filename = doc.metadata.get("source", "Unknown")
        page = int(doc.metadata.get("page", 0))

        context_parts.append(
            f"[SOURCE: {filename}, PAGE: {page}]\n{doc.page_content}"
        )

        sources.append({
            "filename": filename,
            "page": page,
            "chunk_id": doc.metadata.get("chunk_id", "unknown"),
            "score": float(score),
            "text": doc.page_content,
        })

    context = "\n\n".join(context_parts)

    dataset = extract_structured_dataset(context)

    validate_structured_dataset(dataset)

    analysis = analyze_information_gain(
        records=dataset["records"],
        target=dataset["target"],
        attributes=dataset["attributes"],
    )

    return {
        "analysis": analysis,
        "sources": sources,
        "records_used": dataset["records"],
    }


def answer_question(question: str, top_k: int = 8) -> dict:
    results = retrieve(question, top_k)

    if not results:
        return {
            "answer": "I could not find relevant passages in the indexed documents.",
            "sources": [],
        }

    context_parts = []
    sources = []

    for doc, score in results:
        filename = doc.metadata.get("source", "Unknown")
        page = int(doc.metadata.get("page", 0))

        context_parts.append(
            f"[SOURCE: {filename}, PAGE: {page}]\n{doc.page_content}"
        )

        sources.append({
            "filename": filename,
            "page": page,
            "chunk_id": doc.metadata.get("chunk_id", "unknown"),
            "score": float(score),
            "text": doc.page_content,
        })

    prompt = (
        f"Question: {question}\n\n"
        f"Retrieved document context:\n\n"
        f"{'\n\n'.join(context_parts)}\n\n"
        "Write an answer grounded only in this context. Include inline citations."
    )

    response = get_llm().invoke([
        ("system", SYSTEM_PROMPT),
        ("human", prompt + """

Formatting rules:
- Return clean Markdown, never a Python list or raw object representation.
- For tables, put each record on one row.
- Cite each complete row once, at the end of the row.
- Do not repeat citations after individual cells.
- Keep headings, tables, and explanations properly formatted.
"""),
    ])

    content = response.content

    if isinstance(content, str):
        answer = content

    elif isinstance(content, list):
        answer = "\n".join(
            block if isinstance(block, str)
            else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type") == "text")
        )

    else:
        answer = str(content)

    return {
        "answer": answer,
        "sources": sources,
    }
