"""
Dataset loaders for WeakRAG-Detect.

Normalizes LegalBench-RAG, PubMedQA, and SciQ to a common schema:
{
  "id": str,
  "question": str,
  "context": str,
  "answer": str,
  "label": int,   # 1=hallucinated, 0=faithful, None=unknown
  "domain": str,
  "source": str
}
"""

import json
import logging
import os
import random
from typing import List, Optional, Tuple

from datasets import load_dataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SEEDS_DIR = os.path.join(os.path.dirname(__file__), "seeds")
os.makedirs(SEEDS_DIR, exist_ok=True)


def _normalize_record(
    id_: str,
    question: str,
    context: str,
    answer: str,
    label: Optional[int],
    domain: str,
    source: str,
) -> dict:
    return {
        "id": str(id_),
        "question": str(question).strip(),
        "context": str(context).strip(),
        "answer": str(answer).strip(),
        "label": label,
        "domain": domain,
        "source": source,
    }


def load_legalbench_rag() -> List[dict]:
    """Load LegalBench-RAG and return normalized records (domain='legal').

    Tries several HuggingFace identifiers and falls back to CUAD if all fail.
    LegalBench-RAG has no gold hallucination labels; label is set to None.
    """
    logger.info("Loading LegalBench-RAG …")
    records: List[dict] = []

    hf_candidates = [
        "nguyen-brat/legalbench-rag",
        "rcadene/legalbench",
        "hazyresearch/legalbench",
        "nguyen-brat/legalbench",
    ]

    raw = None
    for hf_id in hf_candidates:
        try:
            raw = load_dataset(hf_id)
            logger.info("Loaded LegalBench-RAG from %s", hf_id)
            break
        except Exception as exc:
            logger.warning("Failed to load %s: %s", hf_id, exc)

    if raw is None:
        logger.info("Falling back to CUAD (real legal contract QA) …")
        try:
            raw = load_dataset("theatticusproject/cuad", verification_mode="no_checks")
            def _drop_pdf_cols(ds):
                from datasets import Pdf
                pdf_cols = [c for c, f in ds.features.items() if isinstance(f, Pdf)]
                if pdf_cols:
                    logger.info("Dropping PDF columns from CUAD: %s", pdf_cols)
                    ds = ds.remove_columns(pdf_cols)
                return ds
            if hasattr(raw, "items"):
                raw = {k: _drop_pdf_cols(v) for k, v in raw.items()}
                from datasets import DatasetDict
                raw = DatasetDict(raw)
            else:
                raw = _drop_pdf_cols(raw)
            logger.info("Loaded CUAD as legal dataset fallback")
        except Exception as exc:
            logger.warning("CUAD fallback failed: %s", exc)

    if raw is None:
        logger.warning(
            "Could not load any legal dataset from HuggingFace. "
            "Returning empty list — synthetic data will be used as smoke test."
        )
        return records

    if hasattr(raw, "items"):
        splits = list(raw.values())
        combined = splits[0]
        for s in splits[1:]:
            combined = combined.concatenate(s) if hasattr(combined, "concatenate") else combined
        raw = combined

    source_map = {
        "cuad": "CUAD",
        "contract_nli": "ContractNLI",
        "contractnli": "ContractNLI",
        "maud": "MAUD",
        "privacyqa": "PrivacyQA",
    }

    for i, row in enumerate(tqdm(raw, desc="LegalBench-RAG")):
        try:
            question = row.get("question") or row.get("query") or row.get("input") or ""
            context = (
                row.get("context")
                or row.get("passage")
                or row.get("document")
                or row.get("text")
                or ""
            )
            answer = row.get("answer") or row.get("output") or row.get("response") or ""
            src_raw = str(row.get("source", row.get("dataset", ""))).lower()
            source = next((v for k, v in source_map.items() if k in src_raw), "LegalBench-RAG")

            records.append(
                _normalize_record(
                    id_=f"legal_{i}",
                    question=question,
                    context=context,
                    answer=answer,
                    label=None,
                    domain="legal",
                    source=source,
                )
            )
        except Exception as exc:
            logger.debug("Skipping row %d: %s", i, exc)

    logger.info("Loaded %d LegalBench-RAG records", len(records))
    return records


def load_pubmedqa() -> List[dict]:
    """Load PubMedQA (pqa_labeled, ~1000 examples) with domain='medical'.

    Label mapping: yes→0 (faithful), no→1, maybe→1 (hallucinated)
    """
    logger.info("Loading PubMedQA …")
    records: List[dict] = []

    try:
        raw = load_dataset("qiaojin/PubMedQA", "pqa_labeled")
    except Exception as exc:
        logger.warning("Failed to load PubMedQA: %s", exc)
        return records

    decision_to_label = {"yes": 0, "no": 1, "maybe": 1}

    split = raw.get("train", raw[list(raw.keys())[0]])
    for i, row in enumerate(tqdm(split, desc="PubMedQA")):
        try:
            question = row.get("question", "")
            context_parts = row.get("context", {})
            if isinstance(context_parts, dict):
                contexts = context_parts.get("contexts", []) or context_parts.get("sentences", [])
                context = " ".join(contexts) if isinstance(contexts, list) else str(context_parts)
            else:
                context = str(context_parts)

            answer = row.get("long_answer", row.get("final_decision", ""))
            decision = str(row.get("final_decision", "maybe")).lower().strip()
            label = decision_to_label.get(decision, 1)

            records.append(
                _normalize_record(
                    id_=f"medical_{i}",
                    question=question,
                    context=context,
                    answer=answer,
                    label=label,
                    domain="medical",
                    source="PubMedQA",
                )
            )
        except Exception as exc:
            logger.debug("Skipping PubMedQA row %d: %s", i, exc)

    logger.info("Loaded %d PubMedQA records", len(records))
    return records


def load_sciq() -> List[dict]:
    """Load SciQ (~13 679 examples) with domain='scientific'.

    Creates two records per question:
      (question, support, correct_answer) → label=0 (faithful)
      (question, support, distractor_1)   → label=1 (hallucinated)
    """
    logger.info("Loading SciQ …")
    records: List[dict] = []

    try:
        raw = load_dataset("allenai/sciq")
    except Exception as exc:
        logger.warning("Failed to load SciQ: %s", exc)
        return records

    idx = 0
    for split_name in ["train", "validation", "test"]:
        split = raw.get(split_name)
        if split is None:
            continue
        for row in tqdm(split, desc=f"SciQ/{split_name}"):
            try:
                question = row.get("question", "")
                support = row.get("support", "")
                correct = row.get("correct_answer", "")
                distractor = row.get("distractor1", row.get("distractor_1", ""))

                if correct:
                    records.append(
                        _normalize_record(
                            id_=f"scientific_{idx}",
                            question=question,
                            context=support,
                            answer=correct,
                            label=0,
                            domain="scientific",
                            source="SciQ",
                        )
                    )
                    idx += 1

                if distractor:
                    records.append(
                        _normalize_record(
                            id_=f"scientific_{idx}",
                            question=question,
                            context=support,
                            answer=distractor,
                            label=1,
                            domain="scientific",
                            source="SciQ",
                        )
                    )
                    idx += 1
            except Exception as exc:
                logger.debug("Skipping SciQ row: %s", exc)

    logger.info("Loaded %d SciQ records", len(records))
    return records


def build_seed_set(
    domain_data: List[dict],
    n_seeds: int = 30,
    strategy: str = "stratified",
    domain: str = "unknown",
) -> Tuple[List[dict], List[dict]]:
    """Select seed examples and return (seeds, remaining_unlabeled)."""
    labeled = [d for d in domain_data if d.get("label") is not None]
    unlabeled = [d for d in domain_data if d.get("label") is None]

    if len(labeled) < n_seeds:
        logger.warning(
            "Only %d labeled examples available; requested %d seeds. "
            "Using all labeled examples as seeds.",
            len(labeled), n_seeds,
        )
        seeds = labeled
        remaining = unlabeled
    elif strategy == "stratified":
        pos = [d for d in labeled if d["label"] == 1]
        neg = [d for d in labeled if d["label"] == 0]
        random.seed(42)
        n_each = n_seeds // 2
        seeds = random.sample(pos, min(n_each, len(pos))) + random.sample(neg, min(n_each, len(neg)))
        if len(seeds) < n_seeds:
            leftover = [d for d in labeled if d not in seeds]
            seeds += random.sample(leftover, min(n_seeds - len(seeds), len(leftover)))
        seeds = seeds[:n_seeds]
        random.shuffle(seeds)
        seed_ids = {d["id"] for d in seeds}
        remaining = [d for d in labeled if d["id"] not in seed_ids] + unlabeled
    else:
        random.seed(42)
        seeds = random.sample(labeled, n_seeds)
        seed_ids = {d["id"] for d in seeds}
        remaining = [d for d in labeled if d["id"] not in seed_ids] + unlabeled

    out_path = os.path.join(SEEDS_DIR, f"{domain}_seeds.json")
    with open(out_path, "w") as f:
        json.dump(seeds, f, indent=2)
    logger.info("Saved %d seeds to %s", len(seeds), out_path)

    return seeds, remaining


def get_train_test_split(
    domain_data: List[dict],
    test_size: int = 200,
    seed: int = 42,
) -> Tuple[List[dict], List[dict]]:
    """Reserve gold-labeled examples for final evaluation.

    Returns (gold_test, unlabeled_pool).
    """
    labeled = [d for d in domain_data if d.get("label") is not None]
    unlabeled = [d for d in domain_data if d.get("label") is None]

    random.seed(seed)
    random.shuffle(labeled)

    gold_test = labeled[:test_size]
    remaining_labeled = labeled[test_size:]
    unlabeled_pool = remaining_labeled + unlabeled

    logger.info(
        "Split: %d gold test | %d unlabeled pool",
        len(gold_test), len(unlabeled_pool),
    )
    return gold_test, unlabeled_pool


if __name__ == "__main__":
    logger.info("=== Smoke test: load_datasets.py ===")

    sciq = load_sciq()
    print(f"SciQ: {len(sciq)} records. First record:")
    print(json.dumps(sciq[0], indent=2))

    gold, pool = get_train_test_split(sciq, test_size=200)
    seeds, remaining = build_seed_set(pool, n_seeds=10, domain="scientific")
    print(f"Gold test: {len(gold)}, Pool: {len(pool)}, Seeds: {len(seeds)}")
