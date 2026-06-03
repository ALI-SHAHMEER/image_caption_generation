import csv
import json
import logging
import math
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class CaptionResult:
    text: str
    score: float
    strategy: str
    refined_text: Optional[str] = None


def _jaccard(a: str, b: str) -> float:
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a and not set_b:
        return 1.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union > 0 else 0.0


def _is_duplicate(text: str, existing: list[str], threshold: float) -> bool:
    text_lower = text.lower().strip()
    for ex in existing:
        if text_lower == ex.lower().strip():
            return True
        if _jaccard(text, ex) > threshold:
            return True
    return False


def deduplicate(
    captions: list[CaptionResult], threshold: float = 0.85
) -> list[CaptionResult]:
    unique: list[CaptionResult] = []
    seen_texts: list[str] = []
    for cap in captions:
        if not _is_duplicate(cap.text, seen_texts, threshold):
            unique.append(cap)
            seen_texts.append(cap.text)
    return unique


def rank_captions(captions: list[CaptionResult]) -> list[CaptionResult]:
    return sorted(captions, key=lambda c: c.score, reverse=True)


def export_captions(
    captions: list[CaptionResult], fmt: str, output_dir: Path
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if fmt == "txt":
        path = output_dir / f"captions_{timestamp}.txt"
        with open(path, "w") as f:
            for i, cap in enumerate(captions, 1):
                text = cap.refined_text or cap.text
                f.write(f"Caption {i}: {text}\n")

    elif fmt == "csv":
        path = output_dir / f"captions_{timestamp}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["strategy", "score", "text", "refined_text"]
            )
            writer.writeheader()
            writer.writerows([asdict(c) for c in captions])

    elif fmt == "json":
        path = output_dir / f"captions_{timestamp}.json"
        with open(path, "w") as f:
            json.dump([asdict(c) for c in captions], f, indent=2)

    else:
        raise ValueError(f"Unknown export format: '{fmt}'. Use txt, csv, or json.")

    logger.info(f"Captions exported to {path}")
    return path


def _ensure_nltk_data() -> None:
    import nltk
    for resource, path in [
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


def _cider_score(hypotheses: list[str], reference: str) -> float:
    import numpy as np

    all_docs = hypotheses + [reference]
    vocab = list({w for doc in all_docs for w in doc.lower().split()})
    if not vocab:
        return 0.0

    word_index = {w: i for i, w in enumerate(vocab)}
    n = len(all_docs)

    def tf_idf(doc: str):
        tokens = doc.lower().split()
        vec = np.zeros(len(vocab))
        for t in tokens:
            if t in word_index:
                vec[word_index[t]] += 1
        total = vec.sum()
        if total > 0:
            vec /= total
        for w, i in word_index.items():
            df = sum(1 for d in all_docs if w in d.lower().split())
            vec[i] *= math.log(n / (1 + df))
        return vec

    ref_vec = tf_idf(reference)
    hyp_vecs = [tf_idf(h) for h in hypotheses]

    def cosine(a, b):
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom > 0 else 0.0

    sims = [cosine(v, ref_vec) for v in hyp_vecs]
    return sum(sims) / len(sims) if sims else 0.0


def compute_metrics(hypotheses: list[str], reference: str) -> dict[str, float]:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer as rs

    if not hypotheses:
        return {"bleu4": 0.0, "rouge_l": 0.0, "meteor": 0.0, "cider": 0.0}

    _ensure_nltk_data()

    ref_tokens = reference.lower().split()
    smoother = SmoothingFunction().method1

    bleu_scores = [
        sentence_bleu([ref_tokens], h.lower().split(), smoothing_function=smoother)
        for h in hypotheses
    ]
    bleu4 = sum(bleu_scores) / len(bleu_scores)

    scorer = rs.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [scorer.score(reference, h)["rougeL"].fmeasure for h in hypotheses]
    rouge_l = sum(rouge_scores) / len(rouge_scores)

    meteor_scores = [
        meteor_score([ref_tokens], h.lower().split()) for h in hypotheses
    ]
    meteor = sum(meteor_scores) / len(meteor_scores)

    cider = _cider_score(hypotheses, reference)

    return {
        "bleu4": round(bleu4, 4),
        "rouge_l": round(rouge_l, 4),
        "meteor": round(meteor, 4),
        "cider": round(cider, 4),
    }
