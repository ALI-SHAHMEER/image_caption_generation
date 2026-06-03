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
