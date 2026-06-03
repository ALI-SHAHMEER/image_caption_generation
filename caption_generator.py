import logging
from typing import Optional
from PIL import Image

import config
from preprocessing import load_image
from utils import CaptionResult, deduplicate, rank_captions

logger = logging.getLogger(__name__)


class CaptionGenerator:
    def __init__(self):
        self._processor = None
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from transformers import BlipProcessor, BlipForConditionalGeneration
        logger.info(f"Loading {config.MODEL_ID} ...")
        self._processor = BlipProcessor.from_pretrained(
            config.MODEL_ID, cache_dir=config.MODEL_CACHE_DIR
        )
        self._model = BlipForConditionalGeneration.from_pretrained(
            config.MODEL_ID, cache_dir=config.MODEL_CACHE_DIR
        )
        self._model.eval()
        logger.info("Model ready.")

    def generate(
        self,
        source,
        n: int = config.DEFAULT_CAPTION_COUNT,
        temperature: float = config.TEMPERATURE_PARAMS["temperature"],
        top_k: int = config.TOPK_SAMPLING_PARAMS["top_k"],
        top_p: float = config.TOPP_SAMPLING_PARAMS["top_p"],
        enabled_strategies: Optional[list[str]] = None,
    ) -> list[CaptionResult]:
        self._load_model()

        image = source if isinstance(source, Image.Image) else load_image(source)
        inputs = self._processor(image, return_tensors="pt")
        strategies = enabled_strategies or [
            "beam", "diverse_beam", "topk", "topp", "temperature"
        ]

        all_caps: list[CaptionResult] = []
        if "beam" in strategies:
            all_caps.extend(self._run_beam(inputs))
        if "diverse_beam" in strategies:
            all_caps.extend(self._run_diverse_beam(inputs))
        if "topk" in strategies:
            all_caps.extend(self._run_topk(inputs, top_k))
        if "topp" in strategies:
            all_caps.extend(self._run_topp(inputs, top_p))
        if "temperature" in strategies:
            all_caps.extend(self._run_temperature(inputs, temperature))

        unique = deduplicate(all_caps, config.JACCARD_THRESHOLD)
        ranked = rank_captions(unique)

        retry_temp = temperature
        for attempt in range(config.MAX_RETRY_COUNT):
            if len(ranked) >= n:
                break
            if "temperature" not in strategies:
                logger.warning(
                    f"Only {len(ranked)} unique captions; temperature not enabled, "
                    "skipping retry."
                )
                break
            retry_temp += config.RETRY_TEMP_INCREMENT
            logger.warning(
                f"Only {len(ranked)} unique captions; retry {attempt + 1} "
                f"with temperature={retry_temp:.1f}"
            )
            extra = self._run_temperature(inputs, retry_temp)
            unique = deduplicate(ranked + extra, config.JACCARD_THRESHOLD)
            ranked = rank_captions(unique)

        if len(ranked) < n:
            logger.warning(
                f"Returning {len(ranked)} unique captions (requested {n})."
            )

        return ranked[:n]

    def _run_beam(self, inputs) -> list[CaptionResult]:
        import torch
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                num_beams=config.BEAM_SEARCH_PARAMS["num_beams"],
                max_new_tokens=config.BEAM_SEARCH_PARAMS["max_new_tokens"],
                return_dict_in_generate=True,
                output_scores=True,
            )
        text = self._processor.decode(out.sequences[0], skip_special_tokens=True)
        score = (
            float(out.sequences_scores[0])
            if hasattr(out, "sequences_scores") and out.sequences_scores is not None
            else 0.0
        )
        return [CaptionResult(text=text, score=score, strategy="beam_search")]

    def _run_diverse_beam(self, inputs) -> list[CaptionResult]:
        import torch
        # Use multi-sequence beam search (num_return_sequences > 1) instead of
        # group beam search, which requires trust_remote_code in newer transformers.
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                num_beams=6,
                num_return_sequences=6,
                max_new_tokens=config.DIVERSE_BEAM_PARAMS["max_new_tokens"],
                return_dict_in_generate=True,
                output_scores=True,
            )
        seq_scores = (
            out.sequences_scores.tolist()
            if hasattr(out, "sequences_scores") and out.sequences_scores is not None
            else [0.0] * len(out.sequences)
        )
        return [
            CaptionResult(
                text=self._processor.decode(seq, skip_special_tokens=True),
                score=float(sc),
                strategy="diverse_beam",
            )
            for seq, sc in zip(out.sequences, seq_scores)
        ]

    def _run_topk(self, inputs, top_k: int) -> list[CaptionResult]:
        import torch
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                top_k=top_k,
                do_sample=True,
                max_new_tokens=config.TOPK_SAMPLING_PARAMS["max_new_tokens"],
            )
        text = self._processor.decode(out[0], skip_special_tokens=True)
        return [CaptionResult(text=text, score=-5.0, strategy="topk_sampling")]

    def _run_topp(self, inputs, top_p: float) -> list[CaptionResult]:
        import torch
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                top_p=top_p,
                do_sample=True,
                max_new_tokens=config.TOPP_SAMPLING_PARAMS["max_new_tokens"],
            )
        text = self._processor.decode(out[0], skip_special_tokens=True)
        return [CaptionResult(text=text, score=-5.0, strategy="topp_sampling")]

    def _run_temperature(self, inputs, temperature: float) -> list[CaptionResult]:
        import torch
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                temperature=temperature,
                do_sample=True,
                max_new_tokens=config.TEMPERATURE_PARAMS["max_new_tokens"],
            )
        text = self._processor.decode(out[0], skip_special_tokens=True)
        return [CaptionResult(text=text, score=-5.0, strategy="temperature_sampling")]
