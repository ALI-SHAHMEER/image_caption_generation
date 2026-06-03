import argparse
import logging
import sys
from pathlib import Path

import config


def _setup_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def main() -> None:
    _setup_logging()

    parser = argparse.ArgumentParser(
        description="Generate captions for an image using BLIP-base."
    )
    parser.add_argument("image", type=Path, help="Path to image (JPG, PNG, WEBP)")
    parser.add_argument(
        "--count", type=int, default=config.DEFAULT_CAPTION_COUNT,
        help=f"Number of captions (default: {config.DEFAULT_CAPTION_COUNT})"
    )
    parser.add_argument(
        "--refine", action="store_true",
        help="Refine captions with Gemini Flash (requires GEMINI_API_KEY)"
    )
    parser.add_argument(
        "--export", choices=["txt", "csv", "json"],
        help="Save captions to outputs/ in this format"
    )
    parser.add_argument(
        "--evaluate", type=Path, metavar="REF",
        help="Path to a text file containing a reference caption for scoring"
    )
    args = parser.parse_args()

    try:
        from caption_generator import CaptionGenerator
        from refinement import refine_captions
        from utils import export_captions

        generator = CaptionGenerator()
        captions = generator.generate(args.image, n=args.count)

        if args.refine:
            captions = refine_captions(captions)

        for i, cap in enumerate(captions, 1):
            text = cap.refined_text or cap.text
            print(f"Caption {i}: {text}")

        if args.export:
            path = export_captions(captions, args.export, config.OUTPUTS_DIR)
            print(f"\nExported to: {path}", file=sys.stderr)

        if args.evaluate:
            from utils import compute_metrics
            reference = args.evaluate.read_text().strip()
            scores = compute_metrics([c.text for c in captions], reference)
            print("\nEvaluation:", file=sys.stderr)
            for name, value in scores.items():
                print(f"  {name.upper():8s} {value:.4f}", file=sys.stderr)

    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        logging.getLogger(__name__).debug("Unhandled error", exc_info=True)
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
