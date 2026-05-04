#!/usr/bin/env python3
"""
Pre-downloads all ML models to $PRISM_HOME/models/
Run once during install. Models are then loaded from disk (no internet needed).

Usage:
    python scripts/download_models.py
    PRISM_HOME=/opt/prism python scripts/download_models.py
"""

import os
from pathlib import Path
import sys


MODELS_DIR = Path(os.getenv("PRISM_HOME", ".")) / "models"
SENTINEL = MODELS_DIR / ".models_downloaded"

MODELS_TO_DOWNLOAD = [
    {
        "type": "sentence_transformer",
        "name": "BAAI/bge-large-en-v1.5",
        "purpose": "Dense embeddings",
        "size_gb": 1.3,
    },
    {
        "type": "cross_encoder",
        "name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "purpose": "Reranking",
        "size_gb": 0.09,
    },
]


def download_all() -> None:
    if SENTINEL.exists():
        print(f"Models already downloaded. Delete {SENTINEL} to re-download.")
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    total = len(MODELS_TO_DOWNLOAD)
    for idx, model in enumerate(MODELS_TO_DOWNLOAD, start=1):
        print(
            f"[{idx}/{total}] Downloading {model['name']} "
            f"({model['size_gb']} GB) — {model['purpose']}"
        )

        try:
            if model["type"] == "sentence_transformer":
                from sentence_transformers import SentenceTransformer

                SentenceTransformer(
                    model["name"],
                    cache_folder=str(MODELS_DIR),
                )

            elif model["type"] == "cross_encoder":
                from sentence_transformers import CrossEncoder

                # Redirect HuggingFace cache to our models dir
                os.environ["HF_HOME"] = str(MODELS_DIR)
                os.environ["TRANSFORMERS_CACHE"] = str(MODELS_DIR)
                CrossEncoder(model["name"], max_length=512)

            else:
                print(f"  ⚠ Unknown model type: {model['type']} — skipping")
                continue

            print(f"  ✓ {model['name']}")

        except ImportError as exc:
            print(
                f"  ✗ Could not import required library: {exc}\n"
                "    Make sure the venv is activated and dependencies are installed."
            )
            sys.exit(1)
        except Exception as exc:  # noqa: BLE001
            print(f"  ✗ Failed to download {model['name']}: {exc}")
            sys.exit(1)

    SENTINEL.touch()
    print(f"\n✓ All models downloaded to {MODELS_DIR}")
    print("  The .models_downloaded sentinel file has been created.")
    print("  Services will load models from disk at runtime — no internet required.")


if __name__ == "__main__":
    download_all()
