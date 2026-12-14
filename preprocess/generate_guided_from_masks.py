"""Entry point for generating guided / OGSV images from foreground masks.

This wrapper keeps the public preprocessing command under ``preprocess/``
while reusing the implementation in ``features/generate_guided_from_masks.py``.
"""

from pathlib import Path
import runpy


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "features" / "generate_guided_from_masks.py"
    runpy.run_path(str(script), run_name="__main__")
