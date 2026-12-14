"""Entry point for extracting OGSV and GPV OpenCLIP visual features.

This wrapper keeps the public preprocessing command under ``preprocess/``
while reusing the implementation in ``features/extract_features.py``.
"""

from pathlib import Path
import runpy


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "features" / "extract_features.py"
    runpy.run_path(str(script), run_name="__main__")
