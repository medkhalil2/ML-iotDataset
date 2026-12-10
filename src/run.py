"""Run the pipeline in order and stop at the first failure.

  python src/run.py            # everything (about 1.5 h; finished tuning in train.py is skipped)
  python src/run.py train      # only some files: prepare, train, evaluate, analysis, report
Each file can also be run on its own, e.g. `python src/train.py tune`.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["prepare", "train", "evaluate", "analysis", "report"]

for name in sys.argv[1:] or FILES:
    t = time.time()
    print(f"== {name}", flush=True)
    if subprocess.call([sys.executable, str(HERE / f"{name}.py")], cwd=HERE.parent) != 0:
        sys.exit(f"{name} failed")
    print(f"   {name} done in {time.time() - t:.0f}s", flush=True)
