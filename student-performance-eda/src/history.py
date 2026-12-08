"""Replay the original learning scripts against the project's Portuguese course data."""
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
DAYS = (31, 34, 35, 36, 37, 38, 39, 40, 42, 43, 44, 45, 46, 47, 49)


def main():
    archive = PROJECT.parent / "Python学习实践"
    results = PROJECT / "results" / "history"
    results.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    for day in DAYS:
        script, = archive.glob(f"Day {day} *.py")
        output = subprocess.check_output(
            [sys.executable, str(script)], cwd=PROJECT / "data", env=env
        )
        (results / f"day{day}.txt").write_bytes(output)
        print(f"Day {day} completed", flush=True)


if __name__ == "__main__":
    main()

