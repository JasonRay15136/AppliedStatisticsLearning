"""Run one project stage from any working directory."""
import argparse
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["eda", "history", "cv"])
    stage = parser.parse_args().stage
    scripts = {"eda": "analysis.py", "history": "history.py", "cv": "benchmark.py"}
    runpy.run_path(str(Path(__file__).resolve().parent / "src" / scripts[stage]), run_name="__main__")


if __name__ == "__main__":
    main()

