import argparse
import subprocess
import sys

from utils import ROOT


def run(command):
    print("\n>>>", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--with-tuning", action="store_true")
    args = parser.parse_args()

    python = sys.executable
    if not args.skip_preprocess:
        run([python, "src/preprocess.py"])
    run([python, "src/train_baseline.py"])
    if args.with_tuning:
        run([python, "src/tune_deep.py"])
    run([python, "src/train_deep.py", "--model", "textcnn", "--exp-name", "textcnn"])
    run([python, "src/train_deep.py", "--model", "bilstm", "--exp-name", "bilstm"])
    run([python, "src/evaluate.py"])
    run([python, "src/make_figures.py"])


if __name__ == "__main__":
    main()
