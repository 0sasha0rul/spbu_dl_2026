"""Reproduce the final two-stage U-Net training and submission in one command."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    source = Path(__file__).resolve().parent
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data).resolve()
    common = ["--data", str(data), "--init", "imagenet", "--size", "320", "--batch-size", "8",
              "--seed", "42", "--workers", str(args.workers), "--device", args.device]

    def call(script, options):
        subprocess.run([sys.executable, str(source / script), *options], check=True)

    first, balanced = out / "initial", out / "balanced"
    call("run.py", ["train", *common, "--out", str(first), "--epochs", "24", "--stop-after", "5"])
    call("run.py", ["train", *common, "--out", str(balanced), "--epochs", "16", "--lr", "0.0005",
                    "--class-balance", "--stop-after", "11", "--warm-start", str(first / "best.pt")])
    call("run.py", ["predict", "--test-dir", str(data / "test"), "--checkpoint", str(balanced / "best.pt"),
                    "--out", str(out / "submission.csv"), "--device", args.device])
    call("run.py", ["validate", "--test-dir", str(data / "test"), "--submission", str(out / "submission.csv")])


if __name__ == "__main__":
    main()
