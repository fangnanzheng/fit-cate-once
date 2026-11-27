"""Run the four paper experiments and write their result tables."""

import argparse
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = (
    ("simulated_experiments", "simulated"),
    ("consistency_experiments", "consistency"),
    ("real_experiments", "real"),
    ("design_experiments", "designs"),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="Base results directory")
    parser.add_argument("--jobs", type=int, help="Workers for simulations (default 8, or 1 for a dry run)")
    parser.add_argument("--dry-run", action="store_true", help="Run small experiments under OUTPUT/dry_run")
    args = parser.parse_args(argv)

    output_dir = args.output.resolve()
    started = time.perf_counter()
    for index, (module, folder) in enumerate(EXPERIMENTS, start=1):
        command = [sys.executable, "-m", f"runners.{module}", "--output", str(output_dir / folder)]
        if args.dry_run:
            command.append("--dry-run")
        if args.jobs is not None and folder != "real":
            command.extend(["--jobs", str(args.jobs)])
        print(f"[{index}/{len(EXPERIMENTS)}] Running {module}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)

    destination = output_dir / "dry_run" if args.dry_run else output_dir
    print(f"Wrote results to {destination} in {(time.perf_counter() - started) / 60:.2f} minutes")


if __name__ == "__main__":
    main()
