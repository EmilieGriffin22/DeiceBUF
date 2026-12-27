import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable # Script in env

STEPS = 1_000_000

# (preset, mode, seed)
TRAIN_RUNS = [
    ("simple", "gate", 0),
    ("simple", "pad", 0),
    ("storms", "gate", 0),
    ("storms", "gate", 1),
    ("storms", "gate", 2),
    ("storms", "pad",  0),
    ("storms", "pad",  1),
    ("storms", "pad",  2),
    ("full", "gate", 0),
    ("full", "gate", 1),
    ("full", "gate", 2),
    ("full", "pad", 0),
    ("full", "pad", 1),
    ("full", "pad", 2)
]

STOP_ON_FAILURE = False
def main():
    print(f"Using interpreter: {PYTHON}")
    failed = []

    for i, (preset, mode, seed) in enumerate(TRAIN_RUNS, start=1):
        cmd = [
            PYTHON, "-u", "train_mappo.py",
            "--preset", preset,
            "--mode", mode,
            "--seed", str(seed),
            "--steps", str(STEPS),
        ]
        label = f"preset={preset} mode={mode} seed={seed}"
        print(f"\n=== [{i}/{len(TRAIN_RUNS)}] {label} ===", flush=True)

        start = time.time()
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        minutes = (time.time() - start) / 60

        if result.returncode == 0:
            print(f"=== done: {label} ({minutes:.1f} min) ===", flush=True)
        else:
            print(f"=== FAILED (exit {result.returncode}): {label} ===", flush=True)
            failed.append(label)
            if STOP_ON_FAILURE:
                break

    print("\nAll runs finished.")
    if failed:
        print("Failed runs:")
        for label in failed:
            print(f"  - {label}")
        sys.exit(1)


if __name__ == "__main__":
    main()