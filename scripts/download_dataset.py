from __future__ import annotations

import argparse
from pathlib import Path


RADIOML_HINTS = {
    "radioml2016": "RML2016.10a_dict.pkl",
    "radioml2018": "GOLD_XYZ_OSC.0001_1024.hdf5",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dataset helper for Week 1 AMC pipeline")
    p.add_argument("--dataset-format", choices=["radioml2016", "radioml2018"], required=True)
    p.add_argument("--target-dir", default="data/raw")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    target = Path(args.target_dir)
    target.mkdir(parents=True, exist_ok=True)

    print("Automatic public download links for RadioML can change over time.")
    print(f"Expected file for {args.dataset_format}: {RADIOML_HINTS[args.dataset_format]}")
    print(f"Place the file under: {target.resolve()}")
    print("After placing the file, run visualization and training scripts from README.")


if __name__ == "__main__":
    main()

