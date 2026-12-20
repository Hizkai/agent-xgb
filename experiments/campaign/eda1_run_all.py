"""Run all EDA_1 scripts in order (train-label EDA only; test/oot unlabeled)."""

from __future__ import annotations

from . import eda1_hosts, eda1_labels, eda1_paths, eda1_scan, eda1_temporal


def main() -> None:
    for mod in (eda1_labels, eda1_paths, eda1_hosts, eda1_temporal, eda1_scan):
        print(f"\n=== {mod.__name__} ===")
        mod.main()


if __name__ == "__main__":
    main()
