"""Post-read helper: recompute D1 track (no oot read) and refresh freeze report.

Used only if the main read2 script's D1 block needed a bug fix after the
ledgered oot read (D1 is train-only, so recomputing it does not touch oot).
"""
from __future__ import annotations

import json
from pathlib import Path

from experiments.campaign import c4_baseline_freeze as FZ

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results" / "campaign_v2_baseline_freeze.json"


def main():
    bf = json.loads(RESULTS.read_text())
    prep = FZ._prepare_discovery()
    FZ.SKIP_B3_D1 = True
    d1_res = FZ.run_d1_track(prep, bf["b2c_tuned_params"])
    bf["D1"] = d1_res
    strongest = bf["strongest_baseline"]
    main_cut = next(iter(d1_res))
    d1_comp = {}
    for cand in FZ.CANDIDATES:
        if cand in d1_res[main_cut]["models"] and strongest in d1_res[main_cut]["models"]:
            d1_comp[f"{cand} - {strongest}"] = {
                "cand_auc": d1_res[main_cut]["models"][cand]["roc_auc"],
                "baseline_auc": d1_res[main_cut]["models"][strongest]["roc_auc"],
                "delta": d1_res[main_cut]["models"][cand]["roc_auc"] - d1_res[main_cut]["models"][strongest]["roc_auc"],
            }
    bf["D1_paired_deltas"] = d1_comp
    RESULTS.write_text(json.dumps(bf, indent=2, default=FZ._j))
    FZ.write_report(bf)
    print("D1 recomputed and report refreshed ->", RESULTS)


if __name__ == "__main__":
    main()
