"""Reproduce the rounds of the research on scale regularization (#92) and save their results as JSON.

Usage: ``poetry run python research/run_rounds.py <round> [<scenario> <scale>]``. Without a scenario the whole
round is run in one process; with one, only that scenario at that scale, written to
``results/round<round>/<scenario>_<scale>.json``. The notebook reads every JSON file of a round.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

import em92  # noqa: E402

ROUNDS = {
    "1": dict(n_samples=10, n_starts=10, scenario_list=em92.scenarios, variant_list=em92.all_variants,
              runs=[(s.name, 1.0) for s in em92.scenarios()] + [("S2", 1e-5), ("S2k3", 1e-5), ("S4", 1e-5)]),
    "2": dict(n_samples=30, n_starts=20, scenario_list=em92.scenarios_round2, variant_list=em92.variants_round2,
              runs=[(s.name, 1.0) for s in em92.scenarios_round2()] + [("S2k3-25", 1e-5), ("S4k3", 1e-5)]),
    "3": dict(n_samples=30, n_starts=20, scenario_list=em92.scenarios_round2, variant_list=em92.variants_round3,
              runs=[(name, 1.0) for name in ("S4", "S4k3", "S2k3-25", "S2k3-50", "S3k3")]),
    "final": dict(n_samples=30, n_starts=20, scenario_list=em92.scenarios_final, variant_list=em92.variants_final,
                  runs=[(s.name, 1.0) for s in em92.scenarios_final()] + [("atom25-k3", 1e-5), ("narrow-k3", 1e-5)]),
}


def run(round_name: str, scenario: str, scale: float) -> None:
    config = ROUNDS[round_name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = em92.run_round(
            config["n_samples"], config["n_starts"], scale=scale, only=(scenario,),
            scenario_list=config["scenario_list"], variant_list=config["variant_list"],
        )
    folder = round_name if round_name == "final" else f"round{round_name}"
    out = Path(__file__).parent / "results" / folder / f"{scenario}_{scale:g}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(em92.to_records(results, scale)))
    print("written", out)


if __name__ == "__main__":
    round_name = sys.argv[1]
    if len(sys.argv) > 2:
        run(round_name, sys.argv[2], float(sys.argv[3]))
    else:
        for scenario, scale in ROUNDS[round_name]["runs"]:
            run(round_name, scenario, scale)
