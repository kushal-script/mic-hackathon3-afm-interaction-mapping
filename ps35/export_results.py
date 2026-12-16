"""Export the cached results into readable files under results/.

Usage: python -I ps35/export_results.py

Reads data/derived (never writes there) and writes:
  results/benchmark/runs.csv                 one row per cached benchmark run made with the present code
  results/benchmark/summary.json             standard suite summary
  results/benchmark/robustness_summary.json  robustness sweep summary
  results/decomposition/*.json               apex decomposition on the real volume, the 163 s run and the twins
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data/derived/benchmark"
DECOMPOSITION = ROOT / "data/derived/decomposition"
OUT = ROOT / "results"
sys.path.insert(0, str(ROOT / "ps35"))

import benchmark as bm  # noqa: E402

FIRST = ["case", "policy", "method", "settings", "seed", "time_s", "settle_s", "free_jump_time_s", "n_calls",
         "n_positions", "compute_s", "calibrated_q", "calibrated_tau_s"]


def flat(prefix, block):
    return {f"{prefix}_{k}": v for k, v in block.items() if isinstance(v, (int, float, str, bool)) or v is None}


def runs():
    rows = []
    for path in sorted(CACHE.glob("*.json")):
        if path.name.endswith("summary.json") or path.name.startswith("._"):
            continue
        record = json.loads(path.read_text())
        if record.get("case") not in bm.CASES or bm.run_key(record["case"], (record["policy"], record["settings"]), record["seed"]) != path.stem:
            continue
        row = {k: record.get(k) for k in FIRST}
        row["settings"] = " ".join(f"{k}={v}" for k, v in sorted(record["settings"].items()))
        for block in ("df", "energy", "truth", "drift"):
            if isinstance(record.get(block), dict):
                row.update(flat(block, record[block]))
        row["run_key"] = path.stem
        rows.append(row)
    rows.sort(key=lambda r: (r["case"], r["policy"], r["settings"], r["seed"]))
    columns = list(dict.fromkeys(k for row in rows for k in row))
    target = OUT / "benchmark/runs.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), len(columns)


def copy_json(source, target):
    text = source.read_text().replace(str(ROOT) + "/", "")
    json.loads(text)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def main():
    n, k = runs()
    for name in ("summary.json", "robustness_summary.json"):
        copy_json(CACHE / name, OUT / "benchmark" / name)
    for name in ("real.json", "real_fast_163s.json", "twins.json"):
        copy_json(DECOMPOSITION / name, OUT / "decomposition" / name)
    print(f"results/benchmark/runs.csv: {n} runs, {k} columns; summaries and decomposition results copied")


if __name__ == "__main__":
    main()
