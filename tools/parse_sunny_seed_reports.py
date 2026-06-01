#!/usr/bin/env python
"""Parse Sunny PF seed robustness output into harmed/improved well lists.

This is a read-only diagnostic helper. It consumes the structured robustness
JSON and does not regenerate features, train models, or create submissions.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PRIMARY_WATCHED_WELLS = [
    "1b1eba53",
    "125be846",
    "20402d71",
    "200d233d",
    "059c8f24",
    "028d7b28",
    "173ed841",
    "08fecf00",
    "109d9d70",
    "1beca81d",
    "10be2420",
    "14fee784",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse Sunny PF seed robustness harmed/improved lists.")
    parser.add_argument(
        "--robustness-json",
        type=Path,
        default=Path("docs/SUNNYWU_PF_100W_SEED_ROBUSTNESS_REPORT.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sunny_pf_harm_diagnostic"),
    )
    return parser.parse_args()


def count_well_appearances(movement: dict[str, Any], key: str) -> tuple[Counter[str], dict[str, list[int]]]:
    counts: Counter[str] = Counter()
    seed_map: dict[str, list[int]] = defaultdict(list)
    for seed_text, groups in movement.items():
        seed = int(seed_text)
        for row in groups.get(key, []):
            well = str(row["well"])
            counts[well] += 1
            seed_map[well].append(seed)
    return counts, {well: sorted(seeds) for well, seeds in seed_map.items()}


def ranked_rows(
    counts: Counter[str],
    seed_map: dict[str, list[int]],
    movement: dict[str, Any],
    key: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for well, count in counts.most_common():
        deltas = []
        for seed_text, groups in movement.items():
            for row in groups.get(key, []):
                if str(row["well"]) == well:
                    deltas.append(float(row.get("A3_delta_vs_A0", 0.0)))
        rows.append(
            {
                "well": well,
                "appearance_count": int(count),
                "seeds": seed_map.get(well, []),
                "mean_A3_delta_vs_A0_in_list": sum(deltas) / len(deltas) if deltas else None,
                "primary_watched": well in PRIMARY_WATCHED_WELLS,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    data = json.loads(args.robustness_json.read_text(encoding="utf-8"))
    movement = data.get("top_A3_movement_by_seed", {})
    harmed_counts, harmed_seed_map = count_well_appearances(movement, "harmed")
    improved_counts, improved_seed_map = count_well_appearances(movement, "improved")

    watched_rows = []
    for well in PRIMARY_WATCHED_WELLS:
        watched_rows.append(
            {
                "well": well,
                "harmed_count": int(harmed_counts.get(well, 0)),
                "harmed_seeds": harmed_seed_map.get(well, []),
                "improved_count": int(improved_counts.get(well, 0)),
                "improved_seeds": improved_seed_map.get(well, []),
            }
        )

    output = {
        "source": str(args.robustness_json),
        "primary_watched_wells": PRIMARY_WATCHED_WELLS,
        "per_seed_top_A3_movement": movement,
        "recurring_harmed_wells": ranked_rows(harmed_counts, harmed_seed_map, movement, "harmed"),
        "recurring_improved_wells": ranked_rows(improved_counts, improved_seed_map, movement, "improved"),
        "watched_well_summary": watched_rows,
        "notes": [
            "Counts are based on per-seed top-10 harmed/improved lists in the robustness JSON.",
            "Full per-well seed outputs are not required for this parser.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "harmed_improved_lists.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out_path), "harmed_unique": len(harmed_counts), "improved_unique": len(improved_counts)}, indent=2))


if __name__ == "__main__":
    main()
