#!/usr/bin/env python3
"""Stage a sixth equal-duration continuation from fifth-round restarts."""
import argparse
import csv
from pathlib import Path

import prepare_extension as first

ROOT = Path(__file__).resolve().parent


def input_text(run_id, dt, seed, preflight=False):
    text = first.write_input(run_id, dt, seed, preflight=preflight)
    text = text.replace(
        "# Continue the completed relaxation without overwriting its restart or logs.",
        "# Continue from the fifth balanced extension without overwriting prior outputs.")
    text = text.replace(
        "../../../%s/relaxed_final.restart" % run_id,
        "../../extension5_cases/%s/extension5_final.restart" % run_id)
    text = text.replace("dump.extension.lammpstrj", "dump.extension6.lammpstrj")
    text = text.replace("restart.extension.*.bin", "restart.extension6.*.bin")
    text = text.replace("write_data     extension_final.data",
                        "write_data     extension6_final.data")
    text = text.replace("write_restart  extension_final.restart",
                        "write_restart  extension6_final.restart")
    text = text.replace("write_restart  extension_preflight.restart",
                        "write_restart  extension6_preflight.restart")
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dt", type=int, choices=(10, 20), default=10)
    args = parser.parse_args()
    cases = ROOT / "extension6_cases"
    if cases.exists():
        raise SystemExit("Refusing to replace staged outputs: %s" % cases)
    manifest_path = ROOT / "extension_case_table.csv"
    with manifest_path.open(newline="") as f:
        manifest = list(csv.DictReader(f))
    if len(manifest) != 51:
        raise SystemExit("Expected 51 replicas; found %d" % len(manifest))
    cases.mkdir()
    case_ids = []
    for index, row in enumerate(manifest):
        run_id = row["run_id"]
        dest = cases / run_id
        dest.mkdir()
        (dest / "in.extension6").write_text(
            input_text(run_id, args.dt, 7310000 + index))
        case_ids.append(run_id)
    first_case = cases / "cg4_shear_linear_r01"
    (first_case / "in.extension6_preflight").write_text(
        input_text("cg4_shear_linear_r01", args.dt, 7399000, preflight=True))
    (ROOT / "extension6_case_dirs.txt").write_text("\n".join(case_ids) + "\n")
    (ROOT / "logs").mkdir(exist_ok=True)
    print("Staged a sixth equal-duration continuation for %d replicas at dt=%d fs." %
          (len(case_ids), args.dt))


if __name__ == "__main__":
    main()
