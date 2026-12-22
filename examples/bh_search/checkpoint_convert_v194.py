#!/usr/bin/env python3
"""Derive act_sims_checkpoint_v190.jsonl from act_sims_power_checkpoint.jsonl.

v194 checkpoint verifiable package (2026-12-22). The shared v190 checkpoint
is a derived file: 8 columns extracted from the original power checkpoint,
rows sorted by sim_id ascending (original is in processing-completion
order). No values are changed.

Usage:
  python checkpoint_convert_v194.py [input.jsonl] [output.jsonl]
Defaults: act_sims_power_checkpoint.jsonl -> act_sims_checkpoint_v190.jsonl
(in this script's directory). Regenerating with defaults must reproduce
sha256 46f9361c21550dd9ff353d5bb642f7f264870a310218630cf12f83aa03c092e4.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def derive(row):
    cond = row["conditions"]
    return {
        "sim_id": row["sim_id"],
        "sha256": row["sha256"],
        "bytes": row["bytes"],
        "A0_current": cond["A0"]["current"]["A"],
        "A1_current": cond["A1"]["current"]["A"],
        "A2p8_current": cond["A2p8"]["current"]["A"],
        "A0_separated": cond["A0"]["separated"]["A"],
        "d0_x1e4": cond["A0"]["d_x1e4"],
    }


def main():
    inp = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "act_sims_power_checkpoint.jsonl"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "act_sims_checkpoint_v190.jsonl"
    rows = [json.loads(line) for line in inp.read_text().splitlines() if line.strip()]
    derived = [derive(r) for r in sorted(rows, key=lambda r: r["sim_id"])]
    assert [d["sim_id"] for d in derived] == list(range(1, len(derived) + 1))
    out.write_text("".join(json.dumps(d) + "\n" for d in derived))
    print(f"{inp} ({len(rows)} rows) -> {out} ({len(derived)} rows)")


if __name__ == "__main__":
    main()
