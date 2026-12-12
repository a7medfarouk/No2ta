"""Checkpoint averaging: average the weights of the last few training snapshots.

During training (train.py --save-every N --keep K) a weights-only copy is saved
every N steps in OUT/snapshots/, keeping only the newest K. Averaging the last
few gives one model that is usually a little better and steadier than any
single one of them.

    python -m no2ta.average --run D:/no2ta_runs/tf_big --last 4
    -> D:/no2ta_runs/tf_big/avg4.pt   (use it like best.pt: predict --model .../avg4.pt)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

SNAPSHOTS = "snapshots"


def snapshot_paths(run: Path) -> list[Path]:
    """The run's snapshots, oldest first (names hold the step with leading zeros)."""
    return sorted((Path(run) / SNAPSHOTS).glob("step_*.pt"))


def save_snapshot(checkpoint: dict, run: Path, step: int, keep: int) -> Path:
    """Save one snapshot and delete the oldest ones beyond `keep`."""
    folder = Path(run) / SNAPSHOTS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"step_{step:07d}.pt"
    torch.save(checkpoint, path)
    for old in snapshot_paths(run)[:-keep]:
        old.unlink()
    return path


def average(paths: list[Path]) -> dict:
    """One checkpoint whose weights are the mean of the given checkpoints' weights."""
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    result = dict(ckpts[-1])        # vocabularies, config, ... from the newest
    state = {}
    for name, value in ckpts[-1]["model"].items():
        if value.is_floating_point():
            state[name] = sum(c["model"][name].float() for c in ckpts) / len(ckpts)
        else:
            state[name] = value
    result["model"] = state
    result["averaged"] = [p.name for p in paths]
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Average the last K snapshots of a training run.")
    ap.add_argument("--run", type=Path, required=True, help="the run's --out folder")
    ap.add_argument("--last", type=int, default=4, help="how many of the newest snapshots to average")
    ap.add_argument("--out", type=Path, help="where to save (default: RUN/avgK.pt)")
    args = ap.parse_args()
    paths = snapshot_paths(args.run)[-args.last:]
    if len(paths) < args.last:
        raise SystemExit(f"only {len(paths)} snapshots in {args.run / SNAPSHOTS}, asked for {args.last}")
    out = args.out or args.run / f"avg{args.last}.pt"
    torch.save(average(paths), out)
    print(f"averaged {', '.join(p.name for p in paths)} -> {out}")


if __name__ == "__main__":
    main()
