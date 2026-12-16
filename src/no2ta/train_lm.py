"""Train the Arabic letter language model (models/char_lm.py) for shallow fusion.

Reads only the Arabic side of training slices (default: slices 1-3); dev pieces
measure it (dev loss and perplexity on their Arabic side). No label smoothing:
fusion needs honest probabilities. One pass over the data; the learning rate
warms up, then follows a cosine down to 10% by the end.

    uv run python -m no2ta.train_lm --out C:/no2ta_runs/charlm
    uv run python -m no2ta.train_lm --out C:/no2ta_runs/charlm --resume      # after a stop

Saves OUT/last.pt (to resume), OUT/lm.pt (weights for fusion, newest) and
OUT/best.pt (lowest dev loss), and a log.csv.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from no2ta.data import TextEncoder
from no2ta.models.char_lm import CharLM
from no2ta.train import PIECES, char_vocabs
from no2ta.vocab import BOS, EOS, PAD


def read_arabic(paths: list[Path], vocab, limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """All Arabic sides as one uint8 array of letter IDs plus start offsets (compact for millions of pieces)."""
    enc = TextEncoder(vocab)
    parts, lengths = [], []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                cols = line.rstrip("\n").split("\t")
                if len(cols) != 2 or not cols[1]:
                    continue
                ids = enc(cols[1]).astype(np.uint8)
                parts.append(ids)
                lengths.append(len(ids))
                if limit and len(lengths) >= limit:
                    break
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    return np.concatenate(parts), offsets


def make_batches(offsets: np.ndarray, max_tokens: int, seed: int) -> list[np.ndarray]:
    """Piece indices per batch: similar lengths together (within random chunks), batch order shuffled."""
    lengths = np.diff(offsets) + 1                       # + <s> / </s>
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    batches = []
    for start in range(0, len(order), 50_000):
        part = order[start:start + 50_000]
        part = part[np.argsort(lengths[part], kind="stable")]
        batch, longest = [], 0
        for i in part.tolist():
            if batch and max(longest, lengths[i]) * (len(batch) + 1) > max_tokens:
                batches.append(np.array(batch))
                batch, longest = [], 0
            batch.append(i)
            longest = max(longest, int(lengths[i]))
        if batch:
            batches.append(np.array(batch))
    rng.shuffle(batches)
    return batches


def collate(data: np.ndarray, offsets: np.ndarray, idx: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
    """inputs = <s> + letters, targets = letters + </s>, padded with PAD."""
    seqs = [data[offsets[i]:offsets[i + 1]].astype(np.int64) for i in idx]
    t = max(len(s) for s in seqs) + 1
    inp = np.full((len(seqs), t), PAD, dtype=np.int64)
    tgt = np.full((len(seqs), t), PAD, dtype=np.int64)
    for r, s in enumerate(seqs):
        inp[r, 0], inp[r, 1:len(s) + 1] = BOS, s
        tgt[r, :len(s)], tgt[r, len(s)] = s, EOS
    return torch.from_numpy(inp).to(device), torch.from_numpy(tgt).to(device)


def lr_at(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * step / warmup
    done = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--slices", default="1,2,3", help="training slices to read (Arabic side only)")
    ap.add_argument("--limit", type=int, help="use only the first N pieces (quick checks)")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1536)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-tokens", type=int, default=12_000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=2_000)
    ap.add_argument("--eval-every", type=int, default=1_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", type=Path, help="start from this trained LM's weights (new data, fresh schedule)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_amp else contextlib.nullcontext
    _, vocab = char_vocabs()

    start = time.time()
    paths = [PIECES / f"train_2m_{k}.tsv" for k in args.slices.split(",")]
    data, offsets = read_arabic(paths, vocab, args.limit)
    dev_data, dev_off = read_arabic([PIECES / "dev.tsv"], vocab, limit=20_000)
    batches = make_batches(offsets, args.max_tokens, args.seed)
    dev_batches = make_batches(dev_off, args.max_tokens, 0)
    print(f"{len(offsets) - 1:,} training pieces ({len(data):,} letters) -> {len(batches):,} steps; "
          f"{len(dev_off) - 1:,} dev pieces | read in {time.time() - start:.0f}s")

    model = CharLM(len(vocab), args.layers, args.d_model, args.heads, args.ff, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    args.out.mkdir(parents=True, exist_ok=True)
    step, best = 0, float("inf")
    if args.resume:
        state = torch.load(args.out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step, best = state["step"], state["best"]
        print(f"resuming at step {step:,} (best dev loss {best:.4f})")
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["model"])
        print(f"starting from the weights in {args.init}")
    n = sum(p.numel() for p in model.parameters())
    print(f"char LM: {n:,} weights | {len(vocab)} Arabic symbols | device {device}{' (bf16)' if use_amp else ''}")

    def checkpoint(**extra) -> dict:
        return {"kind": "char_lm", "config": model.config, "model": model.state_dict(),
                "tgt_vocab": vocab.to_dict(), "args": {k: str(v) for k, v in vars(args).items()}, **extra}

    @torch.no_grad()
    def dev_loss() -> float:
        model.eval()
        total, count = 0.0, 0
        for idx in dev_batches:
            inp, tgt = collate(dev_data, dev_off, idx, device)
            with autocast():
                logits = model(inp)
            mask = tgt != PAD
            total += nn.functional.cross_entropy(logits.float()[mask], tgt[mask], reduction="sum").item()
            count += int(mask.sum())
        model.train()
        return total / count

    log_path = args.out / "log.csv"
    log = open(log_path, "a" if args.resume else "w", newline="")
    writer = csv.writer(log)
    if not args.resume:
        writer.writerow(["step", "lr", "train_loss", "dev_loss", "dev_ppl", "minutes"])
    if args.init and not args.resume:
        best = dev_loss()                              # only save best.pt when it beats the starting LM
        print(f"starting dev loss {best:.4f} (ppl {math.exp(best):.2f})")
    model.train()
    run_loss, run_n, t0 = 0.0, 0, time.time()
    for idx in batches[step:]:
        lr = lr_at(step, len(batches), args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        inp, tgt = collate(data, offsets, idx, device)
        with autocast():
            logits = model(inp)
        loss = loss_fn(logits.float().view(-1, logits.size(-1)), tgt.view(-1))
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is {loss.item()} at step {step}: stopping")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        run_loss, run_n = run_loss + loss.item(), run_n + 1
        if step % args.eval_every == 0 or step == len(batches):
            dl = dev_loss()
            mark = ""
            if dl < best:
                best, mark = dl, "  (best)"
                torch.save(checkpoint(), args.out / "best.pt")
            torch.save(checkpoint(), args.out / "lm.pt")
            torch.save(checkpoint(opt=opt.state_dict(), step=step, best=best), args.out / "last.pt")
            minutes = (time.time() - t0) / 60
            writer.writerow([step, f"{lr:.2e}", f"{run_loss / run_n:.4f}", f"{dl:.4f}", f"{math.exp(dl):.3f}",
                             f"{minutes:.1f}"])
            log.flush()
            print(f"step {step:>7,}/{len(batches):,} | lr {lr:.1e} | train loss {run_loss / run_n:.3f} "
                  f"| dev loss {dl:.3f} (ppl {math.exp(dl):.2f}){mark} | {minutes:.1f} min", flush=True)
            run_loss, run_n = 0.0, 0
    print(f"done. best dev loss {best:.4f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
