"""Train a model on the Franco -> Arabic pieces.

Examples (from the project folder; keep --out outside OneDrive):
  # overfit test: 2,000 pieces, CER on those same pieces should go near 0%
  uv run python -m no2ta.train --data train_100k --limit 2000 --overfit --epochs 60 --warmup 100 --eval-every 200 --out D:/no2ta_runs/overfit
  # feature experiment (--repr onehot | char | word)
  uv run python -m no2ta.train --data train_100k --repr char --epochs 10 --out D:/no2ta_runs/lstm_char
  # final run: epoch 1 reads train_2m_1, epoch 2 train_2m_2, ... (epoch 6 is train_2m_1 again)
  uv run python -m no2ta.train --data slices --epochs 5 --out D:/no2ta_runs/final
  # the Transformer (--size small | medium | big, see models/transformer.py)
  uv run python -m no2ta.train --model transformer --size small --data train_100k --epochs 20 --out checkpoints/tf_small
  # continue a stopped run: the same command + --resume (raise --epochs to train longer)

Every --eval-every steps (and once at the end) it measures:
  dev loss     on the dev pieces (a fast learning curve)
  devmini CER  whole devmini documents, scored against the test-like answer key
and saves last.pt (to resume) and best.pt (the lowest devmini CER so far).
It stops early when devmini CER has not improved for --patience checks.
With --save-every N it also keeps weights-only snapshots in OUT/snapshots/
(the newest --keep of them) for checkpoint averaging (average.py).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from no2ta.average import save_snapshot
from no2ta.data import PieceData
from no2ta.decode import NeuralTranslator, build_model
from no2ta.features import REPRESENTATIONS, source_unit
from no2ta.metrics import score
from no2ta.models.transformer import SIZES
from no2ta.pieces import read_pieces
from no2ta.predict import PROCESSED, translate_documents
from no2ta.vocab import PAD, CharVocab, Vocab, WordVocab

PIECES = PROCESSED / "pieces"
VOCAB_DIR = PROCESSED / "vocab"
DEVMINI = PROCESSED / "test_like" / "devmini.csv"
N_SLICES = 5
MODEL_DEFAULTS = {"lstm": dict(lr=1e-3, warmup=1_000, dropout=0.2),
                  "transformer": dict(lr=5e-4, warmup=4_000, dropout=0.1)}


def train_file(data: str, epoch: int) -> Path:
    """The pieces file for an epoch: a fixed file, or one slice per epoch for "slices"."""
    if data == "slices":
        return PIECES / f"train_2m_{(epoch - 1) % N_SLICES + 1}.tsv"
    return Path(data) if data.endswith(".tsv") else PIECES / f"{data}.tsv"


def char_vocabs() -> tuple[Vocab, Vocab]:
    """Franco and Arabic letter lists, built once from train_2m_1 and reused by every run."""
    franco, arabic = VOCAB_DIR / "franco_char.json", VOCAB_DIR / "arabic_char.json"
    if not franco.exists() or not arabic.exists():
        print("building the letter vocabularies from train_2m_1 (once) ...")
        pairs = read_pieces(PIECES / "train_2m_1.tsv")
        CharVocab.build(f for f, _ in pairs).save(franco)
        CharVocab.build(a for _, a in pairs).save(arabic)
    return Vocab.load(franco), Vocab.load(arabic)


def lr_at(step: int, base: float, warmup: int) -> float:
    """Rise for `warmup` steps, then decrease slowly with no end (so a run can always continue)."""
    step = max(step, 1)
    return base * min(step / warmup, math.sqrt(warmup / step))


def make_checkpoint(model, args, src_vocab: Vocab, tgt_vocab: Vocab, **state) -> dict:
    return {"kind": args.model, "config": model.config, "model": model.state_dict(),
            "src_unit": source_unit(args.repr), "src_vocab": src_vocab.to_dict(),
            "tgt_vocab": tgt_vocab.to_dict(), "args": vars(args), **state}


def build(args, src_vocab: Vocab, tgt_vocab: Vocab):
    if args.model == "transformer":
        if args.repr != "char":
            raise ValueError("the Transformer uses learned letters only (--repr char)")
        return build_model("transformer", dict(src_vocab_size=len(src_vocab), tgt_vocab_size=len(tgt_vocab),
                                               dropout=args.dropout, **SIZES[args.size]))
    return build_model("lstm", dict(
        src_vocab_size=len(src_vocab), tgt_vocab_size=len(tgt_vocab), representation=args.repr,
        emb_dim=args.emb, hidden=args.hidden, enc_layers=args.layers, dec_layers=args.layers,
        dropout=args.dropout))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder for checkpoints and the log (outside OneDrive)")
    ap.add_argument("--model", default="lstm", choices=["lstm", "transformer"])
    ap.add_argument("--size", default="small", choices=list(SIZES), help="Transformer size")
    ap.add_argument("--repr", default="char", choices=REPRESENTATIONS)
    ap.add_argument("--data", default="train_100k", help="train_100k, slices, or a .tsv path")
    ap.add_argument("--limit", type=int, help="use only the first N pieces (overfit test)")
    ap.add_argument("--overfit", action="store_true", help="measure CER on the training pieces, not devmini")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-steps", type=int, help="stop after this many steps")
    ap.add_argument("--max-tokens", type=int, default=12_000, help="batch size, in padded letters")
    ap.add_argument("--lr", type=float, help="peak learning rate (default: lstm 1e-3, transformer 5e-4)")
    ap.add_argument("--warmup", type=int, help="warm-up steps (default: lstm 1000, transformer 4000)")
    ap.add_argument("--eval-every", type=int, default=2_000)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--save-every", type=int, default=0, help="snapshot every N steps for averaging (0 = off)")
    ap.add_argument("--keep", type=int, default=10, help="how many snapshots to keep (the newest)")
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, help="default: lstm 0.2, transformer 0.1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true", help="turn off bf16 on the GPU")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    args = ap.parse_args()
    for name, value in MODEL_DEFAULTS[args.model].items():
        if getattr(args, name) is None:
            setattr(args, name, value)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_amp else contextlib.nullcontext
    torch.manual_seed(args.seed)

    # ---- vocabularies, model, optimizer (or the saved ones when resuming) ----
    state = torch.load(out / "last.pt", map_location="cpu", weights_only=False) if args.resume else None
    franco_chars, tgt_vocab = char_vocabs()
    if state:
        src_vocab = Vocab.from_dict(state["src_vocab"])
    elif source_unit(args.repr) == "word":
        src_vocab = WordVocab.build(f for f, _ in read_pieces(train_file(args.data, 1))[:args.limit])
    else:
        src_vocab = franco_chars
    model = build(args, src_vocab, tgt_vocab).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    step, epoch, batch_pos, best_cer, bad_checks, last_eval = 0, 1, 0, float("inf"), 0, -1
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step, epoch, batch_pos = state["step"], state["epoch"], state["batch_pos"]
        best_cer, bad_checks, last_eval = state["best_cer"], state["bad_checks"], state["last_eval"]
        print(f"resuming at epoch {epoch}, step {step:,} (best CER so far {best_cer:.2%})")
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
    translator = NeuralTranslator(model, src_vocab, tgt_vocab, device=device)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    name = f"transformer/{args.size}" if args.model == "transformer" else f"lstm/{args.repr}"
    print(f"model {name}: {n_params:,} weights | Franco symbols {len(src_vocab):,} "
          f"| Arabic symbols {len(tgt_vocab):,} | device {device}{' (bf16)' if use_amp else ''}")

    # ---- what we measure ----
    dev_pieces = None if args.overfit else PieceData.from_file(PIECES / "dev.tsv", src_vocab, tgt_vocab)
    devmini = None if args.overfit else pd.read_csv(DEVMINI, dtype=str, keep_default_na=False)

    def evaluate() -> tuple[float | None, float]:
        model.eval()
        dev_loss = None
        if dev_pieces is not None:
            total = count = 0.0
            with torch.no_grad(), autocast():
                for idx in dev_pieces.batches(args.max_tokens, shuffle=False):
                    b = dev_pieces.collate(idx, device)
                    logits = model(b["src"], b["src_len"], b["tgt_in"]).float()
                    total += nn.functional.cross_entropy(logits.flatten(0, 1), b["tgt_out"].flatten(),
                                                         ignore_index=PAD, reduction="sum").item()
                    count += (b["tgt_out"] != PAD).sum().item()
            dev_loss = total / count
        if args.overfit:  # can the model write back the pieces it trained on?
            pairs = read_pieces(train_file(args.data, epoch))[:min(args.limit or 2_000, 2_000)]
            cer = score([a for _, a in pairs], translator.translate([f for f, _ in pairs]))["cer"]
        else:
            preds = translate_documents(list(devmini["Franco"]), translator.translate)
            cer = score(list(devmini["Egyptian"]), preds)["cer"]
        model.train()
        return dev_loss, cer

    log_path = out / "log.csv"
    new_log = not log_path.exists() or not args.resume
    log_file = open(log_path, "w" if new_log else "a", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "epoch", "lr", "train_loss", "dev_loss", "cer", "minutes"])

    start, run_loss, run_n = time.time(), 0.0, 0

    def check(next_epoch: int, next_pos: int) -> bool:
        """Measure, log, save. Returns True when it is time to stop early."""
        nonlocal best_cer, bad_checks, last_eval, run_loss, run_n
        dev_loss, cer = evaluate()
        last_eval = step
        minutes = (time.time() - start) / 60
        train_loss = run_loss / max(run_n, 1)
        run_loss, run_n = 0.0, 0
        improved = cer < best_cer
        if improved:
            best_cer, bad_checks = cer, 0
            torch.save(make_checkpoint(model, args, src_vocab, tgt_vocab, step=step, cer=cer), out / "best.pt")
        else:
            bad_checks += 1
        torch.save(make_checkpoint(model, args, src_vocab, tgt_vocab, optimizer=opt.state_dict(), step=step,
                                   epoch=next_epoch, batch_pos=next_pos, best_cer=best_cer,
                                   bad_checks=bad_checks, last_eval=last_eval), out / "last.pt")
        lr = opt.param_groups[0]["lr"]
        log.writerow([step, epoch, f"{lr:.2e}", f"{train_loss:.4f}",
                      "" if dev_loss is None else f"{dev_loss:.4f}", f"{cer:.5f}", f"{minutes:.1f}"])
        log_file.flush()
        print(f"step {step:>7,} | epoch {epoch} | lr {lr:.1e} | train loss {train_loss:.3f}"
              + ("" if dev_loss is None else f" | dev loss {dev_loss:.3f}")
              + f" | {'train' if args.overfit else 'devmini'} CER {cer:.2%}{'  (best)' if improved else ''}"
              + f" | {minutes:.1f} min")
        if bad_checks >= args.patience:
            print(f"no improvement for {args.patience} checks: stopping. Best CER {best_cer:.2%} -> {out / 'best.pt'}")
            return True
        return False

    # ---- training ----
    data, data_path, stop = None, None, False
    while epoch <= args.epochs and not stop:
        path = train_file(args.data, epoch)
        if path != data_path:
            print(f"epoch {epoch}: reading {path.name} ...")
            data, data_path = PieceData.from_file(path, src_vocab, tgt_vocab, args.limit), path
        batches = data.batches(args.max_tokens, shuffle=True, seed=args.seed, epoch=epoch)
        for pos in range(batch_pos, len(batches)):
            b = data.collate(batches[pos], device)
            for group in opt.param_groups:
                group["lr"] = lr_at(step + 1, args.lr, args.warmup)
            with autocast():
                logits = model(b["src"], b["src_len"], b["tgt_in"])
            loss = loss_fn(logits.float().flatten(0, 1), b["tgt_out"].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            run_loss, run_n = run_loss + loss.item(), run_n + 1
            if args.save_every and step % args.save_every == 0:
                save_snapshot(make_checkpoint(model, args, src_vocab, tgt_vocab, step=step), out, step, args.keep)
            if step % args.eval_every == 0:
                stop = check(epoch, pos + 1)
            if args.max_steps and step >= args.max_steps:
                stop = True
            if stop:
                batch_pos = pos + 1
                break
        else:  # the epoch finished
            batch_pos = 0
            epoch += 1
    if step != last_eval:  # one last check for the steps since the previous one
        check(epoch, batch_pos)
    log_file.close()
    print(f"done. Best CER {best_cer:.2%} -> {out / 'best.pt'} | log -> {log_path}")


if __name__ == "__main__":
    main()
