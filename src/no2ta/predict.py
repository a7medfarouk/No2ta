"""Turn Franco documents into Arabic documents with any model.

The same path for dev, test and the hidden test set:
    clean (normalize.py) -> cut into pieces (pieces.py) -> translate every
    piece with the model -> glue each document back with its own separators
    -> write % , ; ? as ٪ ، ؛ ؟ like the hidden test (special.to_test_punctuation).

A model is anything with translate(list_of_pieces) -> list_of_arabic_pieces,
returning one output per input, in the same order.

Command line (input: a CSV with ID and Franco; output: a CSV with ID and Egyptian):
    python -m no2ta.predict --model lookup                       # dev, default files
    python -m no2ta.predict --model lookup --input hidden_test.csv --output submission.csv
    python -m no2ta.predict --model lookup --build               # (re)build the lookup first
Then score:  python -m no2ta.metrics --pred predictions/dev_lookup.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from no2ta.normalize import normalize_franco
from no2ta.pieces import cut_for_prediction, glue, read_pieces
from no2ta.special import to_test_punctuation

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
DEFAULT_INPUT = PROCESSED / "test_like" / "dev.csv"
LOOKUP_PATH = ROOT / "checkpoints" / "lookup.json"


def translate_documents(franco_docs: Sequence[str], translate: Callable[[list[str]], list[str]],
                        batch_size: int = 4096) -> list[str]:
    """Clean, cut, translate and glue whole Franco documents, then fix the punctuation
    the hidden test's way. Output order = input order."""
    cuts = [cut_for_prediction(normalize_franco(doc)) for doc in franco_docs]
    flat = [piece for cut in cuts for piece, _ in cut]
    outputs: list[str] = []
    for start in range(0, len(flat), batch_size):
        batch = flat[start:start + batch_size]
        result = translate(batch)
        if len(result) != len(batch):
            raise ValueError(f"the model returned {len(result)} outputs for {len(batch)} pieces")
        outputs.extend(result)
    docs, k = [], 0
    for cut in cuts:
        docs.append(to_test_punctuation(glue(outputs[k:k + len(cut)], [sep for _, sep in cut])))
        k += len(cut)
    return docs


def load_model(name: str, build: bool = False, beam: int = 1):
    if name == "lookup":
        from no2ta.models.baselines import WordLookup
        if build or not LOOKUP_PATH.exists():
            start = time.time()
            model = WordLookup.build(read_pieces(PROCESSED / "pieces" / "train_2m_1.tsv"))
            model.save(LOOKUP_PATH)
            print(f"built the lookup from train_2m_1: {len(model.words):,} words in {time.time() - start:.0f}s -> {LOOKUP_PATH}")
            return model
        return WordLookup.load(LOOKUP_PATH)
    if name.endswith(".pt"):  # a trained neural model, e.g. D:/no2ta_runs/final/best.pt; a,b -> ensemble
        import torch
        from no2ta.decode import NeuralTranslator
        return NeuralTranslator.from_checkpoints([Path(p) for p in name.split(",")],
                                                 device="cuda" if torch.cuda.is_available() else "cpu", beam=beam)
    raise ValueError(f"unknown model {name!r} (use lookup or a path to a .pt checkpoint)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Translate Franco documents to Arabic with a model.")
    ap.add_argument("--model", default="lookup", help="lookup, or a path to a trained checkpoint (.pt); several paths joined by commas = an ensemble")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV with ID and Franco (default: test-like dev)")
    ap.add_argument("--output", type=Path, help="CSV to write (default: predictions/<input name>_<model>.csv)")
    ap.add_argument("--build", action="store_true", help="rebuild the model's files first (lookup)")
    ap.add_argument("--beam", type=int, default=1, help="beam size (1 = greedy; Transformer checkpoints only)")
    args = ap.parse_args()

    model = load_model(args.model, args.build, args.beam)
    # IDs as text: copied to the output exactly as given (e.g. 007 stays 007); utf-8-sig also reads a BOM.
    docs = pd.read_csv(args.input, dtype={"ID": str, "Franco": str}, keep_default_na=False, encoding="utf-8-sig")
    start = time.time()
    arabic = translate_documents(list(docs["Franco"]), model.translate)
    seconds = time.time() - start
    model_name = "+".join(Path(p).parent.name for p in args.model.split(",")) if args.model.endswith(".pt") \
        else args.model
    if args.beam > 1:
        model_name += f"_beam{args.beam}"
    output = args.output or ROOT / "predictions" / f"{args.input.stem}_{model_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ID": docs["ID"], "Egyptian": arabic}).to_csv(output, index=False)
    print(f"translated {len(docs):,} documents in {seconds:.1f}s -> {output}")
    if hasattr(model, "unknown_share"):
        pieces = [p for doc in docs["Franco"] for p, _ in cut_for_prediction(normalize_franco(doc))]
        print(f"unknown words: {model.unknown_share(pieces):.1%}")


if __name__ == "__main__":
    main()
