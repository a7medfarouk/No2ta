"""Use a trained neural model on plain text: text -> IDs -> model -> IDs -> text.

NeuralTranslator has the same translate(list) -> list as the word lookup, so
predict.py, the dev scoring during training, and the demo all use it the same way.
"""

from __future__ import annotations

from pathlib import Path

import torch

from no2ta.data import TextEncoder
from no2ta.vocab import PAD, CharVocab, WordVocab


def build_model(kind: str, config: dict):
    if kind == "lstm":
        from no2ta.models.lstm_attn import LSTMAttn
        return LSTMAttn(**config)
    if kind == "transformer":
        from no2ta.models.transformer import CharTransformer
        return CharTransformer(**config)
    if kind == "char_lm":
        from no2ta.models.char_lm import CharLM
        return CharLM(**config)
    raise ValueError(f"unknown model kind {kind!r}")


class NeuralTranslator:
    def __init__(self, model, src_vocab, tgt_vocab, device="cpu", max_tokens: int = 24_000, beam: int = 1):
        self.model = model.to(device).eval()
        self.src_vocab, self.tgt_vocab = src_vocab, tgt_vocab
        self.encode_src = TextEncoder(src_vocab)
        self.device = torch.device(device)
        self.beam = beam                    # 1 = greedy; more = beam search (Transformer only)
        self.alpha = 1.0                    # beam: finished outputs are scored by total / length**alpha
        if beam > 1 and not hasattr(model, "beam"):
            raise ValueError("beam search is only written for the Transformer")
        self.max_tokens = max_tokens // beam  # each piece carries `beam` outputs

    @classmethod
    def from_checkpoint(cls, path: Path, device="cpu", **kwargs) -> "NeuralTranslator":
        return cls.from_checkpoints([path], device=device, **kwargs)

    @classmethod
    def from_checkpoints(cls, paths: list[Path], device="cpu", **kwargs) -> "NeuralTranslator":
        """One checkpoint -> that model; several -> an Ensemble of them (Transformers, same vocabularies)."""
        ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
        first = ckpts[0]
        models = []
        for path, ckpt in zip(paths, ckpts):
            same = (ckpt["src_unit"], ckpt["src_vocab"], ckpt["tgt_vocab"]) == \
                   (first["src_unit"], first["src_vocab"], first["tgt_vocab"])
            if not same:
                raise ValueError(f"{path} uses other vocabularies than {paths[0]}: they can't be ensembled")
            model = build_model(ckpt["kind"], ckpt["config"])
            model.load_state_dict(ckpt["model"])
            models.append(model)
        if len(models) > 1:
            if any(c["kind"] != "transformer" for c in ckpts):
                raise ValueError("the ensemble is only written for Transformers")
            from no2ta.models.ensemble import Ensemble
            model = Ensemble(models)
        src_cls = WordVocab if first["src_unit"] == "word" else CharVocab
        return cls(model, src_cls.from_dict(first["src_vocab"]), CharVocab.from_dict(first["tgt_vocab"]),
                   device=device, **kwargs)

    @torch.no_grad()
    def translate(self, texts: list[str]) -> list[str]:
        was_training = self.model.training
        self.model.eval()
        encoded = [self.encode_src(t) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))   # similar lengths together
        results = [""] * len(texts)
        k = 0
        while k < len(order):
            batch = [order[k]]
            k += 1
            while k < len(order) and (len(batch) + 1) * max(1, len(encoded[order[k]])) <= self.max_tokens:
                batch.append(order[k])
                k += 1
            real = [i for i in batch if len(encoded[i])]                    # empty piece -> empty output
            if not real:
                continue
            lengths = [len(encoded[i]) for i in real]
            src = torch.full((len(real), max(lengths)), PAD, dtype=torch.long)
            for row, i in enumerate(real):
                src[row, :lengths[row]] = torch.from_numpy(encoded[i].astype("int64"))
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                if self.beam > 1:
                    ids = self.model.beam(src.to(self.device), torch.tensor(lengths), k=self.beam, alpha=self.alpha)
                else:
                    ids = self.model.greedy(src.to(self.device), torch.tensor(lengths))
            for i, out in zip(real, ids):
                results[i] = self.tgt_vocab.decode(out)
        self.model.train(was_training)
        return results
