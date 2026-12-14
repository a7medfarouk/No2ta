"""No2ta demo: type Franco (Arabizi), get Egyptian Arabic.

    uv run python demo/app.py          # then open http://127.0.0.1:7860

Every model we trained can be picked; the default is the final model (the
ensemble of the two big Transformers, beam 3). The text goes through exactly
the same path as the submission (predict.translate_documents: cleaning,
cutting into pieces, gluing back, TA punctuation rule).

The models are loaded the first time they are picked, from checkpoints/
(see the README for where to download them). GPU if there is one, else CPU.
"""

from __future__ import annotations

import time
from pathlib import Path

import gradio as gr

from no2ta.predict import load_model, translate_documents

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints"

# label (with clean dev CER) -> (model argument for predict.load_model, beam)
MODELS = {
    "Final model: ensemble of 2 big Transformers, beam 3 (CER 4.58%)":
        (f"{CKPT / 'final' / 'model1.pt'},{CKPT / 'final' / 'model2.pt'}", 3),
    "Big Transformer (model 1), beam 3 (CER 4.63%)": (str(CKPT / "final" / "model1.pt"), 3),
    "Big Transformer (model 1), greedy, fastest (CER 4.73%)": (str(CKPT / "final" / "model1.pt"), 1),
    "BiLSTM, learned letters, all data (CER 6.17%)": (str(CKPT / "lstm_char_full" / "best.pt"), 1),
    "Small Transformer, learned letters (CER 7.41%)": (str(CKPT / "tf_small" / "best.pt"), 1),
    "BiLSTM, learned letters (CER 7.57%)": (str(CKPT / "lstm_char" / "best.pt"), 1),
    "BiLSTM, one-hot letters (CER 8.38%)": (str(CKPT / "lstm_onehot" / "best.pt"), 1),
    "Word lookup baseline (CER 14.08%)": ("lookup", 1),
    "BiLSTM, words (CER 46.06%)": (str(CKPT / "lstm_word" / "best.pt"), 1),
}
DEFAULT = next(iter(MODELS))

# the examples from the course's project document
EXAMPLES = ["ana 3ayza aroo7 el gam3a", "enta 3amel eh?", "ana mesh fahma el mawdoo3", "momken tes3edny?"]

_loaded: dict[str, object] = {}


def get_model(label: str):
    if label not in _loaded:
        name, beam = MODELS[label]
        missing = [p for p in name.split(",") if name != "lookup" and not Path(p).exists()]
        if name == "lookup" and not (CKPT / "lookup.json").exists():
            missing = [str(CKPT / "lookup.json")]
        if missing:
            raise gr.Error(f"Model file not found: {', '.join(missing)}. See the README for where to download it.")
        _loaded[label] = load_model(name, beam=beam)
    return _loaded[label]


def translate(franco: str, label: str) -> tuple[str, str]:
    if not franco.strip():
        return "", ""
    model = get_model(label)
    start = time.time()
    arabic = translate_documents([franco], model.translate)[0]
    return arabic, f"{time.time() - start:.2f} s"


with gr.Blocks(title="No2ta: Franco to Egyptian Arabic") as app:
    gr.Markdown("# No2ta: Franco (Arabizi) → Egyptian Arabic\nType Franco text, pick a model, press Translate.")
    with gr.Row():
        with gr.Column():
            franco = gr.Textbox(label="Franco (Arabizi)", lines=5, placeholder="ana 3ayza aroo7 el gam3a")
            model = gr.Dropdown(list(MODELS), value=DEFAULT, label="Model (clean dev CER)")
            button = gr.Button("Translate", variant="primary")
        with gr.Column():
            arabic = gr.Textbox(label="Egyptian Arabic", lines=5, rtl=True, interactive=False)
            seconds = gr.Textbox(label="Translation time", interactive=False)
    gr.Examples(EXAMPLES, inputs=franco)
    button.click(translate, inputs=[franco, model], outputs=[arabic, seconds])
    franco.submit(translate, inputs=[franco, model], outputs=[arabic, seconds])


if __name__ == "__main__":
    app.launch()
