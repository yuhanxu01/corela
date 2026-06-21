# CoreLa

syntax-aware RL fine-tuning for image-to-LaTeX OCR models.

## Install

```bash
python -m pip install -r requirements.txt
```

## Data Format

Training data is read from Parquet files.

Supervised files require:

- `image`: image bytes, a PIL-compatible object, or a dict with `bytes` or `path`
- `text`: target LaTeX string

Unsupervised files require:

- `image`: same image format as above

## Run

```bash
python -m corela.cli \
  --model-path /path/to/sft-model \
  --supervised-dir /path/to/sft-parquets \
  --unsupervised-dir /path/to/unsupervised-parquets \
  --output-dir /path/to/output
```

The model path should point to a Hugging Face `VisionEncoderDecoderModel` checkpoint with a
tokenizer and image processor.

## Optional Comparison Weights

Expected local layout:

```text
weights/
  sft_baseline/
  rl_best/
```

To copy the two local comparison checkpoints into this layout:

```bash
python tools/copy_comparison_weights.py
```

Large weight files should be published with Git LFS.

## Algorithm

Each batch mixes supervised and unsupervised OCR images.

- Supervised rows use standard cross-entropy on ground-truth LaTeX.
- All rows sample multiple candidate generations.
- Candidates are scored with syntax validity, target similarity when available, structure, length,
  entropy, and peer consistency.
- GRPO-style group advantages update the policy from sampled candidates.
- Invalid LaTeX candidates are never allowed to receive positive advantage when a valid candidate
  exists in the same group.
- If all candidates for an unsupervised sample are invalid, that sample contributes no positive
  reward gradient.
- Optional pseudo-CE trains on the best unsupervised candidate only when it is syntactically valid
  and passes the reward threshold.

