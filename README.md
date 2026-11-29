# chess-gpt

A small GPT trained from scratch on Lichess games, to measure what it learns about
the rules of chess from move sequences alone. The model never sees the board, only moves in UCI
notation, one token per square.

Semester project for the *Large Language Models* MSc course.
The project notebook (`notebooks/sakk_gpt.ipynb`) is written in Hungarian; code and comments are in English.

## Results

Final model: 14.2M parameters, trained on 2M games (~575M tokens, ~36 min on one RTX 3080).
All legality numbers use greedy decoding with no masking.

| Measure | Result |
|---|---|
| Full-move legality, 20,000 test games (1.36M positions) | **97.6%** (untrained model: 0.65%) |
| By phase: opening (< 20 plies) / middlegame (20–59) / late (60+) | 99.9% / 97.8% / 94.5% |
| Unusual openings (10 / 20 random plies, then Stockfish), same ply range as real games | 97.1% vs 98.6% / 95.1% vs 97.8% |
| vs random mover, 200 games (W / D / L) | 53.5% / 39.5% / 7.0% |
| vs Stockfish `Skill Level 0`, 0.05 s/move, 200 games (W / D / L) | 3.0% / 10.0% / 87.0% |

In short: the model tracks where the pieces are and how they move almost perfectly (it practically
never picks an empty square or an opponent's piece). Its remaining errors are global constraints:
pinned or blocked pieces, and moves that leave its own king in check. In positions it has never seen,
the error rate roughly doubles. In free play legality is clearly worse than under teacher forcing,
and the model is a weak player.

## Method

- **Data:** [`Lichess/standard-chess-games`](https://huggingface.co/datasets/Lichess/standard-chess-games) (CC0).
  Filters: rated, normal termination, base time ≥ 3 min, both players Elo ≥ 1500, ≥ 10 plies, ≤ 512 tokens.
  Train/val from 2025-08, test from 2025-09. Usernames are never stored.
- **Tokenization:** a move = from-square + to-square (+ promotion piece); 71 tokens
  (64 squares, `q r b n`, `<bos> <eos> <pad>`). Castling is the king move (`e1g1`).
- **Model:** decoder-only GPT in plain PyTorch (nanoGPT structure): 8 layers, 384 dim, 6 heads,
  RoPE, pre-LayerNorm, PyTorch fused causal attention, no dropout.
- **Training:** AdamW (peak LR 3e-4, cosine decay, weight decay 0.1), bf16 autocast, gradient clipping 1.0.
  One example = one full game. Batches are length-bucketed with a 16,384-token budget
  (97.7% useful tokens), and the loss is normalised by that fixed budget so every token weighs the same.
- **Evaluation:** teacher-forced next-move predictions checked with python-chess, split into
  from-square errors (board tracking) and to-square errors (rule knowledge); full-move legality when the
  model picks both tokens. Game-level bootstrap CIs. The harness is checked with an oracle predictor
  (100% legal on ~68k real positions) and fails as expected when shifted by one token.

## Repository layout

```
chess-gpt/
├── configs/            overfit.yaml, pilot.yaml, final.yaml
├── src/chessgpt/
│   ├── data.py         filtering, PGN -> UCI, encoding, tokens.bin/offsets.npy storage
│   ├── tokenizer.py    71-token square-level vocabulary
│   ├── model.py        GPT with RoPE
│   ├── train.py        dataset, token-budget bucket sampler, training loop
│   ├── eval_legality.py  teacher-forced legality with error categories
│   ├── unusual.py      random-opening + Stockfish test games
│   ├── eval_strength.py  free play against a random mover / Stockfish
│   └── analysis.py     game-level bootstrap CIs for the notebook
├── scripts/            prepare_data, check_data, train, eval_legality, make_unusual,
│                       eval_strength, plus exploration scripts
├── notebooks/sakk_gpt.ipynb   project write-up with figures and a playable demo
├── tests/              75 pytest tests
├── results/            training logs, per-position legality CSVs, game results (in git)
├── data/               tokenized datasets (not in git)
└── checkpoints/        model checkpoints (not in git)
```

## Setup

Tested on Ubuntu 22.04 with an RTX 3080 (10 GB), NVIDIA driver 570 (CUDA ≤ 12.8). No CUDA toolkit is
needed: the PyTorch wheel bundles the runtime.

```bash
conda env create -f environment.yml   # Python 3.12, torch 2.11.0+cu128, python-chess, datasets, ...
conda activate chessgpt
pip install -e .                      # makes `import chessgpt` work from scripts and the notebook
sudo apt install stockfish            # for the unusual-position games and the strength test
python -m ipykernel install --user --name chessgpt --display-name "Python (chessgpt)"
pytest tests -q                       # 75 tests
```

`environment.yml` installs torch from the CUDA 12.8 index on purpose: the default PyPI wheel may target
CUDA 13, which needs driver ≥ 580.

## Reproducing

**Shortcut: use the trained model.** Download `step_035000.pt` from the
[v1.0 release](../../releases/tag/v1.0) into `checkpoints/final/`. With it you can skip training and
run step 3 (evaluation) and the notebook demo directly; steps 1 (data) is still needed for evaluation.

All commands run from the repository root with the `chessgpt` environment active.

**1. Data** (downloads ~7 GB of parquet files into the Hugging Face cache)

```bash
python scripts/prepare_data.py --month 2025-08 --n-files 6 --max-games 2000000 --val-games 10000 \
    --out data/final/train --val-out data/final/val
python scripts/prepare_data.py --month 2025-09 --n-files 1 --max-games 20000 --out data/test --split test
python scripts/check_data.py data/final/train data/final/val data/test

# pilot data (optional)
python scripts/prepare_data.py --month 2025-08 --n-files 1 --max-games 200000 --val-games 5000 \
    --out data/pilot/train --val-out data/pilot/val

# unusual-start games
python scripts/make_unusual.py --n-random 10 --out data/unusual_r10
python scripts/make_unusual.py --n-random 20 --out data/unusual_r20
```

**2. Training**

```bash
python scripts/train.py configs/overfit.yaml   # sanity check: loss must reach ~0.05 on 1000 games
python scripts/train.py configs/pilot.yaml     # optional, ~5 min
python scripts/train.py configs/final.yaml     # ~36 min, checkpoints in checkpoints/final/
```

**3. Evaluation**

```bash
CKPT=checkpoints/final/step_035000.pt

python scripts/eval_legality.py --checkpoint $CKPT --n-games 20000 \
    --out results/final/legality_step035000.csv.gz
python scripts/eval_legality.py --checkpoint $CKPT --random-init \
    --out results/pilot/legality_random.csv.gz   # untrained baseline; the notebook reads it from here
for d in r10 r20; do
    python scripts/eval_legality.py --checkpoint $CKPT --data data/unusual_$d \
        --out results/final/legality_unusual_$d.csv.gz
done
for s in 000500 001000 002000 005000 010000 020000; do
    python scripts/eval_legality.py --checkpoint checkpoints/final/step_$s.pt \
        --out results/final/legality_step$s.csv.gz
done

python scripts/eval_strength.py --checkpoint $CKPT --opponent random --out results/final/strength_random.csv
python scripts/eval_strength.py --checkpoint $CKPT --opponent stockfish --out results/final/strength_stockfish.csv
```

**4. Notebook:** open `notebooks/sakk_gpt.ipynb` with the "Python (chessgpt)" kernel and run all cells.
It only reads `results/`; the demo at the end also needs the final checkpoint.

## Limitations

- Greedy decoding only; sampling settings were not compared.
- One model size and one seed.
- Unusual-start games are continued by an engine and are probably harder positions, not only unfamiliar ones.
- Square-level UCI tokens make the numbers not directly comparable with character-level SAN models.
- Stockfish at its lowest level makes random mistakes, so those games are not bit-for-bit reproducible;
  no Elo estimate is given.

## References

- Toshniwal et al. (2022), *Chess as a Testbed for Language Model State Tracking*, arXiv:2102.13249
- Karvonen (2024), *Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models*, arXiv:2403.15498
- Karpathy, nanoGPT and *Let's build GPT*
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv:2104.09864
- Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models* (Chinchilla), arXiv:2203.15556