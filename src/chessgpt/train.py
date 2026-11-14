"""Training utilities and loop for the chess GPT."""
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler

from chessgpt.data import load_tokenized
from chessgpt.model import GPT, GPTConfig
from chessgpt.tokenizer import PAD_ID


class TokenizedGames(Dataset):
    """One item = one full game (from <bos> to <eos>) as int64 token ids."""

    def __init__(self, path: str | Path, limit: int | None = None):
        self.tokens, offsets = load_tokenized(path)
        n_games = len(offsets) - 1 if limit is None else min(limit, len(offsets) - 1)
        self.offsets = offsets[: n_games + 1]
        self.lengths = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> torch.Tensor:
        game = self.tokens[self.offsets[i]:self.offsets[i + 1]]
        return torch.from_numpy(game.astype(np.int64))


def collate_games(games: list[torch.Tensor]) -> torch.Tensor:
    """Pad a list of games with <pad> to the longest game in this batch."""
    max_len = max(len(g) for g in games)
    batch = torch.full((len(games), max_len), PAD_ID, dtype=torch.long)
    for row, g in enumerate(games):
        batch[row, : len(g)] = g
    return batch


class BucketBatchSampler(Sampler):
    """Length-bucketed batches with a token budget instead of a fixed game count.

    Each epoch: shuffle all games, cut into pools, sort each pool by length,
    then fill batches greedily while (n_games * longest_game) <= max_tokens,
    and finally shuffle batch order. Every batch holds roughly the same number
    of tokens, so each token gets roughly equal weight in the mean loss.
    """

    def __init__(self, lengths: np.ndarray, max_tokens: int, pool_size: int = 6400, seed: int = 0):
        assert max_tokens >= lengths.max(), "max_tokens must fit the longest game"
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.pool_size = pool_size
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        perm = self.rng.permutation(len(self.lengths))
        batches = []
        for start in range(0, len(perm), self.pool_size):
            pool = perm[start : start + self.pool_size]
            pool = pool[np.argsort(self.lengths[pool], kind="stable")]
            batch: list[int] = []
            for idx in pool:
                # sorted ascending -> the new game is the longest; padded size = count * its length
                if batch and (len(batch) + 1) * self.lengths[idx] > self.max_tokens:
                    batches.append(batch)
                    batch = []
                batch.append(int(idx))
            if batch:
                batches.append(batch)
        self.rng.shuffle(batches)
        yield from batches


def lr_at(step: int, cfg: dict) -> float:
    """Linear warmup to cfg['lr'], then cosine decay to cfg['min_lr'] at max_steps."""
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"])
    progress = min(progress, 1.0)
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * progress))


def make_loader(ds: TokenizedGames, max_tokens: int, seed: int, num_workers: int) -> DataLoader:
    return DataLoader(
        ds,
        batch_sampler=BucketBatchSampler(ds.lengths, max_tokens, seed=seed),
        collate_fn=collate_games,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def batches_forever(loader: DataLoader):
    """Loop over epochs; each new pass reshuffles via the sampler."""
    while True:
        yield from loader


def configure_optimizer(model: GPT, cfg: dict) -> torch.optim.Optimizer:
    """Weight decay on matrices only (linear, embedding); not on LayerNorm params."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": cfg["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(cfg["betas"]), fused=True)


@torch.no_grad()
def evaluate(model: GPT, loader: DataLoader, device: str) -> float:
    """Token-weighted mean loss over the whole loader."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        inputs, targets = batch[:, :-1], batch[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(inputs, targets)
        n = (targets != PAD_ID).sum().item()
        total_loss += loss.item() * n
        total_tokens += n
    model.train()
    return total_loss / total_tokens


def save_checkpoint(path: Path, model: GPT, cfg: dict, step: int) -> None:
    torch.save({"model": model.state_dict(), "config": cfg, "step": step}, path)


def train(cfg: dict) -> None:
    torch.manual_seed(cfg["seed"])
    device = "cuda"

    train_ds = TokenizedGames(cfg["train_data"], limit=cfg.get("train_limit"))
    val_ds = TokenizedGames(cfg["val_data"], limit=cfg.get("val_limit"))
    train_loader = make_loader(train_ds, cfg["max_tokens"], cfg["seed"], cfg["num_workers"])
    val_loader = make_loader(val_ds, cfg["max_tokens"], seed=0, num_workers=0)
    print(f"train: {len(train_ds):,} games, {train_ds.lengths.sum():,} tokens | "
          f"val: {len(val_ds):,} games")

    model = GPT(GPTConfig(**cfg["model"])).to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = configure_optimizer(model, cfg)
    step_model = torch.compile(model, dynamic=True) if cfg["compile"] else model

    ckpt_dir = Path("checkpoints") / cfg["run_name"]
    log_dir = Path("results") / cfg["run_name"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    log_file = open(log_dir / "train_log.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "train_loss", "val_loss", "lr", "tokens_per_s", "max_mem_gb"])

    batches = batches_forever(train_loader)
    loss_sum = torch.zeros((), device=device)  # accumulated on GPU to avoid a sync every step
    token_sum = torch.zeros((), device=device)
    t0 = time.time()

    for step in range(cfg["max_steps"] + 1):
        if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
            val_loss = evaluate(model, val_loader, device)
            print(f"step {step:6d} | val loss {val_loss:.4f}")
            log.writerow([step, "", f"{val_loss:.4f}", "", "", ""])
            log_file.flush()
            t0 = time.time()
        if step in cfg["checkpoint_steps"] or step == cfg["max_steps"]:
            save_checkpoint(ckpt_dir / f"step_{step:06d}.pt", model, cfg, step)
        if step == cfg["max_steps"]:
            break

        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batch = next(batches).to(device, non_blocking=True)
        inputs, targets = batch[:, :-1], batch[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss_mean = step_model(inputs, targets)
        n_tokens = (targets != PAD_ID).sum()
        # Fixed normaliser instead of this batch's token count: every token weighs the same
        (loss_mean * n_tokens / cfg["max_tokens"]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        loss_sum += loss_mean.detach() * n_tokens
        token_sum += n_tokens
        if (step + 1) % cfg["log_interval"] == 0:
            elapsed = time.time() - t0
            train_loss = (loss_sum / token_sum).item()
            tokens_per_s = token_sum.item() / elapsed
            max_mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"step {step + 1:6d} | loss {train_loss:.4f} | lr {lr:.2e} | "
                  f"{tokens_per_s:,.0f} tok/s | mem {max_mem:.2f} GB")
            log.writerow([step + 1, f"{train_loss:.4f}", "", f"{lr:.3e}",
                          f"{tokens_per_s:.0f}", f"{max_mem:.2f}"])
            log_file.flush()
            loss_sum.zero_()
            token_sum.zero_()
            t0 = time.time()

    log_file.close()