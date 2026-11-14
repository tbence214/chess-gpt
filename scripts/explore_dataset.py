"""Explore the Lichess dataset layout without downloading it."""
from collections import defaultdict

from datasets import load_dataset
from huggingface_hub import HfApi

REPO = "Lichess/standard-chess-games"

# 1) File layout: count and total size per month
api = HfApi()
files = [
    f for f in api.list_repo_tree(REPO, repo_type="dataset", recursive=True)
    if f.path.endswith(".parquet")
]
print(f"Parquet files total: {len(files)}")
print("First paths:", [f.path for f in files[:3]])

per_month = defaultdict(lambda: [0, 0])  # folder -> [n_files, bytes]
for f in files:
    folder = f.path.rsplit("/", 1)[0]
    per_month[folder][0] += 1
    per_month[folder][1] += f.size or 0

print("\nLast 6 months (folder, n_files, GB):")
for folder in sorted(per_month)[-6:]:
    n, size = per_month[folder]
    print(f"  {folder:40s} {n:4d} {size / 1e9:7.1f}")

# 2) Peek at the first rows of one file (streaming, no full download)
sample_file = files[-1].path
print(f"\nSample file: {sample_file}")
ds = load_dataset(
    "parquet",
    data_files=f"hf://datasets/{REPO}/{sample_file}",
    split="train",
    streaming=True,
)
for i, row in enumerate(ds):
    if i == 0:
        print("Columns:", list(row.keys()))
    print(f"\n--- row {i} ---")
    for k, v in row.items():
        if k in ("White", "Black"):  # don't print usernames
            continue
        print(f"  {k}: {str(v)[:300]}")
    if i == 2:
        break