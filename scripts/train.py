"""Train a chess GPT from a YAML config. Usage: python scripts/train.py configs/<name>.yaml"""
import argparse

import yaml

from chessgpt.train import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    with open(args.config) as f:
        train(yaml.safe_load(f))