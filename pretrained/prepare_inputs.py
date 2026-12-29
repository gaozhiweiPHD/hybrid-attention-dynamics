"""Reconstruct and verify the exact input selection without a GPU."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="Raw WikiText-2 test parquet")
    parser.add_argument("tokenizer", type=Path, help="GPT-NeoX tokenizer.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()

    text = "\n".join(pq.read_table(args.parquet).column("text").to_pylist())
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    articles = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("= ") and line.endswith(" =") and not line.startswith("= ="):
            articles.append([])
        elif articles and line and not line.startswith("="):
            articles[-1].append(line)
    passages = []
    for article in articles:
        ids = tokenizer.encode(" ".join(article), add_special_tokens=False).ids
        if len(ids) >= 256:
            passages.append(ids[:256])
        if len(passages) == 16:
            break
    if len(passages) != 16:
        raise ValueError("Expected sixteen passages of at least 256 tokens")
    files = {"test.txt": text.encode("utf-8"),
             "tokenizer.json": args.tokenizer.read_bytes(),
             "input_ids.json": json.dumps(passages).encode("utf-8")}
    expected = {name: digest for digest, name in
                (line.split() for line in (ROOT / "input_checksums.sha256").read_text().splitlines())}
    mismatches = [name for name, data in files.items()
                  if hashlib.sha256(data).hexdigest() != expected[name]]
    if mismatches:
        raise ValueError("Input checksums do not match the original experiment: " + ", ".join(mismatches))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.output_dir / name).write_bytes(data)
        print(f"{name}: original SHA-256 verified")
    print("Verified 16 passages x 256 tokens.")


if __name__ == "__main__":
    main()
