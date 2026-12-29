# Pretrained token-geometry experiment

This directory preserves the original layer-by-layer evaluation code (`probe.py`), summary script (`summarize.py`), original numerical records, and manuscript Figure 5 plotting script. The evaluated checkpoints were:

- [state-spaces/mamba2attn-2.7b](https://huggingface.co/state-spaces/mamba2attn-2.7b), 64 blocks, attention indices 9, 18, 27, 36, 45, 56.
- [state-spaces/transformerpp-2.7b](https://huggingface.co/state-spaces/transformerpp-2.7b), 32 attention blocks.

Both use width 2560. The original run used Python 3.10.0, PyTorch 2.4.0+cu121, Mamba-SSM 2.2.4, FlashAttention 2.7.4.post1, Transformers 4.46.3, Tokenizers 0.20.3, Einops 0.8.2, NumPy 1.25.0, SciPy 1.13.0, and Matplotlib 3.8.4. Install the CUDA-compatible PyTorch build first and the matching CUDA wheels for Mamba-SSM and FlashAttention; see `requirements-gpu.txt`.

## Replay the original measurements

From this directory:

```bash
python summarize.py
python paper_fig5/plot_rank_depth.py
```

The plot script uses TeX Live, Computer Modern fonts, and `pdftocairo`. The original Figure 5 image and PDF are provided. The CSV files preserve 16 passages at the embedding and every block: 1,040 hybrid records (16 × 65) and 528 Transformer records (16 × 33). Each row contains the first and second singular values, their ratio, and the mean absolute off-diagonal pairwise cosine similarity of unit-normalized token representations.

## Recompute from checkpoints (GPU)

1. Obtain the checkpoints from the linked Hugging Face repositories, with their `config.json` and `pytorch_model.bin` files in the local directories `mamba2attn-2.7b/` and `transformerpp-2.7b/`. External checkpoint files are not redistributed here.
2. Obtain the raw WikiText-2 test split. The original inference script reads the raw text as `test.txt` and the corresponding tokenizer as `tokenizer.json`. Use the GPT-NeoX tokenizer employed by these checkpoints (see their model documentation). The original script selects the first 16 articles long enough to contain 256 tokens after tokenization, with no added special tokens. It writes `input_ids.json` with the selected token IDs.
For the raw WikiText-2 test Parquet and tokenizer file, the included CPU-only preparation helper recreates the exact text file and token selection, verifying all three original SHA-256 hashes before writing:

```bash
python -m pip install pyarrow==18.0.0 tokenizers==0.20.3
python prepare_inputs.py /path/to/raw.parquet /path/to/tokenizer.json
```

The helper was tested against the original experiment inputs on Oscar: all three checksums match, including the complete 16-by-256 token-ID array.

3. In a CUDA environment with sufficient GPU memory, run:

```bash
python probe.py mamba2attn-2.7b
python probe.py transformerpp-2.7b
python summarize.py
python paper_fig5/plot_rank_depth.py
```

The inference scripts overwrite the corresponding CSV outputs. BF16 and the original hook definitions are retained. Hardware and dependency changes can affect floating-point results. To distinguish the exact original input files from other versions, original SHA-256 checksums are provided in `input_checksums.sha256`. The exact upstream revision IDs were not recorded in the original experiment; the included measured CSVs and checksums identify the original evaluation.

No external dataset or tokenizer content is redistributed. See [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) and the model repositories for their respective dataset/model terms and attribution.
