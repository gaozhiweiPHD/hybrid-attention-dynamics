# Hybrid attention dynamics with recurrent memory

Reproducibility code accompanying **Mitigating Rank Collapse in Self-Attention Dynamics with Recurrent Memory**, by Zhiwei Gao, Yuan Chen, and George Em Karniadakis.

## Numerical experiments

The gated-delta script reproduces the three-token equilibrium curve, local trajectories, phase diagram, great-circle basin classification, and critical scaling. It also recomputes the five-token trajectories and checks their limiting ranks and residuals.

The five-token numerical and plotting sources are included. The `pretrained/` directory contains the original pretrained-model evaluation and Figure 5 plotting code, the original per-passage and per-layer records, and instructions for obtaining external inputs.

## Installation

The numerical workflow was tested with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/requirements.txt
```

## Reproduction

Run the script from the repository root:

```bash
python scripts/generate_delta_figures.py
```

The script determines the repository root from its own location, so it can also be launched from another working directory. Keep it in the `scripts/` directory.

No external dataset, GPU, or TeX installation is needed for this numerical workflow.

## Five-token experiment

The `five_token/` directory contains the original model and numerical solver,
and the two plotting functions used for the retained trajectory and convergence
figures. Earlier two-token phase and residual-layer experiments from the source
archive were excluded because they are not used in the current manuscript.
The original computation script was adjusted to initialize its verification
report independently of those removed experiments.

Recompute and replot:

```bash
python five_token/code/compute_cases.py
python five_token/code/plot_figures.py
```

The numerical solver integrates the common five-token initial condition for
alpha = 0, 0.405, and 1. The resulting limiting ranks are 1, 2, and 1.
The hybrid second singular value is approximately 0.12549359001812924.
The terminal states and singular values from the new run match the recovered
original numerical arrays to machine precision (zero difference in the
current environment). The original reference values are retained as
`five_token/original_reference.json`.

Outputs are saved in `five_token/data/`, `five_token/figures/` and
`five_token/verification.json`.

## Generated files

Outputs are written to `figures/` and `data/`.

- `delta_equilibrium_sphere.pdf` and its PNG preview: equilibrium curve and local trajectories.
- `delta_phase_transition.pdf` and its PNG preview: equilibrium branches and great-circle basins.
- CSV files: equilibrium samples, integrated trajectories, phase boundaries, branch values, and critical-scaling measurements.
- `delta_circle_basins.npz`: sampled initial angles and basin classifications.
- `delta_five_token_alpha_*.npz`: full-recurrence trajectories and limiting states.
- `numerical_validation.json`: numerical consistency checks and dependency versions.

## Configuration and checks

The three-token example uses `n = d = k = 3`, `x1 = x2 = e1`, and `beta = 1`. Its memory rule is

```text
A(x) = 0.8 * (I - delta(x) * x * x.T)
delta(x) = 0.5 - 0.3 * tanh(2 * x[1])
b(x) = delta(x)
```

Here `x[1]` denotes the second coordinate. The sphere plot uses `alpha = 0.405`; the phase plot varies alpha in the same model.

The script checks the scalar reduction against the full matrix recurrence, finite-difference directional derivatives, independently computed fold locations, Cartesian and angular trajectories, basin classifications, and five-token diagonal stability spectra. Randomized consistency checks use seed `2941`.

In the tested environment, a full run with one numerical thread took approximately 11 seconds and used approximately 130 MiB of memory. All assertions passed. Reference values from that run are:

| Quantity | Value |
| --- | ---: |
| Fold parameter | 0.3845790255940835 |
| Antipodal threshold | 0.43206476094987667 |
| Hybrid five-token second singular value | 0.12549359001813315 |

The script and the generated validation report specify the numerical settings. Small floating-point differences across environments are expected.

## Pretrained-model experiment (Figure 5)

The original evaluation records and plotting script are in `pretrained/`. The two checkpoints are `state-spaces/mamba2attn-2.7b` and `state-spaces/transformerpp-2.7b`; evaluation uses 16 WikiText-2 passages, each containing 256 tokens.

To recompute the numerical summaries from the included CSV records without needing a GPU:

```bash
cd pretrained
python summarize.py
python paper_fig5/plot_rank_depth.py
```

The latter command requires TeX Live and `pdftocairo` in addition to NumPy and Matplotlib. The original Figure 5 PDF and PNG are included for inspection. For instructions to run the actual pretrained models, see [pretrained/README.md](pretrained/README.md).

The repository does not redistribute external model checkpoints, tokenizers, the text dataset, pretrained-model input token IDs, or platform-specific compiled dependencies. Exact input checksums are recorded to facilitate independent verification.

## Authorship and citation

Zhiwei Gao and Yuan Chen contributed the ideas, mathematical analysis, manuscript preparation, and implementation. George Em Karniadakis contributed supervision, funding acquisition, and manuscript revision.

Citation metadata is provided in `CITATION.cff`. This repository accompanies the manuscript; no journal acceptance or DOI is asserted. The independently verified numerical reference reports are retained in `reference/`.


## Verification on Oscar

The CPU numerical scripts were also rerun on Oscar with Python 3.10.0, NumPy 1.25.0, SciPy 1.13.0, and Matplotlib 3.8.4; the five-token limiting ranks are 1, 2, and 1. The original pretrained CSV summaries were regenerated and matched the original summary text exactly. The input-preparation helper reproduced the exact original token IDs, tokenizer, and test text as checked by SHA-256. The GPU checkpoint inference was not rerun during this repository preparation.
