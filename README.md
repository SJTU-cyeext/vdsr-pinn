# VDSR-PINN

Code and numerical results for *A first-order variational PINN with directional stress reconstruction for local slope stability assessment under rainfall*.

## Reproduce results

Requires Python 3.10+. Download [paper_data.zip](https://github.com/SJTU-cyeext/vdsr-pinn/releases/download/v1.0.0/paper_data.zip) and extract it beside this repository as `../paper_data/`, containing `manifest.json`.

```bash
python -m pip install -e .
python -m vdsr check-data --data-root ../paper_data
python -m vdsr reproduce --data-root ../paper_data --output results/replayed
```

This evaluates 45 principal and 30 hydraulic-input comparison models without training or solving FEM. Compare the output CSV/JSON files with `reference_results/`. Each output directory must be new.

## Train a mechanical model

```bash
python -m pip install -e ".[train]"
python -m vdsr train --config configs/end_storm_vdsr.json \
  --data-root ../paper_data --seed 3101 --output runs/end_storm_vdsr_3101
```

The configurations specify 2000 Adam updates and at most 200 L-BFGS iterations. The principal study uses three methods, loading states of 0, 7.5 and 15 h, and seeds 3101–3105, all under the same fixed hydraulic model. Paired-input configurations require `--allow-diagnostic` and remain separate from the principal comparison. For individual mechanical or hydraulic predictions, run `python -m vdsr --help`.

## Files and data

- `src/vdsr/`: numerical models, training, stress reconstruction, LFS and assessment.
- `configs/`: fixed run configurations.
- `reference_results/`: accuracy, increments, same-network stresses, hydraulic-input comparisons and per-seed results.
- Separate `paper_data/`: checkpoints, hydraulic parameters, physical inputs, FEM references, optimizer histories and statistics; `manifest.json` records hashes and file roles.

Data use SI units. Stress is tension-positive, ordered `(xx, zz, xz)`; material side 0 is lower clay and 1 is upper sandy loam. `pre_storm` is the end of antecedent infiltration. `same_head_fem` is FEM mechanics under the PINN hydraulic loading; `full_fem` uses FEM hydraulics and mechanics. No FEM displacement, stress or LFS is a mechanical training label.

Mechanics uses FP64; stored FP32 hydraulic parameters are evaluated in FP64 for loading. The recorded training environment used Python 3.12.3, JAX `0.10.0.dev20260415+c98e1bb97`, Optax 0.2.8 and SciPy 1.17.1. Saved-model reproduction needs NumPy only; retraining trajectories and timings can vary across environments.

The package includes mechanical training and evaluation of fixed hydraulic networks. The original hydraulic training framework and FEM solver are not included. Upstream JAXPI/PirateNet source is excluded because its Penn license restricts redistribution. Citation metadata are in `CITATION.cff`.
