# Constraint Filter Photonics

This repository implements a PDE-based simulation of developmental constraint filtering for biological photonic crystal morphology. It models how dynamic, time-varying constraints (such as curvature bias and structural arrest) guide a phase-separating system toward specific optical topologies (e.g., lamellar, droplet, or bicontinuous networks).

## Overview

The core engine uses a Swift-Hohenberg-inspired free energy functional integrated via a semi-implicit pseudo-spectral method. The system is driven by a `ConstraintSchedule` that allows parameters to change over time, simulating the developmental stages of biological cells (e.g., butterfly wing scales).

Key features:
- **Fast 3D PDE Solver**: Semi-implicit spectral integration for stability.
- **Dynamic Schedules**: Define multi-stage developmental schedules (exploration → network bias → lock-in).
- **Topology Classification**: Automated metrics (structure factor, Euler proxy, connected components) to classify the final morphology.
- **Optical Proxies**: Estimate photonic properties from the resulting dielectric structure.

## Installation

We recommend using Miniconda to manage the environment.

```bash
# Clone the repository
git clone <repo-url>
cd constraint-filter-photonics

# Create the conda environment
conda env create -f environment.yml

# Activate the environment
conda activate cfp-env
```

## Quickstart

The easiest way to get started is to run the Jupyter notebooks in the `notebooks/` directory:

1. `01_quickstart.ipynb`: Runs a small 3D simulation comparing a static control schedule to a staged developmental schedule.
2. `02_inspect_topology.ipynb`: Analyzes the output of a run, computing structure factors and connected components.
3. `03_build_regime_map.ipynb`: Sweeps over parameter space to build a morphology regime map.

To launch Jupyter:
```bash
conda activate cfp-env
jupyter notebook
```

## Running Experiments

The `experiments/` directory contains scripts that reproduce the core scientific claims:

- **Experiment 1 (Static vs Staged)**: Demonstrates that a staged schedule (exploration → network bias → lock-in) produces a different topology than a static control with the same final parameters.
  ```bash
  python experiments/exp01_static_vs_staged.py
  ```

- **Experiment 2 (Order Matters)**: Shows that the sequence of developmental stages determines the final morphology.
  ```bash
  python experiments/exp02_order_matters.py
  ```

- **Experiment 3 (Lock-in Test)**: Verifies that late-stage arrest preserves topologies that would otherwise relax away.
  ```bash
  python experiments/exp03_lock_in_test.py
  ```

After running the experiments, you can generate the corresponding figures:
```bash
python figures/fig01_static_vs_staged.py
python figures/fig02_order_matters.py
python figures/fig03_lock_in_test.py
```
Figures will be saved to `outputs/figures/`.

## Testing

The repository includes a full suite of unit and smoke tests using `pytest`.

```bash
conda activate cfp-env
pytest tests/ -v
```

## Repository Structure

- `src/cfp/`: Core Python package.
  - `simulation/`: PDE solver, energy functionals, and integrators.
  - `constraints/`: Schedule and stage definitions.
  - `topology/`: Metrics, structure factor, and classification.
  - `optics/`: Optical proxy calculations.
  - `analysis/`: Plotting and summary tools.
  - `io/`: Saving and loading simulation data.
- `experiments/`: End-to-end experiment scripts.
- `figures/`: Scripts to generate publication-style figures.
- `notebooks/`: Interactive Jupyter notebooks.
- `tests/`: Unit and smoke tests.
- `configs/`: YAML configuration files (optional, for CLI usage).

## License

MIT License.
