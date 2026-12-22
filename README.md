# Planetesimal growth near 1 AU

This Python N-body simulation follows **2,000 equal-mass planetesimals** in a ring from **0.95 to 1.05 AU** around a solar-mass star for **20,000 years**. It compares how gas drag and a giant planet affect the formation of a protoplanet seed.

Undergraduate thesis by Muhammad Refan Haisar Abhiyasa, Institut Teknologi Sumatera (ITERA), 2026.

*N-Body Simulation of Protoplanet Formation with Nebular Gas Drag and a Giant Planet*

## Results

Let **m₀** be the initial mass of one planetesimal. A **protoplanet seed** is a body that reaches at least **10 m₀**. The seed time is the first recorded time the largest body meets this threshold. Diagnostics are normally sampled every 100 yr, so the reported times are estimates.

| Run | First protoplanet seed | Largest mass at 20,000 yr |
|---|---:|---:|
| S1 · Gravity only | 2,600 yr | 113 × m₀ |
| S2 · Gas drag | 1,300 yr | 48 × m₀ |
| S3 · Giant planet | No seed | 4 × m₀ |
| S4 · Gas drag and giant planet | No seed | 5 × m₀ |
| S4 · Gas drag at 20× nominal gas density and giant planet | 3,000 yr | 417 × m₀ |

All five rows use **velocity-dependent merging**. S2 reached the threshold earlier than S1, yet S1 ended with the larger body. In S4, a protoplanet seed appeared only in the higher-density run. The growth histories show behavior consistent with runaway growth in a single realization. A multi-seed study would be needed to measure variation across initial conditions.

## Run from a fresh clone

### 1. Clone the repository

Install Git and Python 3.12. The reference environment used Python 3.12.6 on Windows. Run all commands from the repository root after cloning.

```sh
git clone https://github.com/MRefanHA/planetesimal-nbody-thesis.git
cd planetesimal-nbody-thesis
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install and verify the dependencies

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m pip show pytreegrav
```

The pinned reference environment uses **pytreegrav 1.4.0** on Python 3.12.6. The original run logs recorded the pytreegrav version as `unknown`, so 1.4.0 is the version in the current thesis environment, not a confirmed historical run version. Check the `Version` line in the last command's output.

### 4. Check the setup and validate the model

```sh
python check_setup.py
python tests/test_validation.py
python run_scenarios.py --all --dry-run
```

The setup check runs a short simulation. Numba compilation can take time on the first run. Look for `Setup is good.` and `All validation tests passed.` The dry run prints the four configurations without integrating them. Only `gas_on` and `planet_on` should differ across the four main scenarios, apart from their names.

### 5. Run the four main scenarios

```sh
python run_scenarios.py --all --outdir results/main
```

Allow several hours per scenario, depending on hardware. To run one scenario, replace `--all` with `--scenario S1_gravity_only` or another ID from the table.

| Scenario ID | Gas drag | Giant planet |
|---|---|---|
| `S1_gravity_only` | Off | Off |
| `S2_gas` | On | Off |
| `S3_planet` | Off | On |
| `S4_gas_planet` | On | On |

Each run creates a timestamped folder under its output directory. Before resuming, back up the interrupted run and check its `parameters.json`. Repeat the original command with `--resume` and the same settings. The runner selects the newest checkpoint by scenario name, so keep different experiments in separate output directories.

### 6. Run the additional experiments

**Perfect merging** accepts every detected impact in all four scenarios.

```sh
python run_scenarios.py --all --merge-criterion always --outdir results/perfect
```

**Higher gas density** multiplies the nominal gas density by 20 in S2 and S4 and uses velocity-dependent merging.

```sh
python run_scenarios.py --scenario S2_gas --gas-boost 20 --outdir results/gas20
python run_scenarios.py --scenario S4_gas_planet --gas-boost 20 --outdir results/gas20
```

### 7. Generate the comparison table and figures

```sh
python -m planetesimal_sim.analysis results/main --list
python -m planetesimal_sim.analysis results/main
python -m planetesimal_sim.analysis_stacked results/main
```

The first command lists the runs. The other commands select the newest available run per scenario and write timestamped analysis and figure folders. Check that the final time in each `series.json` rounds to 20,000 yr before quoting the comparison. For the mass ratios above, divide the final `m_max_mearth` by its first value in the same series. The `Mmax/S1` column uses the final S1 mass as the denominator. Repeat with `results/perfect` or `results/gas20` for the additional experiments.

For the following commands, replace `RUN_S1` through `RUN_S4` with the full paths to the four timestamped run folders, in order. Quote paths containing spaces.

```sh
python -m planetesimal_sim.fig_ae_loglog RUN_S1 RUN_S2 RUN_S3 RUN_S4 --out fig_ae
python scripts/supervisor_checks.py RUN_S1 RUN_S2 RUN_S3 RUN_S4 --fig fig_initial
python inspect_run.py RUN_S1
```

The first command plots eccentricity against semimajor axis. The second compares the initial swarms, reports growth thresholds and counts, and plots the initial distributions. The third inspects abrupt changes and nearby impacts.

## Numerical method and reproducibility

- **Initial conditions.** The random seed is `20250904`. Both [SimConfig.seed](planetesimal_sim/config.py) and the [--seed argument](run_scenarios.py) set this default. [make_planetesimals](planetesimal_sim/ic.py) calls `np.random.default_rng(cfg.seed)`. The four main scenarios use the same initial swarm relative to the star.
- **Gravity.** [pytreegrav](https://github.com/mikegrudic/pytreegrav) computes mutual gravity with a Barnes–Hut tree at opening angle θ = 0.5. The [benchmark](logs/benchmarks_quick.log) measured a median relative force error of **7.4 × 10⁻⁴** against direct summation for the mutual forces. The code evaluates interactions with the star and giant planet directly.
- **Integration.** A kick–drift–kick leapfrog advances the system by approximately **0.00723 yr** per step, or 128 steps per orbit at 0.95 AU.
- **Collisions.** A swept-sphere test uses collision radii enlarged by **f = 6**. Velocity-dependent merging requires the relative impact speed to be strictly below the mutual escape velocity calculated from the physical radii. The code records rejected impacts without simulating fragmentation. The enlarged radii affect growth timescales.
- **Gas drag and giant planet.** Gas drag is quadratic in velocity relative to the gas. The giant planet has one Jupiter mass, an initial semimajor axis of 1.6 AU and an initial eccentricity of 0.05.

To reproduce the numerical benchmarks, choose the quick run or the full run. The full run includes the B4 timestep convergence test.

```sh
python benchmarks.py --quick --out benchmarks_quick.json
python benchmarks.py --out benchmarks.json
```

## Output and citation

Each run folder contains `config.json`, `environment.txt`, `initial_conditions.npz`, `series.json`, `collisions.json`, `snapshots/`, `checkpoint.npz` and `run_info.txt`. Analysis appends a record to `analyses.txt` in each input folder. The repository includes [benchmark and validation logs](logs/). Full simulation outputs are available from the author on request.

See the [VS Code guide](docs/SETUP_VSCODE.md) for editor setup and [CITATION.cff](CITATION.cff) for citation details. The code is released under the [MIT License](LICENSE).
