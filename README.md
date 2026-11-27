# RAN-JAES: Cost-Aware Staged Selection of Encoding–Ansatz Configurations for Variational Quantum Classifiers

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Paper](https://img.shields.io/badge/paper-Quantum%20Machine%20Intelligence-blue)

Official code and data repository for the paper:

> **Cost-Aware Staged Selection of Encoding–Ansatz Configurations for Variational Quantum Classifiers: A Compute-Matched Benchmark under Gate Budgets, Routing and Noise**
>
> Karampudi Koteswara Rao, Adari Sandhya Saraswathi
> Aditya University, Surampalem, Rajahmundry, Andhra Pradesh, India
>
> Submitted to *Quantum Machine Intelligence* (Springer).

---

## Overview

RAN-JAES is a multi-stage protocol for selecting the encoding circuit and variational ansatz of a quantum classifier under a **fixed two-qubit (CX) gate budget**, with:

- a **routing-aware budget** — CX gates are counted *after* routing to a line coupling map (Qiskit SABRE), so selected circuits do not silently violate the budget on real hardware;
- a **gate penalty** in the selection objective that trades a negligible amount of accuracy for substantially fewer CX gates;
- **successive halving** to screen many candidates cheaply and train only the most promising finalists;
- **noise-aware final evaluation** of only the finalists, so noisy (density-matrix) simulations are charged only where they matter.

Everything is benchmarked on a **shared cost model** (units of "full trainings") against random, Bayesian, evolutionary and training-free proxy search, plus exhaustive search and an oracle upper bound, using paired statistics on exactly equal compute.

### Why this matters

- Search methods are rarely compared on **equal compute with a common simulator**.
- Few architecture-search methods account for **routing overhead** when enforcing a hardware budget.
- The paper quantifies *when* each ambitious component (joint encoding+ansatz search, noise-aware selection) is actually worth its cost — and when it is not.

## Headline results (4-qubit study, 68 candidates)

| Finding | Number |
| --- | --- |
| Staged selection vs. random / Bayesian / evolutionary at M = 4 trainings | **+1.5 to +4.9 accuracy points** (Holm-corrected p < 0.05) |
| All search methods vs. exhaustive search at M ≥ 16 trainings | within **0.7 points** |
| CX-gate reduction from the gate penalty (β = 0.05) | **6–26%** at a maximum accuracy cost of **0.4 points** |
| Additional CX reduction from routed (post-routing) budgets | **18–34%** with accuracy change ≤ 0.005 |
| Noise-aware selection becomes beneficial | only at ≈ **40×** baseline amplitude damping (+13.5 points at CX decay 0.20; +23.9 at 0.40) |
| Anti-default gap: fixed ZZ1 + RA2 vs. validation-based selection | **0.62 → 0.92–0.93** test accuracy |
| Encoding vs. ansatz vs. interaction share of validation-accuracy variance | 54.1% / 15.1% / 7.2% (two-way ANOVA) |

Honest baseline: a tuned classical RBF SVM / logistic regression on the same features reaches 0.955 / 0.958 — the paper reports this gap openly.

## The RAN-JAES protocol

Given a pool of candidates c (encoding + ansatz + repetitions/entanglement), a routed CX budget B, and a total budget of M full trainings:

1. **Filter** — discard candidates whose routed CX count exceeds B (`F(B) = {c : g2_rt(c) ≤ B}`). No training cost.
2. **Screen** — train n0 = min(|F|, 2M) candidates for 75 objective evaluations (0.25 units each); keep the top k = floor(n0/3) by validation accuracy, ties broken by fewer CX gates.
3. **Train and evaluate finalists** — continue finalists for 300 evaluations (0.75 units); evaluate each finalist under ideal and noisy conditions.
4. **Select** — output argmax of the robust objective `J(c) = S(c) − β · g2_rt(c)/B`, where `S(c)` averages validation accuracy over ideal + noisy scenarios (β = 0.05). Test once.

Total cost ≈ 0.5·n0 + k·K·τ units, versus |F| + |F|·K·τ for exhaustive search — at 6 qubits (where one noisy density-matrix evaluation costs τ = 0.63 full trainings) evaluating only the k finalists instead of the whole pool cuts the noisy-evaluation cost by roughly two thirds.

## Repository structure

```
RAN-JAES/
├── ran_jaes_code/          # all source code (Python)
│   ├── qsim.py             # exact NumPy statevector + density-matrix simulator
│   ├── qsim_n.py           # n-qubit noisy simulation (depolarizing, amplitude damping)
│   ├── test_sim.py         # validation of the simulator against Qiskit
│   ├── run_bench.py        # 4-qubit benchmark on the development tasks (2,720 runs)
│   ├── run_v2.py           # full run with noise scenarios (outputs v2_n4.csv / v2_n6.csv)
│   ├── run_stress.py       # strong-noise stress tests on saved parameters
│   ├── eval_extreme.py     # extreme noise sweep (outputs extreme_n4.csv)
│   ├── routing.py          # SABRE routing to a line coupling map (outputs routing.json)
│   ├── search_sim.py       # compute-matched comparison of search strategies
│   ├── search_stats.py     # paired statistics for the search comparison
│   ├── analysis.py         # results analysis
│   ├── analysis_v2.py      # analysis of the v2 runs
│   ├── analysis_stress.py  # stress-test analysis
│   ├── analysis_tag.py     # per-family tagging/analysis
│   └── extra.py            # auxiliary utilities
├── v2out_n4.json           # per-candidate training results, 4 qubits (68 candidates)
├── v2out_n6.json           # per-candidate training results, 6 qubits (25 candidates)
├── v2sel_n4.csv            # selection data, 4 qubits
├── v2sel_n6.csv            # selection data, 6 qubits
├── v2paired_n4.csv         # pairwise strategy comparisons, 4 qubits
├── v2paired_n6.csv         # pairwise strategy comparisons, 6 qubits
├── selection_results.csv   # selected configurations and outcomes
├── routing.json            # post-routing CX counts per candidate
└── analysis_out.json       # aggregated analysis output
```

## Experimental setup

- **Candidate pool (4 qubits):** 5 non-DRU encodings (ANG, ZF1, ZF2, ZZ1, ZZ2) × 12 ansätze (RA, ESU2, SEL, CRY at r = 1, 2, 3) + 2 data-re-uploading encodings (DRU2, DRU3) × 4 blocks = **68 candidates** (3–30 logical CX gates).
- **Candidate pool (6 qubits):** ANG, ZF1, ZZ1 × 7 ansätze + DRU2 × 4 blocks = **25 candidates**.
- **Gate budgets:** B1 = 6, B2 = 12, B3 = 24 routed CX gates.
- **Datasets (scikit-learn built-ins):** Iris (versicolor vs. virginica), Wine (cultivar 2 vs. 3), Breast Cancer Wisconsin (malignant vs. benign), Digits (3 vs. 5); three withheld replication tasks: digits 4 vs. 9, digits 1 vs. 8, wine 1 vs. 2. Stratified 50/25/25 splits; standardization → PCA → min-max scaling to [0, π] fitted on training data only.
- **Training:** COBYLA, 300 objective evaluations, cross-entropy on ⟨Z0⟩, parameters uniform in [−π, π]; predictions from 1024 shots.
- **Noise (synthetic, applied at evaluation only):** depolarizing (p2 ∈ {0.005, 0.01, 0.02}), amplitude damping (a2 ∈ {0.005, 0.01, 0.02} on CX), routed depolarizing (effective error scaled by the routing overhead), 1% readout error; a strong-noise sweep up to p2 = 0.30 and CX decay 0.40.
- **Search baselines (simplified re-implementations):** random search; Bayesian optimization (30 Extremely Randomized Trees + UCB acquisition); evolutionary search (non-dominated parents on robust score and CX); training-free expressibility proxy (KL divergence of the fidelity distribution from the Haar distribution); exhaustive search; oracle upper bound.

## Requirements

- Python 3.12.3
- NumPy 2.4.4
- SciPy 1.17.1
- scikit-learn 1.8.0
- Qiskit 2.6.0 (validation and SABRE routing)

```bash
pip install numpy scipy scikit-learn qiskit
```

No GPU is required; all simulations run on CPU (training ≈ 1.0 s per candidate at 4 qubits and 1.6 s at 6 qubits per CPU core; a noisy evaluation costs 0.04× / 0.63× a training run per noise setting respectively).

## Reproducing the results

Suggested pipeline order:

```bash
cd ran_jaes_code

python test_sim.py      # verify the simulator against Qiskit (agreement ~2e-16)
python run_bench.py     # 4-qubit benchmark, 68 candidates x 4 tasks x 10 splits
python run_v2.py        # full noisy runs (ideal + depolarizing + damping + routed)
python routing.py       # post-routing CX counts on the line coupling map
python eval_extreme.py  # strong-noise sweep on saved parameters
python search_sim.py    # compute-matched search comparison
python analysis_v2.py   # regenerate the tables and statistics
```

The committed CSV/JSON files at the repository root are the exact outputs used in the paper, so every table and figure can be re-derived from the data alone without re-running the simulations. Full re-runs reproduce every saved row exactly.

## Verification and reproducibility

- Statevectors of all 68 circuits agree with Qiskit to **2e-16** (4 qubits) and **3e-16** (6 qubits).
- Library circuits (ZZFeatureMap, RealAmplitudes, EfficientSU2) match Qiskit to within a global phase with identical CX counts.
- Depolarizing and amplitude-damping channels reproduce analytic single-gate values; noiseless density matrices match statevectors.
- Deterministic re-runs match all saved rows exactly.

## Citation

If you use RAN-JAES or the benchmark protocol in your research, please cite the paper:

```bibtex
@article{ranjaes2026,
  title   = {Cost-Aware Staged Selection of Encoding--Ansatz Configurations for
             Variational Quantum Classifiers: A Compute-Matched Benchmark under
             Gate Budgets, Routing and Noise},
  author  = {Koteswara Rao, Karampudi and Sandhya Saraswathi, Adari},
  journal = {Quantum Machine Intelligence (Springer)},
  note    = {Submitted},
  year    = {2026}
}
```

(The entry will be updated with the final volume/article number and DOI upon acceptance.)

## License

This repository is released under the MIT License — see [LICENSE](LICENSE).

## Contact

- Karampudi Koteswara Rao — koteswararao8534@gmail.com
- Adari Sandhya Saraswathi — sandhyasaraswathi7@gmail.com
