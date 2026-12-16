<p align="center">
  <img src="logo.png" alt="SeqGrow logo" width="480"/>
</p>

# SeqGrow

**Sequential Hypothesis Testing for Constructive Neural Network Growth with Controlled False-Discovery Rate**

*Accompanying code for the research article by Mohamad Yamen Al-Mohamad, Ali Akbar Heydari, and Hossein Jabbari Khamnei (University of Tabriz).*

---

## 📖 Overview

This repository contains the official implementation of **SeqGrow**, a constructive neural-network growth procedure that treats the admission of each candidate hidden unit as a formal statistical hypothesis test.

Unlike existing constructive algorithms (e.g., Cascade-Correlation, GradMax) that implicitly test candidates against a fixed, uncorrected threshold, SeqGrow explicitly controls the **False-Discovery Rate (FDR)** of the entire growth trajectory using online-FDR control (the LORD algorithm).

## ⚠️ The Problem: The Multiple-Testing Trap in Network Growth

Constructive growth algorithms build networks incrementally, deciding one candidate hidden unit at a time whether to admit it. Fundamentally, this decision is a hypothesis test ($H_0: \gamma_k = 0$).

However, a full growth run evaluates *many* candidates in sequence. Testing each candidate at a fixed significance level (e.g., "add it if the correlation exceeds a threshold $\tau$") creates an uncorrected multiple-testing problem. Consequently, the expected number of spuriously admitted units grows linearly with the number of candidates considered, regardless of how many genuinely useful units actually exist.

## 💡 The SeqGrow Solution

SeqGrow prevents this unbounded false-discovery growth through two key mechanisms:

1. **Honest, Sample-Split Testing:** Each candidate is evaluated with a score/Wald-type test that is exact in finite samples. By fitting the already-admitted units on a training fold and testing the new candidate's incremental contribution on a disjoint holdout fold, we avoid the selection-adaptive bias that invalidates standard p-values.
2. **Online FDR Control (LORD):** Instead of a fixed threshold, SeqGrow dynamically adjusts the significance level for each candidate using the [LORD algorithm](https://arxiv.org/abs/1502.06197) (Javanmard & Montanari, 2018). The threshold tightens after a run of rejections and receives a partial "wealth refund" after confirmed admissions, keeping the cumulative FDR near the target level regardless of stream length.

## 📊 Headline Result: FDR Control vs. Stream Length

Empirical false-discovery rate as the number of null (spurious) candidate hidden units in the stream grows, at a target FDR of $\alpha = 0.10$:

| # Null Candidates | Naive (fixed $\alpha$) | SeqGrow (LORD) |
|---:|---:|---:|
| 5   | 0.087 | **0.043** |
| 50  | 0.623 | **0.123** |
| 100 | 0.828 | **0.089** |
| 300 | 0.917 | **0.067** |

While naive fixed-threshold testing's FDR grows essentially unboundedly with stream length, **SeqGrow's FDR stays near the target** regardless of how many candidates are considered. See `results/experiments/experiment_B.png` after running the reproduction script, or Figure 8 in the accompanying article.

**Crucial Caveats:** As detailed in the article's Discussion section, this guarantee is not unconditional. It degrades if candidate features are correlated with the true signal (violating the approximate null-cleanliness assumption — see `experiment_E.csv`), and statistical power is sensitive to the arrival order of the candidates (`experiment_F.csv`). These limitations are reported deliberately to define the boundaries of the method.

---

## 📂 Repository Structure

```text                     # Core package (no I/O side effects)
  core.py                     # ReLU, honest p-value test, LORD, grow()
  data.py                     # Synthetic data generator + real diabetes dataset loader
  metrics.py                  # Power / FDR evaluation against ground truth
 
  run_simulations.py          # Simulations 1-2 (p-value calibration, K_true sensitivity)
  run_experiments.py          # Experiments A-G (stream-length sweep, calibration,
                              #   effect-size sweep, adversarial leakage, order
                              #   sensitivity, Bonferroni comparison)
  run_real_data_case_study.py # Real-data case study (diabetes dataset, nested CV)
  reproduce_all.py            # Runs everything above, in order
 
  test_core.py                # Sanity tests for the core package

results/                      # Output CSVs and PNGs land here (git-ignored by default) 
```

## 🛠️ Installation

```bash
git clone https://github.com/yamenetoo/seqgrow.git
cd seqgrow
pip install -r requirements.txt
```

## 🚀 Quick Start

Run the following example from the parent directory of the cloned `seqgrow` folder (or place that parent directory on your Python import path). The repository root is the Python package; no packaging configuration is currently included.

You can use the package directly in your own Python scripts:

```python
from seqgrow import make_synthetic_dataset, grow, evaluate

# 1. Generate a synthetic dataset with 3 true units and 50 null units
ds = make_synthetic_dataset(seed=0, K_true=3, K_null=50)
X_tr, X_te = ds.X[ds.train_idx], ds.X[ds.test_idx]
y_tr, y_te = ds.y[ds.train_idx], ds.y[ds.test_idx]

# 2. Run the SeqGrow procedure
admitted = grow(X_tr, X_te, y_tr, y_te, ds.cand_w, ds.cand_b,
                procedure="seqgrow", alpha=0.10)

# 3. Evaluate against ground truth
metrics = evaluate(admitted, ds.is_true, ds.K_true)
print(metrics)
# Output: {'n_admitted': ..., 'power': ..., 'fdr': ...}
```

## 🔄 Reproducing the Article's Results

To reproduce all simulations, experiments, and the real-data case study from the paper:

```bash
python reproduce_all.py
```

This runs, in order: the two Monte Carlo simulations validating the theoretical properties, the seven scenario-driven experiments, and the real-data case study (diabetes progression). Results (CSVs + figures) are written to the `results/` directory. *Note: this takes a few minutes on a standard laptop CPU.*

To run specific components individually:

```bash
python run_simulations.py
python run_experiments.py
python run_real_data_case_study.py
```

To run the package sanity tests:

```bash
python -m pytest test_core.py
```

---

## 📚 Citation

If you use this code or build upon the SeqGrow methodology, please cite the accompanying article:

**Sequential Hypothesis Testing for Constructive Neural Network Growth with Controlled False-Discovery Rate**
*Mohamad Yamen Al-Mohamad, Ali Akbar Heydari, Hossein Jabbari Khamnei*
University of Tabriz, 2026.

```bibtex
@article{almohamad2026seqgrow,
  title={Sequential Hypothesis Testing for Constructive Neural Network Growth with Controlled False-Discovery Rate},
  author={Al-Mohamad, Mohamad Yamen and Heydari, Ali Akbar and Jabbari Khamnei, Hossein},
  year={2026},
  publisher={University of Tabriz}
}
```

## 📄 License

This project is licensed under the MIT License — see the `LICENSE` file for details.

## Compare statistical approaches to network growth

- [sup-score-growth](https://github.com/yamenetoo/sup-score-growth) — Sup-score tests calibrated by multiplier bootstrap.
- [fst-architecture-selection](https://github.com/yamenetoo/fst-architecture-selection) — Fixed-sequence tests with family-wise error control.
- [Artificial-Neural-Network-Analysis-Using-Statistical-Approaches](https://github.com/yamenetoo/Artificial-Neural-Network-Analysis-Using-Statistical-Approaches) — Analysis and pruning of trained networks.

If this research is useful to you, consider starring the repository to bookmark it. Feedback and reproducible issue reports are welcome.
