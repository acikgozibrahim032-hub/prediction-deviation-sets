# Prediction Deviation Sets in Dynamical Systems

An introductory self-study project exploring where prediction errors occur in dynamical systems and whether the uncertainty-generating region stays invariant over time.

## Verified Lean 4 + Mathlib Formalization (`PredictionDeviation.lean`)

Compiled with **zero errors and zero `sorry`** (Lean `v4.36.0` + Mathlib):

| Theorem / Lemma | Statement Summary |
|---|---|
| `error_propagation` | **1-step global bound:** $e(\Phi(x)) \le L \cdot e(x) + \delta(x)$ for $L$-Lipschitz $\Phi$. |
| `backward_inclusion` | **Global backward inclusion:** $\Phi^{-1}(D_\eta) \subseteq D_{(\eta - \varepsilon)/L}$ when $\delta(x) \le \varepsilon$ and $L > 0$. |
| `exact_comm_backward` | **Exact commutation:** $f \circ \Phi = \Phi \circ f \implies (f(x) = \Phi(x) \to f(\Phi(x)) = \Phi(\Phi(x)))$. |
| `exact_comm_injective_iff` | **Injective exact invariance:** $f(\Phi(x)) \ne \Phi(\Phi(x)) \iff f(x) \ne \Phi(x)$ for injective $\Phi$. |
| `n_step_error_propagation` | **$n$-step global bound (induction):** $e(\Phi^{[n]}(x)) \le L^n e(x) + \sum_{k=0}^{n-1} L^{n-1-k} \delta(\Phi^{[k]}(x))$ for $L \ge 0$. |
| `local_error_propagation` | **1-step local bound:** $e(\Phi(x)) \le L(x) \cdot e(x) + \delta(x)$ for point-dependent expansion $L(x)$. |
| `local_backward_inclusion` | **Local transition strip inclusion:** $\Phi^{-1}(D_\eta) \subseteq \{x \mid e(x) > (\eta - \varepsilon)/L(x)\}$. |
| `local_n_step_error_propagation` | **$n$-step local orbit bound:** $e(\Phi^{[n]}(x)) \le (\prod_{j<n} L(\Phi^{[j]}(x))) e(x) + \sum_{k<n} (\prod_{j=k+1}^{n-1} L(\Phi^{[j]}(x))) \delta(\Phi^{[k]}(x))$. |
| `exact_comm_preimage_subset` | **Preimage inclusion:** $\Phi^{-1}(D) \subseteq D$ for $D = \{x \mid f(x) \ne \Phi(x)\}$ under exact commutation. |
| `exact_comm_measure_invariance` | **Measure-preserving invariance modulo zero:** $\mu(D \triangle \Phi^{-1}(D)) = 0$ on a finite measure space when $\Phi$ is $\mu$-measure-preserving and $f \circ \Phi = \Phi \circ f$. |

## Empirical Theory Study: Global $L$ vs. Local $L(x)$ (`experiments/theory_model_study.py`)

We trained polynomial Ridge regression predictors $f \approx \Phi$ on three canonical chaotic systems (8,000 test orbit points, horizons $n = 1 \dots 10$, total runtime ~6 s on CPU) and compared global Lipschitz bounds ($L$) against local Jacobian-norm bounds ($L(x)$ along the segment $[f(x), \Phi(x)]$):

| System | $L_{\text{global}}$ | $\overline{L}(x)$ | Violations ($n=1\dots10$) | Median Tightness Ratio $B_{\text{glob}}/B_{\text{loc}}$ ($n=1 / 5 / 10$) | Transition Strip at $q_{75}$: $\mu(\text{entry}) \le \mu(S_\eta^{\text{loc}}) \le \mu(S_\eta^{\text{glob}})$ |
|---|---:|---:|---:|---:|---|
| **Logistic Map ($r=4$)** | 4.23 | 2.61 | **0.0%** | **1.19x / 15.11x / 450.37x** | $0.2074 \le 0.6165 \le 0.7157$ (1.16x smaller) |
| **Hénon Map ($a=1.4, b=0.3$)** | 3.74 | 2.24 | **0.0%** | **1.29x / 10.46x / 195.96x** | $0.2031 \le 0.6439 \le 0.7134$ (1.11x smaller) |
| **Lorenz System (RK4, $\Delta t=0.01$)** | 1.13 | 1.04 | **0.0%** | **1.07x / 1.34x / 1.79x** | $0.0168 \le 0.0766 \le 0.0998$ (1.30x smaller) |

**Key findings:**
- **Zero bound violations:** Both global and local 1-step and $n$-step bounds hold with 0.0% empirical violation across all systems and horizons.
- **Exponential multi-step tightening:** Because strongly stretching maps (Logistic, Hénon) spend most of their invariant measure away from the worst-case Jacobian extremum, replacing $L^n$ with the orbit product $\prod_{j<n} L(\Phi^j(x))$ tightens the 10-step bound by **450x** on Logistic and **196x** on Hénon.
- **Sharper transition strips $S_\eta$:** Using $L(x)$ shrinks the predicted transition strip measure $\mu(S_\eta)$ by **11%–30%** at the 75th-percentile threshold while strictly containing the true entry set $\Phi^{-1}(D_\eta) \setminus D_\eta$.

Full numerical metrics are saved in [`results/theory_study.csv`](results/theory_study.csv), with figures in:
- [`figures/one_step_bounds.png`](figures/one_step_bounds.png)
- [`figures/multistep_error_growth.png`](figures/multistep_error_growth.png)
- [`figures/transition_strip_comparison.png`](figures/transition_strip_comparison.png)

## Reproduction Commands

### 1. Lean 4 + Mathlib Verification
```bash
# Always fetch prebuilt Mathlib oleans first (avoids compiling Mathlib from scratch)
lake exe cache get
lake build
```

### 2. Python Empirical Theory Study
```bash
python3 -m venv .venv --system-site-packages
.venv/bin/pip install scikit-learn "numpy<2"
.venv/bin/python experiments/theory_model_study.py
```

### 3. Original Doubling Map & Hénon Check
```bash
python3 experiments.py
```

## Contents
- `PredictionDeviation.lean`, `lakefile.toml`, `lean-toolchain` — Lean 4 + Mathlib formal proofs and Lake project configuration.
- `experiments/theory_model_study.py` — Lightweight CPU-only empirical study comparing global $L$ vs. local $L(x)$ bounds.
- `results/theory_study.csv` — Numerical metrics across all three dynamical systems and horizons $n = 1 \dots 10$.
- `figures/` — Publication-ready comparison plots (`one_step_bounds.png`, `multistep_error_growth.png`, `transition_strip_comparison.png`).
- `experiments.py` — Original high-resolution circle doubling map ($N = 10^6$) and Hénon attractor script.
- `Acikgoz_Intuitive_Note_Dynamical_Systems.pdf` — 5-page illustrated note.
- `index.html` — Live GitHub Pages site with interactive simulator and code viewer.

## Publish on GitHub Pages
1. Upload all files to your public GitHub repository (`prediction-deviation-sets`).
2. Enable **Settings -> Pages -> Deploy from a branch -> main / (root)**.
3. Visit `https://acikgozibrahim032-hub.github.io/prediction-deviation-sets/`.

*Author: Ibrahim Acikgoz (`acikgozibrahim032@gmail.com`). Transparency note: The core mathematical idea and geometric framing are my own; AI tools assisted with Lean 4 drafting, Python verification scripts, LaTeX typesetting, and web visualization.*
