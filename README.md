# Prediction Deviation Sets in Dynamical Systems

An introductory self-study project exploring where prediction errors occur in dynamical systems and whether the uncertainty-generating region stays invariant over time.

## Tools & Workflow
- **Lean 4 + Mathlib (`PredictionDeviation.lean`):** Formalization of the one-step error propagation inequality, backward threshold inclusion, and exact invariance under commutation.
- **Python + NumPy (`experiments.py`):** High-resolution numerical verification on the circle doubling map ($N = 10^6$) and Hénon attractor.
- **LuaLaTeX (`Acikgoz_Intuitive_Note_Dynamical_Systems.pdf`):** 5-page intuitive note with vector geometric diagrams.
- **HTML5 Canvas + Tailwind (`index.html`):** Self-contained GitHub Pages interactive lab.

## Contents
- `index.html` — Live GitHub Pages site with interactive simulator and code viewer (Python & Lean 4).
- `PredictionDeviation.lean` — Lean 4 + Mathlib formal proof file.
- `experiments.py` — Reproducible Python verification script.
- `Acikgoz_Intuitive_Note_Dynamical_Systems.pdf` — 5-page illustrated note.

## Publish on GitHub Pages
1. Upload all files to your public GitHub repository (`prediction-deviation-sets`).
2. Enable **Settings -> Pages -> Deploy from a branch -> main / (root)**.
3. Visit `https://acikgozibrahim032-hub.github.io/prediction-deviation-sets/`.

*Author: Ibrahim Acikgoz (`acikgozibrahim032@gmail.com`). Transparency note: The core mathematical idea and geometric framing are my own; AI tools assisted with Lean 4 drafting, Python verification scripts, LaTeX typesetting, and web visualization.*
