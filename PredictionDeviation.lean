import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Tactic.Linarith

/-!
# Prediction Deviation Sets in Dynamical Systems (Lean 4 Formalization)

Formal proof of the one-step error propagation inequality and backward/invariance
results for prediction deviation sets on a metric space.
-/

variable {X : Type*} [MetricSpace X]

/-- Pointwise prediction error between predictor `f` and true evolution `Φ`. -/
def predError (Φ f : X → X) (x : X) : ℝ :=
  dist (f x) (Φ x)

/-- Pointwise commutator (order gap) between `f` and `Φ`. -/
def commGap (Φ f : X → X) (x : X) : ℝ :=
  dist (f (Φ x)) (Φ (f x))

/-- Threshold prediction deviation set `D_η = {x | e(x) > η}`. -/
def devSet (Φ f : X → X) (η : ℝ) : Set X :=
  {x | predError Φ f x > η}

/-- **Theorem 1 (One-Step Error Propagation):**
If `Φ` is `L`-Lipschitz, then `e(Φ(x)) ≤ L * e(x) + δ(x)` for every `x : X`. -/
theorem error_propagation
    (Φ f : X → X) (L : ℝ)
    (hLip : ∀ a b : X, dist (Φ a) (Φ b) ≤ L * dist a b)
    (x : X) :
    predError Φ f (Φ x) ≤ L * predError Φ f x + commGap Φ f x := by
  unfold predError commGap
  have h1 : dist (f (Φ x)) (Φ (Φ x)) ≤
      dist (f (Φ x)) (Φ (f x)) + dist (Φ (f x)) (Φ (Φ x)) :=
    dist_triangle (f (Φ x)) (Φ (f x)) (Φ (Φ x))
  have h2 : dist (Φ (f x)) (Φ (Φ x)) ≤ L * dist (f x) (Φ x) :=
    hLip (f x) (Φ x)
  linarith

/-- **Corollary 1a (Backward Inclusion under Almost-Commutation):**
If `δ(x) ≤ ε` everywhere and `L > 0`, then `Φ⁻¹(D_η) ⊆ D_{(η - ε) / L}`. -/
theorem backward_inclusion
    (Φ f : X → X) (L ε η : ℝ)
    (hL : 0 < L)
    (hLip : ∀ a b : X, dist (Φ a) (Φ b) ≤ L * dist a b)
    (hComm : ∀ x : X, commGap Φ f x ≤ ε) :
    Φ ⁻¹' devSet Φ f η ⊆ devSet Φ f ((η - ε) / L) := by
  intro x hx
  simp only [Set.mem_preimage, devSet, Set.mem_setOf_eq] at hx ⊢
  have hprop := error_propagation Φ f L hLip x
  have hc := hComm x
  have hmul : η - ε < L * predError Φ f x := by linarith
  exact (div_lt_iff₀ hL).2 (by linarith)

/-- **Corollary 1b (Exact Commutation — No Continuity Needed):**
If `f ∘ Φ = Φ ∘ f`, then `f(x) = Φ(x) → f(Φ(x)) = Φ(Φ(x))`. -/
theorem exact_comm_backward
    (Φ f : X → X) (hComm : ∀ x : X, f (Φ x) = Φ (f x)) :
    ∀ x : X, f x = Φ x → f (Φ x) = Φ (Φ x) := by
  intro x hx
  rw [hComm x, hx]

/-- **Corollary 1c (Exact Invariance for Injective Maps):**
If `f ∘ Φ = Φ ∘ f` and `Φ` is injective, then `f(Φ(x)) ≠ Φ(Φ(x)) ↔ f(x) ≠ Φ(x)`. -/
theorem exact_comm_injective_iff
    (Φ f : X → X)
    (hComm : ∀ x : X, f (Φ x) = Φ (f x))
    (hInj : Function.Injective Φ)
    (x : X) :
    f (Φ x) ≠ Φ (Φ x) ↔ f x ≠ Φ x := by
  constructor
  · intro h hEq
    exact h (exact_comm_backward Φ f hComm x hEq)
  · intro h hEq
    rw [hComm x] at hEq
    exact h (hInj hEq)
