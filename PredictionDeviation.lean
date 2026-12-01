import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Dynamics.Ergodic.MeasurePreserving

/-!
# Prediction Deviation Sets in Dynamical Systems (Lean 4 Formalization)

Formal proofs of:
1. One-step error propagation inequality (`error_propagation`), backward threshold
   inclusion (`backward_inclusion`), and exact commutation results.
2. `n`-step error propagation bound by induction (`n_step_error_propagation`).
3. Local-Lipschitz refinement with point/orbit-dependent expansion `L(x)` for
   both 1-step (`local_error_propagation`, `local_backward_inclusion`) and
   `n`-step (`local_n_step_error_propagation`) propagation.
4. Measure-preserving invariance modulo zero (`exact_comm_measure_invariance`),
   showing `μ (D ∆ Φ ⁻¹' D) = 0` under exact commutation on a finite measure space.
-/

open scoped BigOperators symmDiff
open MeasureTheory

section MetricSpaceResults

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

/-- Exact prediction deviation set `D = {x | f x ≠ Φ x}`. -/
def exactDevSet {Y : Type*} (Φ f : Y → Y) : Set Y :=
  {x | f x ≠ Φ x}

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
  simp only [Set.mem_preimage, devSet, Set.mem_ofPred_eq] at hx ⊢
  have hprop := error_propagation Φ f L hLip x
  have hc := hComm x
  have hmul : η - ε < L * predError Φ f x := by linarith
  exact (div_lt_iff₀ hL).2 (by linarith)

omit [MetricSpace X] in
/-- **Corollary 1b (Exact Commutation — No Continuity Needed):**
If `f ∘ Φ = Φ ∘ f`, then `f(x) = Φ(x) → f(Φ(x)) = Φ(Φ(x))`. -/
theorem exact_comm_backward
    (Φ f : X → X) (hComm : ∀ x : X, f (Φ x) = Φ (f x)) :
    ∀ x : X, f x = Φ x → f (Φ x) = Φ (Φ x) := by
  intro x hx
  rw [hComm x, hx]

omit [MetricSpace X] in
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

/-- **Theorem 2 (n-Step Error Propagation Bound):**
For `L ≥ 0` and `L`-Lipschitz `Φ`, induction over `n : ℕ` yields
`e(Φ^[n] x) ≤ L^n * e(x) + ∑ k ∈ Finset.range n, L^(n - 1 - k) * δ(Φ^[k] x)`. -/
theorem n_step_error_propagation
    (Φ f : X → X) (L : ℝ) (hL : 0 ≤ L)
    (hLip : ∀ a b : X, dist (Φ a) (Φ b) ≤ L * dist a b)
    (n : ℕ) (x : X) :
    predError Φ f (Φ^[n] x) ≤
      L ^ n * predError Φ f x +
        ∑ k ∈ Finset.range n, L ^ (n - 1 - k) * commGap Φ f (Φ^[k] x) := by
  induction n with
  | zero =>
    simp
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    have hstep : predError Φ f (Φ (Φ^[n] x)) ≤
        L * predError Φ f (Φ^[n] x) + commGap Φ f (Φ^[n] x) :=
      error_propagation Φ f L hLip (Φ^[n] x)
    have hmul : L * predError Φ f (Φ^[n] x) ≤
        L * (L ^ n * predError Φ f x +
          ∑ k ∈ Finset.range n, L ^ (n - 1 - k) * commGap Φ f (Φ^[k] x)) :=
      mul_le_mul_of_nonneg_left ih hL
    have hsum :
        L * ∑ k ∈ Finset.range n, L ^ (n - 1 - k) * commGap Φ f (Φ^[k] x) =
          ∑ k ∈ Finset.range n, L ^ (n - k) * commGap Φ f (Φ^[k] x) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k hk => ?_
      have hkn : k < n := Finset.mem_range.mp hk
      have hexp : n - 1 - k + 1 = n - k := by omega
      calc
        L * (L ^ (n - 1 - k) * commGap Φ f (Φ^[k] x))
            = (L ^ (n - 1 - k) * L) * commGap Φ f (Φ^[k] x) := by ring
        _ = L ^ (n - 1 - k + 1) * commGap Φ f (Φ^[k] x) := by rw [← pow_succ]
        _ = L ^ (n - k) * commGap Φ f (Φ^[k] x) := by rw [hexp]
    have hrhs :
        ∑ k ∈ Finset.range (n + 1), L ^ (n + 1 - 1 - k) * commGap Φ f (Φ^[k] x) =
          (∑ k ∈ Finset.range n, L ^ (n - k) * commGap Φ f (Φ^[k] x)) +
            commGap Φ f (Φ^[n] x) := by
      simp only [Nat.add_sub_cancel]
      rw [Finset.sum_range_succ, Nat.sub_self, pow_zero, one_mul]
    have hpow : L * (L ^ n * predError Φ f x) = L ^ (n + 1) * predError Φ f x := by
      rw [pow_succ']
      ring
    linarith [hstep, hmul, hsum, hrhs, hpow]

/-- **Theorem 3a (One-Step Local-Lipschitz Error Propagation):**
If `Φ` has point-dependent local expansion constant `L(x)` between `f(x)` and `Φ(x)`,
then `e(Φ(x)) ≤ L(x) * e(x) + δ(x)`. -/
theorem local_error_propagation
    (Φ f : X → X) (L : X → ℝ)
    (hLocalLip : ∀ z : X, dist (Φ (f z)) (Φ (Φ z)) ≤ L z * dist (f z) (Φ z))
    (x : X) :
    predError Φ f (Φ x) ≤ L x * predError Φ f x + commGap Φ f x := by
  unfold predError commGap
  have h1 : dist (f (Φ x)) (Φ (Φ x)) ≤
      dist (f (Φ x)) (Φ (f x)) + dist (Φ (f x)) (Φ (Φ x)) :=
    dist_triangle (f (Φ x)) (Φ (f x)) (Φ (Φ x))
  have h2 : dist (Φ (f x)) (Φ (Φ x)) ≤ L x * dist (f x) (Φ x) :=
    hLocalLip x
  linarith

/-- **Corollary 3b (Local Backward Inclusion / Local Transition Strip):**
If `L(x) > 0` locally and `δ(x) ≤ ε`, then
`Φ⁻¹(D_η) ⊆ {x | e(x) > (η - ε) / L(x)}`. -/
theorem local_backward_inclusion
    (Φ f : X → X) (L : X → ℝ) (ε η : ℝ)
    (hL : ∀ x : X, 0 < L x)
    (hLocalLip : ∀ z : X, dist (Φ (f z)) (Φ (Φ z)) ≤ L z * dist (f z) (Φ z))
    (hComm : ∀ x : X, commGap Φ f x ≤ ε) :
    Φ ⁻¹' devSet Φ f η ⊆ {x | predError Φ f x > (η - ε) / L x} := by
  intro x hx
  simp only [Set.mem_preimage, devSet, Set.mem_ofPred_eq] at hx ⊢
  have hprop := local_error_propagation Φ f L hLocalLip x
  have hc := hComm x
  have hmul : η - ε < L x * predError Φ f x := by linarith
  exact (div_lt_iff₀ (hL x)).2 (by linarith)

/-- **Theorem 3c (n-Step Local-Lipschitz Error Propagation Along an Orbit):**
With orbit-dependent expansion constants `L(Φ^[j] x) ≥ 0`,
`e(Φ^[n] x) ≤ (∏ j < n, L(Φ^[j] x)) * e(x) + ∑ k < n, (∏ j ∈ [k+1, n), L(Φ^[j] x)) * δ(Φ^[k] x)`. -/
theorem local_n_step_error_propagation
    (Φ f : X → X) (L : X → ℝ)
    (hL : ∀ z : X, 0 ≤ L z)
    (hLocalLip : ∀ z : X, dist (Φ (f z)) (Φ (Φ z)) ≤ L z * dist (f z) (Φ z))
    (n : ℕ) (x : X) :
    predError Φ f (Φ^[n] x) ≤
      (∏ j ∈ Finset.range n, L (Φ^[j] x)) * predError Φ f x +
        ∑ k ∈ Finset.range n,
          (∏ j ∈ Finset.Ico (k + 1) n, L (Φ^[j] x)) * commGap Φ f (Φ^[k] x) := by
  induction n with
  | zero =>
    simp
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    have hstep : predError Φ f (Φ (Φ^[n] x)) ≤
        L (Φ^[n] x) * predError Φ f (Φ^[n] x) + commGap Φ f (Φ^[n] x) :=
      local_error_propagation Φ f L hLocalLip (Φ^[n] x)
    have hmul : L (Φ^[n] x) * predError Φ f (Φ^[n] x) ≤
        L (Φ^[n] x) *
          ((∏ j ∈ Finset.range n, L (Φ^[j] x)) * predError Φ f x +
            ∑ k ∈ Finset.range n,
              (∏ j ∈ Finset.Ico (k + 1) n, L (Φ^[j] x)) * commGap Φ f (Φ^[k] x)) :=
      mul_le_mul_of_nonneg_left ih (hL (Φ^[n] x))
    have hprod :
        L (Φ^[n] x) * ((∏ j ∈ Finset.range n, L (Φ^[j] x)) * predError Φ f x) =
          (∏ j ∈ Finset.range (n + 1), L (Φ^[j] x)) * predError Φ f x := by
      rw [Finset.prod_range_succ]
      ring
    have hsum :
        L (Φ^[n] x) *
            ∑ k ∈ Finset.range n,
              (∏ j ∈ Finset.Ico (k + 1) n, L (Φ^[j] x)) * commGap Φ f (Φ^[k] x) =
          ∑ k ∈ Finset.range n,
            (∏ j ∈ Finset.Ico (k + 1) (n + 1), L (Φ^[j] x)) * commGap Φ f (Φ^[k] x) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k hk => ?_
      have hkn : k + 1 ≤ n := Finset.mem_range.mp hk
      rw [Finset.prod_Ico_succ_top hkn]
      ring
    have hrhs :
        ∑ k ∈ Finset.range (n + 1),
            (∏ j ∈ Finset.Ico (k + 1) (n + 1), L (Φ^[j] x)) * commGap Φ f (Φ^[k] x) =
          (∑ k ∈ Finset.range n,
              (∏ j ∈ Finset.Ico (k + 1) (n + 1), L (Φ^[j] x)) * commGap Φ f (Φ^[k] x)) +
            commGap Φ f (Φ^[n] x) := by
      rw [Finset.sum_range_succ, Finset.Ico_self, Finset.prod_empty, one_mul]
    linarith [hstep, hmul, hprod, hsum, hrhs]

end MetricSpaceResults

section MeasureInvariance

/-- **Lemma 4a (Preimage Inclusion under Exact Commutation):**
If `f ∘ Φ = Φ ∘ f`, then `Φ⁻¹(D) ⊆ D` for `D = {x | f x ≠ Φ x}`. -/
theorem exact_comm_preimage_subset
    {Y : Type*} (Φ f : Y → Y)
    (hComm : ∀ x : Y, f (Φ x) = Φ (f x)) :
    Φ ⁻¹' exactDevSet Φ f ⊆ exactDevSet Φ f := by
  intro x hx hEq
  exact hx (by rw [hComm x, hEq])

/-- **Theorem 4 (Measure-Preserving Invariance Modulo Zero):**
On a finite measure space `(Y, μ)`, if `Φ` is `μ`-measure-preserving, `f ∘ Φ = Φ ∘ f`,
and the exact deviation set `D = {x | f x ≠ Φ x}` is measurable, then
`μ (D ∆ Φ⁻¹(D)) = 0`. -/
theorem exact_comm_measure_invariance
    {Y : Type*} [MeasurableSpace Y] {μ : Measure Y} [IsFiniteMeasure μ]
    (Φ f : Y → Y)
    (hMP : MeasurePreserving Φ μ μ)
    (hComm : ∀ x : Y, f (Φ x) = Φ (f x))
    (hMeas : MeasurableSet (exactDevSet Φ f)) :
    μ (exactDevSet Φ f ∆ (Φ ⁻¹' exactDevSet Φ f)) = 0 := by
  set D := exactDevSet Φ f
  have hsub : Φ ⁻¹' D ⊆ D := exact_comm_preimage_subset Φ f hComm
  have hdiff_empty : Φ ⁻¹' D \ D = ∅ := Set.sdiff_eq_empty.mpr hsub
  have hsymm : D ∆ (Φ ⁻¹' D) = D \ Φ ⁻¹' D := by
    rw [symmDiff_def, hdiff_empty, Set.union_empty]
  rw [hsymm]
  have hPreMeas : MeasurableSet (Φ ⁻¹' D) := hMP.measurable hMeas
  have hEq : μ (Φ ⁻¹' D) = μ D := hMP.measure_preimage hMeas.nullMeasurableSet
  rw [measure_sdiff hsub hPreMeas.nullMeasurableSet (measure_ne_top μ (Φ ⁻¹' D)), hEq, tsub_self]

end MeasureInvariance
