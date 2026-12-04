module

public import SheathModel.NumericalFormulas
public import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Exclusion criteria for a fixed incident reservoir

The field tests compare the two collisionless sides of one candidate valley at equal
potential offsets. The current test compares different candidate profiles at the same inputs.
-/

@[expose] public section

namespace SheathModel

open Set

/-- Wall-side minus upstream-side squared field, before the common positive prefactor.
The arguments are the phase densities on the turning orbits as functions of energy deficit. -/
noncomputable def turningFieldIntegral (wall upstream : ℝ → ℝ) (offset : ℝ) : ℝ :=
  ∫ t in 0..offset, Real.sqrt (offset - t) * (wall t - upstream t)

private theorem field_pos_of_phase_order {wall upstream : ℝ → ℝ} {offset : ℝ}
    (hOffset : 0 < offset) (hc : ContinuousOn (fun t => wall t - upstream t) (Icc 0 offset))
    (hOrder : ∀ t ∈ Ioo 0 offset, upstream t < wall t) :
    0 < turningFieldIntegral wall upstream offset := by
  have hWeight : Continuous (fun t : ℝ => Real.sqrt (offset - t)) := by fun_prop
  exact intervalIntegral.intervalIntegral_pos_of_pos_on
    (ContinuousOn.intervalIntegrable_of_Icc hOffset.le (hWeight.continuousOn.mul hc))
    (fun t ht => mul_pos (Real.sqrt_pos_of_pos (sub_pos.mpr ht.2)) (sub_pos.mpr (hOrder t ht)))
    hOffset

private theorem field_swap (wall upstream : ℝ → ℝ) (offset : ℝ) :
    turningFieldIntegral upstream wall offset = -turningFieldIntegral wall upstream offset := by
  unfold turningFieldIntegral
  rw [← intervalIntegral.integral_neg]
  exact intervalIntegral.integral_congr (fun _ _ => by ring)

private theorem field_pos_near_valley {wall upstream : ℝ → ℝ} {span : ℝ} (hSpan : 0 < span)
    (hc : ContinuousOn (fun t => wall t - upstream t) (Icc 0 span))
    (hEdge : upstream 0 < wall 0) :
    ∃ radius ∈ Ioc 0 span, ∀ offset ∈ Ioc 0 radius, 0 < turningFieldIntegral wall upstream offset := by
  obtain ⟨r, hr, hNear⟩ := Metric.continuousWithinAt_iff.mp (hc 0 ⟨le_rfl, hSpan.le⟩)
    (wall 0 - upstream 0) (sub_pos.mpr hEdge)
  refine ⟨min r span, ⟨lt_min hr hSpan, min_le_right _ _⟩, ?_⟩
  intro offset hOffset
  have within := hOffset.2.trans (min_le_right r span)
  apply field_pos_of_phase_order hOffset.1 (hc.mono (Icc_subset_Icc_right within))
  intro t ht
  have hDist : dist t 0 < r := by
    rw [Real.dist_eq, sub_zero, abs_of_pos ht.1]
    exact (ht.2.trans_le hOffset.2).trans_le (min_le_left _ _)
  have hDiff := hNear ⟨ht.1.le, ht.2.le.trans within⟩ hDist
  rw [Real.dist_eq, abs_lt] at hDiff
  linarith [hDiff.1]

/-- Outside the classifier's closed marginal band, one strict field ordering holds
at every sufficiently small positive offset from this valley. -/
theorem local_branch_exclusion {wall upstream : ℝ → ℝ} {span tol : ℝ} (hSpan : 0 < span)
    (hc : ContinuousOn (fun t => wall t - upstream t) (Icc 0 span))
    (hUp : 0 < upstream 0) (hTol : 0 ≤ tol)
    (hAway : tol < |wall 0 / upstream 0 - 1|) :
    (1 + tol < wall 0 / upstream 0 ∧ ∃ r ∈ Ioc 0 span,
      ∀ Δ ∈ Ioc 0 r, 0 < turningFieldIntegral wall upstream Δ) ∨
    (wall 0 / upstream 0 < 1 - tol ∧ ∃ r ∈ Ioc 0 span,
      ∀ Δ ∈ Ioc 0 r, turningFieldIntegral wall upstream Δ < 0) := by
  rcases lt_abs.mp hAway with h | h
  · have hRatio : 1 < wall 0 / upstream 0 := by linarith
    exact Or.inl ⟨by linarith, field_pos_near_valley hSpan hc (by simpa using (lt_div_iff₀ hUp).mp hRatio)⟩
  · have hRatio : wall 0 / upstream 0 < 1 := by linarith
    have hc' : ContinuousOn (fun t => upstream t - wall t) (Icc 0 span) := by
      exact hc.neg.congr (fun t _ => (neg_sub (wall t) (upstream t)).symm)
    obtain ⟨r, hr, hField⟩ := field_pos_near_valley hSpan hc' (by simpa using (div_lt_iff₀ hUp).mp hRatio)
    refine Or.inr ⟨by linarith, r, hr, fun Δ hΔ => ?_⟩
    have hPositive := hField Δ hΔ
    rwa [field_swap wall upstream Δ, neg_pos] at hPositive

/-- Turning phase density for a zero-drift Maxwellian, parametrized by its value at the
barrier and its temperature. Reducing the barrier energy by t multiplies the phase by exp(t/T). -/
noncomputable def maxwellTurningPhase (edge temperature t : ℝ) : ℝ :=
  edge * Real.exp (t / temperature)

/-- For two Maxwellians, strict dominance at both endpoints suffices for field dominance
at every positive offset in the whole interval. Either population can be the first argument. -/
theorem maxwell_field_order_on_interval {p q Tp Tq span : ℝ} (hp : 0 < p)
    (hStart : q < p) (hEnd : maxwellTurningPhase q Tq span < maxwellTurningPhase p Tp span) :
    ∀ Δ ∈ Ioc 0 span, 0 < turningFieldIntegral (maxwellTurningPhase p Tp)
      (maxwellTurningPhase q Tq) Δ := by
  let slope := Tp⁻¹ - Tq⁻¹
  have split (t : ℝ) : maxwellTurningPhase p Tp t =
      (p * Real.exp (t * slope)) * Real.exp (t / Tq) := by
    unfold maxwellTurningPhase
    rw [mul_assoc, ← Real.exp_add]
    congr 2
    dsimp [slope]
    ring
  have atEnd : q < p * Real.exp (span * slope) := by
    rw [split] at hEnd
    exact (mul_lt_mul_iff_left₀ (Real.exp_pos _)).mp hEnd
  intro Δ hΔ
  apply field_pos_of_phase_order hΔ.1
  · unfold maxwellTurningPhase
    fun_prop
  intro t ht
  rw [split]
  apply (mul_lt_mul_iff_left₀ (Real.exp_pos _)).mpr
  rcases le_total 0 slope with hSlope | hSlope
  · have hExp : 1 ≤ Real.exp (t * slope) :=
      Real.one_le_exp (mul_nonneg ht.1.le hSlope)
    exact hStart.trans_le (by simpa only [mul_one] using mul_le_mul_of_nonneg_left hExp hp.le)
  · exact atEnd.trans_le (mul_le_mul_of_nonneg_left
      (Real.exp_le_exp.mpr (mul_le_mul_of_nonpos_right (ht.2.le.trans hΔ.2) hSlope)) hp.le)

/-- A negative type-C wall removes the incident flux with energies below its depth.
At the same fixed inputs the no-well residual is strictly positive for every admissible
return flux and emitted flux above the sheath barrier. Both current balances cannot vanish. -/
theorem c_excludes_no_well {h : ℝ → ℝ} {depth incident ion source back transmitted : ℝ}
    (hd : 0 < depth) (hc : ContinuousOn h (Icc 0 depth)) (hFlux : ∀ E ∈ Ioo 0 depth, 0 < h E)
    (hC : incident - (∫ E in 0..depth, h E) - ion = source)
    (hBack : 0 ≤ back) (hTrans : transmitted ≤ source) :
    source < incident - ion ∧ 0 < incident + back - transmitted - ion := by
  have hLost := intervalIntegral.intervalIntegral_pos_of_pos_on
    (hc.intervalIntegrable_of_Icc hd.le) hFlux hd
  constructor <;> linarith

end SheathModel
