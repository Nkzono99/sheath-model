module

public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.IntegrationByParts

/-!
# Exact real-arithmetic formulas used by the numerical solvers

The bin identities follow the helper functions in src/sheath_model_emission.f90.
The integral substitution and bin breakpoint follow turning_field_difference in
sheath_model/branch.py. These results concern the exact formulas before rounding or quadrature.
-/

public section

namespace SheathModel

open Set

private theorem sqrt_sub_sqrt_eq_width {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) :
    Real.sqrt b - Real.sqrt a = (b - a) / (Real.sqrt b + Real.sqrt a) := by
  have hb : 0 < b := ha.trans_lt hab
  have hSum := add_pos_of_pos_of_nonneg (Real.sqrt_pos_of_pos hb) (Real.sqrt_nonneg a)
  apply (eq_div_iff hSum.ne').2
  calc
    (Real.sqrt b - Real.sqrt a) * (Real.sqrt b + Real.sqrt a) =
        (Real.sqrt b) ^ 2 - (Real.sqrt a) ^ 2 := by ring
    _ = b - a := by rw [Real.sq_sqrt hb.le, Real.sq_sqrt ha]

/-- The physical bin interval, with the empty interval handled before division. -/
theorem bin_root_interval_eq (lo hi shift : ℝ) :
    let a := max lo shift
    (if hi ≤ a then 0 else Real.sqrt (hi - shift) - Real.sqrt (a - shift)) =
      if hi ≤ a then 0 else
        (hi - a) / (Real.sqrt (max 0 (hi - shift)) + Real.sqrt (max 0 (a - shift))) := by
  dsimp only
  split_ifs with h
  · rfl
  · have ha := sub_nonneg.mpr (le_max_right lo shift)
    have hab := sub_lt_sub_right (lt_of_not_ge h) shift
    rw [max_eq_right ha, max_eq_right (ha.trans hab.le), sqrt_sub_sqrt_eq_width ha hab]
    ring

/-- The single 3/2-power difference in the bin contribution to the Poisson integral. -/
theorem bin_power_difference_eq {x h : ℝ} (hx : 0 ≤ x) (hh : 0 ≤ h) :
    let a := Real.sqrt x
    let b := Real.sqrt (x + h)
    b ^ 3 - a ^ 3 = if 0 < h then h * (a * a + a * b + b * b) / (a + b) else 0 := by
  dsimp only
  split_ifs with hp
  · have hlt : x < x + h := lt_add_of_pos_right _ hp
    calc
      _ = (Real.sqrt (x + h) - Real.sqrt x) *
            (Real.sqrt x * Real.sqrt x + Real.sqrt x * Real.sqrt (x + h) +
              Real.sqrt (x + h) * Real.sqrt (x + h)) := by ring
      _ = _ := by rw [sqrt_sub_sqrt_eq_width hx hlt]; ring
  · have hz : h = 0 := le_antisymm (le_of_not_gt hp) hh
    simp [hz]

private theorem cube_difference_as_sum {a b width : ℝ} (hSum : 0 < a + b)
    (hWidth : b ^ 2 - a ^ 2 = width) :
    b ^ 3 - a ^ 3 = width * (a + b - a * b / (a + b)) := by
  rw [← hWidth]
  field_simp
  ring

/-- The mixed 3/2-power difference, with a positive bin width and potential interval. -/
theorem bin_mixed_power_difference_eq {x w h : ℝ}
    (hx : 0 ≤ x) (hw : 0 < w) (hh : 0 < h) :
    let a := Real.sqrt x
    let b := Real.sqrt (x + w)
    let c := Real.sqrt (x + h)
    let d := Real.sqrt (x + w + h)
    let db := w / (b + a)
    let dd := w / (d + c)
    d ^ 3 - b ^ 3 - (c ^ 3 - a ^ 3) =
      h * (dd + db - (c * c * db + a * a * dd + (c + a) * dd * db) / ((d + b) * (c + a))) := by
  let a := Real.sqrt x
  let b := Real.sqrt (x + w)
  let c := Real.sqrt (x + h)
  let d := Real.sqrt (x + w + h)
  let db := w / (b + a)
  let dd := w / (d + c)
  change d ^ 3 - b ^ 3 - (c ^ 3 - a ^ 3) =
    h * (dd + db - (c * c * db + a * a * dd + (c + a) * dd * db) / ((d + b) * (c + a)))
  have hDb : b - a = db := by
    simpa [a, b, db] using sqrt_sub_sqrt_eq_width hx (lt_add_of_pos_right x hw)
  have hDd : d - c = dd := by
    have hLo : 0 ≤ x + h := by positivity
    simpa [c, d, dd, add_right_comm x w h] using
      sqrt_sub_sqrt_eq_width hLo (lt_add_of_pos_right (x + h) hw)
  have hCa : 0 < c + a := add_pos_of_pos_of_nonneg (by dsimp [c]; positivity) (Real.sqrt_nonneg x)
  have hDbSum : 0 < d + b := by dsimp [d, b]; positivity
  have hPotLeft : c ^ 2 - a ^ 2 = h := by
    dsimp [c, a]
    rw [Real.sq_sqrt (by positivity), Real.sq_sqrt hx]
    ring
  have hPotRight : d ^ 2 - b ^ 2 = h := by
    dsimp [d, b]
    rw [Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
    ring
  have hCorrection :
      d * b / (d + b) - c * a / (c + a) =
        (c * c * db + a * a * dd + (c + a) * dd * db) / ((d + b) * (c + a)) := by
    rw [← hDb, ← hDd]
    field_simp
    ring
  rw [cube_difference_as_sum (by simpa [add_comm] using hDbSum) hPotRight,
    cube_difference_as_sum (by simpa [add_comm] using hCa) hPotLeft]
  simp only [add_comm b d, mul_comm b d, add_comm a c, mul_comm a c]
  rw [← hCorrection, ← hDb, ← hDd]
  ring

/-- The clamp in the Python integrand is inactive on the exact quadrature interval. -/
private theorem deficit_clamp {offset x : ℝ} (hOffset : 0 ≤ offset)
    (hx : x ∈ Icc 0 (Real.sqrt offset)) :
    max 0 (offset - x * x) = offset - x * x := by
  have hSquare := (Real.le_sqrt hx.1 hOffset).1 hx.2
  rw [max_eq_right (by rw [← pow_two]; exact sub_nonneg.mpr hSquare)]

/-- Substitution of the energy deficit by x = √(offset − deficit) in the turning-field integral. -/
theorem turning_field_integral_substitution (phaseDifference : ℝ → ℝ) {offset : ℝ}
    (hOffset : 0 ≤ offset) :
    (∫ t in 0..offset, Real.sqrt (offset - t) * phaseDifference t) =
      ∫ x in 0..Real.sqrt offset, 2 * x * x * phaseDifference (max 0 (offset - x * x)) := by
  let deficit (x : ℝ) := offset - x ^ 2
  let integrand (t : ℝ) := Real.sqrt (offset - t) * phaseDifference t
  have hDerivative (x : ℝ) : HasDerivAt deficit (-(2 * x)) x := by
    convert (hasDerivAt_const x offset).sub (hasDerivAt_pow 2 x) using 1
    simp
  have hComposition := intervalIntegral.integral_comp_mul_deriv_of_deriv_nonpos
    (a := 0) (b := Real.sqrt offset) (f := deficit) (g := integrand)
    (by unfold deficit; fun_prop) (fun x _ => hDerivative x) (by
      intro x hx
      rw [min_eq_left (Real.sqrt_nonneg offset)] at hx
      linarith [hx.1])
  have hStart : deficit 0 = offset := by simp [deficit]
  have hEnd : deficit (Real.sqrt offset) = 0 := by simp [deficit, Real.sq_sqrt hOffset]
  rw [hStart, hEnd] at hComposition
  calc
    (∫ t in 0..offset, integrand t) = -(∫ t in offset..0, integrand t) :=
      intervalIntegral.integral_symm _ _
    _ = -(∫ x in 0..Real.sqrt offset, (integrand ∘ deficit) x * -(2 * x)) := by
      rw [hComposition]
    _ = _ := by
      rw [← intervalIntegral.integral_neg]
      apply intervalIntegral.integral_congr
      intro x hx
      rw [uIcc_of_le (Real.sqrt_nonneg offset)] at hx
      dsimp only
      rw [deficit_clamp hOffset hx]
      have hRoot : Real.sqrt (offset - deficit x) = x := by
        dsimp [deficit]
        rw [show offset - (offset - x ^ 2) = x ^ 2 by ring, Real.sqrt_sq hx.1]
      simp only [Function.comp_apply, integrand, hRoot]
      rw [show deficit x = offset - x * x by simp [deficit, pow_two]]
      ring

/-- The exact quadrature breakpoint corresponding to a bin energy edge. -/
theorem turning_field_bin_edge {offset barrier edge : ℝ}
    (hOffset : 0 ≤ offset) (hLo : barrier - offset ≤ edge) (hHi : edge ≤ barrier) :
    let x := Real.sqrt (edge - (barrier - offset))
    x ∈ Icc 0 (Real.sqrt offset) ∧ barrier - max 0 (offset - x * x) = edge := by
  let x := Real.sqrt (edge - (barrier - offset))
  have hRadicand : 0 ≤ edge - (barrier - offset) := sub_nonneg.mpr hLo
  have hx : x ∈ Icc 0 (Real.sqrt offset) :=
    ⟨Real.sqrt_nonneg _, Real.sqrt_le_sqrt (by linarith)⟩
  refine ⟨hx, ?_⟩
  rw [deficit_clamp hOffset hx, ← pow_two, Real.sq_sqrt hRadicand]
  ring

end SheathModel
