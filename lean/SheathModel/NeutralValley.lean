module

public import SheathModel.Maxwellian
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

/-!
# Local Maxwellian valley criterion

`docs/model.md` §3.1 and `sheath_model/branch.py`. The background is a single
drift-free Maxwellian of full-space density `upstreamDensity`. Passing particles
on each side use the magnitude of the reduced normal velocity `w = |v_z| / speedUnit`
with `speedUnit = √(2e/mₑ)`. The phase densities are per unit `w`.

The orbit energy shifts and transport of phase density along collisionless
orbits are the model inputs. The theorems concern an assigned candidate depth.
-/

@[expose] public section

namespace SheathModel

open MeasureTheory Set

/-- Maxwellian on the passing half-line, parameterized by its phase density at zero. -/
noncomputable def halfMaxwellian (phaseAtZero temperature w : ℝ) : ℝ :=
  phaseAtZero * Real.exp (-(w ^ 2) / temperature)

theorem integral_halfMaxwellian (phaseAtZero : ℝ) {temperature : ℝ}
    (hTemperature : 0 < temperature) :
    (∫ w in Ioi (0 : ℝ), halfMaxwellian phaseAtZero temperature w) =
      phaseAtZero * (Real.sqrt (Real.pi * temperature) / 2) := by
  have hExponent (w : ℝ) : -(w ^ 2) / temperature = -(temperature⁻¹) * w ^ 2 := by
    ring
  have hWidth : Real.pi / temperature⁻¹ = Real.pi * temperature := by
    exact (div_eq_iff (inv_ne_zero hTemperature.ne')).2 (by field_simp)
  simp only [halfMaxwellian, hExponent]
  rw [integral_const_mul, integral_gaussian_Ioi, hWidth]

/-- Upstream phase density evaluated at the reduced speed `√(w² + depth)` of the orbit. -/
noncomputable def passingBackgroundPhase (upstreamDensity temperature depth w : ℝ) : ℝ :=
  halfMaxwellian (upstreamDensity / Real.sqrt (Real.pi * temperature)) temperature
    (Real.sqrt (w ^ 2 + depth))

theorem passingBackgroundPhase_eq (upstreamDensity temperature : ℝ) {depth : ℝ}
    (hDepth : 0 ≤ depth) :
    passingBackgroundPhase upstreamDensity temperature depth =
      halfMaxwellian (upstreamDensity / Real.sqrt (Real.pi * temperature) *
        Real.exp (-depth / temperature)) temperature := by
  funext w
  unfold passingBackgroundPhase halfMaxwellian
  rw [Real.sq_sqrt (add_nonneg (sq_nonneg w) hDepth),
    show -(w ^ 2 + depth) / temperature = -depth / temperature + -(w ^ 2) / temperature by ring,
    Real.exp_add, mul_assoc]

/-- Density of the background electrons that pass a valley at depth `depth`. -/
theorem passingBackgroundDensity (upstreamDensity : ℝ) (hTemperature : 0 < temperature)
    (hDepth : 0 ≤ depth) :
    (∫ w in Ioi (0 : ℝ), passingBackgroundPhase upstreamDensity temperature depth w) =
      upstreamDensity / 2 * Real.exp (-depth / temperature) := by
  have hWidth : 0 < Real.sqrt (Real.pi * temperature) := by positivity
  rw [passingBackgroundPhase_eq upstreamDensity temperature hDepth,
    integral_halfMaxwellian _ hTemperature]
  field_simp

/-- Outgoing phase density per unit `w`, transported from wall energy `barrier + w²`. -/
noncomputable def passingEmissionPhase (outgoing temperature speedUnit barrier w : ℝ) : ℝ :=
  2 / speedUnit * differentialFlux outgoing temperature (barrier + w ^ 2)

/-- The entire passing emission distribution depends on the escape flux through the barrier. -/
theorem passingEmissionPhase_eq (speedUnit : ℝ)
    (hFlux : escapingFlux outgoing temperature barrier = requiredFlux) :
    passingEmissionPhase outgoing temperature speedUnit barrier =
      halfMaxwellian (2 / speedUnit * (requiredFlux / temperature)) temperature := by
  funext w
  unfold passingEmissionPhase differentialFlux halfMaxwellian
  rw [← hFlux, escapingFlux,
    show -(barrier + w ^ 2) / temperature = -barrier / temperature + -(w ^ 2) / temperature by ring,
    Real.exp_add]
  ring

/-- Passing emission density from `_emission_at_minimum`, evaluated by Gaussian integration. -/
theorem passingEmissionDensity (hTemperature : 0 < temperature)
    (hFlux : escapingFlux outgoing temperature barrier = requiredFlux) (hSpeedUnit : 0 < speedUnit) :
    (∫ w in Ioi (0 : ℝ), passingEmissionPhase outgoing temperature speedUnit barrier w) =
      requiredFlux / speedUnit * Real.sqrt (Real.pi / temperature) := by
  have hSqrt : Real.sqrt (Real.pi * temperature) =
      temperature * Real.sqrt (Real.pi / temperature) := by
    calc
      Real.sqrt (Real.pi * temperature) = Real.sqrt (temperature ^ 2 * (Real.pi / temperature)) := by
        congr 1
        field_simp
      _ = temperature * Real.sqrt (Real.pi / temperature) := by
        rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hTemperature.le]
  rw [passingEmissionPhase_eq speedUnit hFlux, integral_halfMaxwellian _ hTemperature, hSqrt]
  field_simp

/-- For two passing half-Maxwellians the phase density ratio at zero can be read from
their number densities and temperatures. The phase densities are per unit of the same speed. -/
theorem halfMaxwellian_phaseRatio (emissionPhase : ℝ) (hBackgroundPhase : 0 < backgroundPhase)
    (hEmissionT : 0 < emissionT) (hBackgroundT : 0 < backgroundT) :
    halfMaxwellian emissionPhase emissionT 0 / halfMaxwellian backgroundPhase backgroundT 0 =
      ((∫ w in Ioi (0 : ℝ), halfMaxwellian emissionPhase emissionT w) /
        (∫ w in Ioi (0 : ℝ), halfMaxwellian backgroundPhase backgroundT w)) *
          Real.sqrt (backgroundT / emissionT) := by
  have hEmissionWidth : 0 < Real.sqrt (Real.pi * emissionT) := by positivity
  have hBackgroundWidth : 0 < Real.sqrt (Real.pi * backgroundT) := by positivity
  have hWidthRatio : Real.sqrt (backgroundT / emissionT) =
      Real.sqrt (Real.pi * backgroundT) / Real.sqrt (Real.pi * emissionT) := by
    rw [← Real.sqrt_div (mul_nonneg Real.pi_pos.le hBackgroundT.le)]
    congr 1
    field_simp
  rw [integral_halfMaxwellian _ hEmissionT, integral_halfMaxwellian _ hBackgroundT, hWidthRatio]
  simp only [halfMaxwellian, zero_pow (by decide : 2 ≠ 0), neg_zero, zero_div, Real.exp_zero, mul_one]
  field_simp

/-- The local `R > 1` test is a threshold on the emission density at the candidate valley. -/
theorem halfMaxwellian_phaseRatio_gt_one_iff (emissionPhase : ℝ)
    (hBackgroundPhase : 0 < backgroundPhase) (hEmissionT : 0 < emissionT)
    (hBackgroundT : 0 < backgroundT) :
    1 < halfMaxwellian emissionPhase emissionT 0 / halfMaxwellian backgroundPhase backgroundT 0 ↔
      (∫ w in Ioi (0 : ℝ), halfMaxwellian backgroundPhase backgroundT w) <
        (∫ w in Ioi (0 : ℝ), halfMaxwellian emissionPhase emissionT w) *
          Real.sqrt (backgroundT / emissionT) := by
  have hDensity : 0 < ∫ w in Ioi (0 : ℝ), halfMaxwellian backgroundPhase backgroundT w := by
    rw [integral_halfMaxwellian _ hBackgroundT]
    positivity
  rw [halfMaxwellian_phaseRatio emissionPhase hBackgroundPhase hEmissionT hBackgroundT,
    div_mul_eq_mul_div, lt_div_iff₀ hDensity, one_mul]

/-- For required escape flux `Γₑ,in(d) - Γᵢ`, the neutrality residual and `R` are
invariant under changes in total emission and barrier that preserve the required flux. -/
theorem valley_independent_of_total_emission (backgroundPhase : ℝ → ℝ)
    (ionDensity speedUnit : ℝ)
    (hFirst : escapingFlux outgoing₁ temperature barrier₁ = requiredFlux)
    (hSecond : escapingFlux outgoing₂ temperature barrier₂ = requiredFlux) :
    ((∫ w in Ioi (0 : ℝ), backgroundPhase w) +
        (∫ w in Ioi (0 : ℝ), passingEmissionPhase outgoing₁ temperature speedUnit barrier₁ w) -
          ionDensity =
      (∫ w in Ioi (0 : ℝ), backgroundPhase w) +
        (∫ w in Ioi (0 : ℝ), passingEmissionPhase outgoing₂ temperature speedUnit barrier₂ w) -
          ionDensity) ∧
    (passingEmissionPhase outgoing₁ temperature speedUnit barrier₁ 0 / backgroundPhase 0 =
      passingEmissionPhase outgoing₂ temperature speedUnit barrier₂ 0 / backgroundPhase 0) := by
  rw [passingEmissionPhase_eq speedUnit hFirst, passingEmissionPhase_eq speedUnit hSecond]
  exact ⟨rfl, rfl⟩

end SheathModel
