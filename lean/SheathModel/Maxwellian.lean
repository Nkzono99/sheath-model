module

public import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals

/-!
# Half-Maxwellian emission

`docs/model.md` §2.4 and §3.1. Energies and temperatures are in eV, and
number fluxes are in m⁻² s⁻¹. The energy spectrum is the boundary input.
-/

@[expose] public section

namespace SheathModel

open MeasureTheory Set

/-- Outgoing differential number flux per eV, as in `MaxwellianEmission.differential_flux`. -/
noncomputable def differentialFlux (outgoing temperature energy : ℝ) : ℝ :=
  outgoing / temperature * Real.exp (-energy / temperature)

/-- Closed form of the outgoing flux above the barrier. -/
noncomputable def escapingFlux (outgoing temperature barrier : ℝ) : ℝ :=
  outgoing * Real.exp (-barrier / temperature)

/-- Integration of the spectrum gives `MaxwellianEmission.flux_above`. -/
theorem integral_differentialFlux (outgoing barrier : ℝ) {temperature : ℝ}
    (hTemperature : 0 < temperature) :
    (∫ energy in Ioi barrier, differentialFlux outgoing temperature energy) =
      escapingFlux outgoing temperature barrier := by
  have hRate : -(1 / temperature) < 0 := neg_neg_of_pos (one_div_pos.mpr hTemperature)
  have hExponent (energy : ℝ) : -energy / temperature = -(1 / temperature) * energy := by
    ring
  simp only [differentialFlux, hExponent, escapingFlux]
  rw [integral_const_mul, integral_exp_mul_Ioi hRate]
  field_simp

/-- Barrier that transmits a prescribed positive escape flux. -/
noncomputable def emissionBarrier (outgoing temperature requiredFlux : ℝ) : ℝ :=
  temperature * Real.log (outgoing / requiredFlux)

/-- The barrier is uniquely determined by the escape flux. -/
theorem escapingFlux_eq_iff (barrier : ℝ) {outgoing temperature requiredFlux : ℝ}
    (hOutgoing : 0 < outgoing) (hTemperature : 0 < temperature)
    (hRequired : 0 < requiredFlux) :
    escapingFlux outgoing temperature barrier = requiredFlux ↔
      barrier = emissionBarrier outgoing temperature requiredFlux := by
  have hRatio : 0 < outgoing / requiredFlux := div_pos hOutgoing hRequired
  have hLog : Real.exp (-Real.log (outgoing / requiredFlux)) = requiredFlux / outgoing := by
    rw [Real.exp_neg, Real.exp_log hRatio, inv_div]
  constructor
  · intro hFlux
    have hExp : Real.exp (-barrier / temperature) = requiredFlux / outgoing :=
      (eq_div_iff hOutgoing.ne').2 (by simpa [escapingFlux, mul_comm] using hFlux)
    have hExponent := Real.exp_injective (hExp.trans hLog.symm)
    unfold emissionBarrier
    calc
      barrier = -(-barrier / temperature) * temperature := by field_simp
      _ = temperature * Real.log (outgoing / requiredFlux) := by rw [hExponent]; ring
  · rintro rfl
    have hExponent : -(temperature * Real.log (outgoing / requiredFlux)) / temperature =
        -Real.log (outgoing / requiredFlux) := by field_simp
    rw [escapingFlux, emissionBarrier, hExponent, hLog]
    field_simp

/-- A nonnegative barrier exists exactly when the available emission supplies the required flux. -/
theorem exists_barrier_iff (hOutgoing : 0 < outgoing) (hTemperature : 0 < temperature)
    (hRequired : 0 < requiredFlux) :
    (∃ barrier, 0 ≤ barrier ∧ escapingFlux outgoing temperature barrier = requiredFlux) ↔
      requiredFlux ≤ outgoing := by
  constructor
  · rintro ⟨barrier, hBarrier, hFlux⟩
    have hExp : Real.exp (-barrier / temperature) ≤ 1 :=
      Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hBarrier)
        hTemperature.le)
    rw [← hFlux, escapingFlux]
    simpa using mul_le_mul_of_nonneg_left hExp hOutgoing.le
  · intro hEnough
    let barrier := emissionBarrier outgoing temperature requiredFlux
    refine ⟨barrier, mul_nonneg hTemperature.le (Real.log_nonneg ?_),
      (escapingFlux_eq_iff barrier hOutgoing hTemperature hRequired).2 rfl⟩
    exact (le_div_iff₀ hRequired).2 (by simpa using hEnough)

/-- At matched current, the effective emission temperature is the source temperature. -/
theorem effectiveTemperature_eq (hTemperature : 0 < temperature) (hRequired : 0 < requiredFlux)
    (hFlux : escapingFlux outgoing temperature barrier = requiredFlux) :
    requiredFlux / differentialFlux outgoing temperature barrier = temperature := by
  have hSpectrum : differentialFlux outgoing temperature barrier = requiredFlux / temperature := by
    rw [← hFlux]
    unfold differentialFlux escapingFlux
    ring
  rw [hSpectrum]
  field_simp

end SheathModel
