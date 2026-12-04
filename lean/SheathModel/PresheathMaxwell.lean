module

public import SheathModel.Presheath

/-!
# Global branch exclusion for a stationary Maxwellian reservoir and cold ions

Energies are in units of the background temperature, fluxes in units of the
unimpeded incident electron flux. The background differential flux is exp(-E).
-/

@[expose] public section

namespace SheathModel.Presheath
open Set MeasureTheory
noncomputable section

def background (E : ℝ) := Real.exp (-E)
def coldDensity (K φ : ℝ) := Real.sqrt Real.pi / Real.sqrt (1 - φ / K)

def maxwellInput (j S θ K : ℝ) : Input where
  inward := background
  outward := background
  emission := differentialFlux S θ
  ionFlux := j
  ions := coldDensity K
  ionLimit := K

private theorem bg_tail (d : ℝ) : tail background d = background d :=
  integral_exp_neg_Ioi d

private theorem photo_integrable {θ : ℝ} (hθ : 0 < θ) (S a : ℝ) :
    IntegrableOn (differentialFlux S θ) (Ioi a) := by
  have h := (integrableOn_exp_mul_Ioi (neg_neg_of_pos (inv_pos.mpr hθ)) a).const_mul (S/θ)
  change IntegrableOn (fun E => S/θ * Real.exp (-E/θ)) _
  simpa only [IntegrableOn, div_eq_mul_inv, neg_mul, mul_comm θ⁻¹] using h

private theorem photo_tail {θ : ℝ} (hθ : 0 < θ) (S a : ℝ) :
    tail (differentialFlux S θ) a = θ * differentialFlux S θ a := by
  rw [tail, integral_differentialFlux _ _ hθ]
  unfold escapingFlux differentialFlux
  field_simp

private theorem relax_le {p q M l : ℝ} (hp : p ≤ M) (hq : q ≤ M) (hl : 0 ≤ l) :
    relax p q l ≤ M := by
  have hw := Real.exp_le_one_iff.mpr (neg_nonpos.mpr hl)
  unfold relax
  nlinarith [mul_le_mul_of_nonneg_left hp (Real.exp_pos (-l)).le,
    mul_le_mul_of_nonneg_left hq (sub_nonneg.mpr hw)]

private theorem relax_nonneg {p q l : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hl : 0 ≤ l) :
    0 ≤ relax p q l := by
  exact add_nonneg (mul_nonneg (Real.exp_pos _).le hp)
    (mul_nonneg (sub_nonneg.mpr (Real.exp_le_one_iff.mpr (neg_nonpos.mpr hl))) hq)

private theorem photo_shift (S θ W d E : ℝ) :
    differentialFlux S θ (W+E) = differentialFlux S θ (W+d) * Real.exp ((d-E)/θ) := by
  unfold differentialFlux
  rw [mul_assoc, ← Real.exp_add]
  congr 2
  ring

private theorem bg_shift (d E : ℝ) : background E = background d * Real.exp (d-E) := by
  simp only [background, ← Real.exp_add]
  congr 1
  ring

private theorem above_threshold {S θ W d E : ℝ} (hθ : 0 < θ) (hCold : θ ≤ 1)
    (hEdge : differentialFlux S θ (W+d) ≤ background d) (hE : d ≤ E) :
    differentialFlux S θ (W+E) ≤ background E := by
  rw [photo_shift S θ W d E, bg_shift d E]
  apply mul_le_mul hEdge _ (Real.exp_pos _).le (Real.exp_pos _).le
  apply Real.exp_le_exp.mpr
  apply (div_le_iff₀ hθ).mpr
  nlinarith [mul_nonneg (sub_nonneg.mpr hE) (sub_nonneg.mpr hCold)]

private theorem below_threshold {S θ W d E : ℝ} (hθ : 0 < θ) (hCold : θ ≤ 1)
    (hEdge : background d ≤ differentialFlux S θ (W+d)) (hE : E ≤ d) :
    background E ≤ differentialFlux S θ (W+E) := by
  rw [photo_shift S θ W d E, bg_shift d E]
  apply mul_le_mul hEdge _ (Real.exp_pos _).le ((Real.exp_pos _).le.trans hEdge)
  apply Real.exp_le_exp.mpr
  apply (le_div_iff₀ hθ).mpr
  nlinarith [mul_nonneg (sub_nonneg.mpr hE) (sub_nonneg.mpr hCold)]

private theorem edge_lt_of_current_bound {j S θ W d : ℝ} (hd : 0 ≤ d)
    (hθ : 0 < θ) (hCold : θ ≤ 1) (hGap : 1 - j < θ)
    (hCurrent : θ * differentialFlux S θ (W+d) ≤ background d - j) :
    differentialFlux S θ (W+d) < background d := by
  have hAtZero : background d ≤ 1 := Real.exp_le_one_iff.mpr (neg_nonpos.mpr hd)
  by_contra! h
  nlinarith [mul_nonneg (sub_nonneg.mpr hCold) (sub_nonneg.mpr hAtZero),
    mul_le_mul_of_nonneg_left h hθ.le]

private theorem cold_excess {K y : ℝ} (hK : 1 ≤ 2*K) (hy : 0 < y) :
    Real.sqrt Real.pi * Real.exp (-y) < coldDensity K (-y) := by
  have hKpos : 0 < K := by linarith
  have hyK : y / K ≤ 2*y := (div_le_iff₀ hKpos).mpr (by nlinarith [mul_le_mul_of_nonneg_left hK hy.le])
  have hRoot : Real.sqrt (1+y/K) ≤ 1+y := by
    apply (Real.sqrt_le_iff).mpr
    constructor <;> nlinarith [sq_nonneg y]
  have hStrict : Real.sqrt (1+y/K) < Real.exp y :=
    hRoot.trans_lt (by linarith [Real.add_one_lt_exp hy.ne'])
  have hr : 0 < Real.sqrt (1+y/K) := by positivity
  rw [coldDensity, neg_div, sub_neg_eq_add, Real.exp_neg, ← div_eq_mul_inv]
  exact (div_lt_div_iff_of_pos_left (Real.sqrt_pos_of_pos Real.pi_pos) (Real.exp_pos y) hr).mpr hStrict

private theorem equilibrium_density (y : ℝ) :
    density (fun v => 2 * background (y+v^2)) = Real.sqrt Real.pi * Real.exp (-y) := by
  have eqn : (fun v => 2 * background (y+v^2)) = halfMaxwellian (2 * Real.exp (-y)) 1 := by
    funext v
    simp [background, halfMaxwellian, neg_add_rev, Real.exp_add]
    ring
  rw [density, eqn, integral_halfMaxwellian _ one_pos, mul_one]
  ring

private theorem equilibrium_integrable (y : ℝ) : IntegrableOn (fun v => 2 * background (y+v^2)) (Ioi 0) := by
  have h := ((integrable_exp_neg_mul_sq (b := 1) one_pos).const_mul (2 * Real.exp (-y))).integrableOn
    (s := Ioi 0)
  convert h using 2 with v
  simp [background, neg_add_rev, Real.exp_add]
  ring

private theorem admissible_maxwell {j S θ K : ℝ} (hj : 0 < j) (hS : 0 < S)
    (hθ : 0 < θ) (hK : 0 < K) : Admissible (maxwellInput j S θ K) := by
  have hn : neutral (fun v => background (v^2) + background (v^2)) (coldDensity K 0) := by
    constructor
    · simpa only [zero_add, two_mul] using equilibrium_integrable 0
    · simpa [coldDensity, two_mul] using equilibrium_density 0
  refine ⟨hj, hK, ?_, ?_, integrableOn_exp_neg_Ioi 0, photo_integrable hθ S 0, ?_, hn⟩
  · simpa [maxwellInput, coldDensity] using Real.sqrt_pos_of_pos Real.pi_pos
  · intro E _
    refine ⟨(Real.exp_pos _).le, (Real.exp_pos _).le, ?_⟩
    change 0 ≤ S / θ * Real.exp (-E/θ)
    positivity
  · change 0 < tail (differentialFlux S θ) 0
    simpa [tail, integral_differentialFlux _ _ hθ, escapingFlux] using hS

/-- No upward neutral path can be attached at any positive depth once the
passing emission lies below the incident Maxwellian at the valley threshold. -/
theorem no_far_match_of_edge_bound {j S θ K start y : ℝ} {x : Trial}
    (hθ : 0 < θ) (hCold : θ ≤ 1) (hK : 1 ≤ 2*K) (hStart : 0 ≤ start)
    (hEdge : differentialFlux S θ (x.wall+x.depth) ≤ background x.depth) :
    ¬ FarMatch (maxwellInput j S θ K) x start y := by
  intro m
  have hn := m.neutrality start le_rfl
  have hDepth := m.positive start le_rfl
  have hUpper : density (farPhase (maxwellInput j S θ K) x start) ≤
      density (fun v => 2 * background (x.farDepth start + v^2)) := by
    apply setIntegral_mono_on hn.1 (equilibrium_integrable _) measurableSet_Ioi
    intro v _
    dsimp only [farPhase, maxwellInput]
    split_ifs with h
    · unfold relax
      ring_nf
      exact le_rfl
    · have hPhoto := above_threshold hθ hCold hEdge (le_of_not_gt h)
      linarith [relax_le hPhoto (le_refl (background (x.farDepth start + v^2))) hStart]
  rw [hn.2, equilibrium_density] at hUpper
  exact (cold_excess hK hDepth).not_ge hUpper

private theorem no_inner {j S θ K : ℝ} {x : Trial} (hd : 0 < x.depth)
    (hθ : 0 < θ) (hCold : θ ≤ 1) (hGap : 1-j < θ) (hK : 1 ≤ 2*K)
    (hCur : innerCurrent (maxwellInput j S θ K) x = 0) :
    ¬ FarMatch (maxwellInput j S θ K) x 0 (-x.band) := by
  simp only [innerCurrent, maxwellInput, bg_tail, photo_tail hθ] at hCur
  exact no_far_match_of_edge_bound hθ hCold hK le_rfl
    (edge_lt_of_current_bound hd.le hθ hCold hGap (by linarith)).le

private theorem turn_nonneg {i : Input} {x : Trial} {well : Bool} (m : OuterMatch i x well)
    {E : ℝ} (hE : E ∈ Ioo (-x.band) x.depth) : 0 ≤ turn x E := by
  have hg := m.gap_pos
  have hUpper : (x.depth - E) / gap x < 1 := (div_lt_one hg).mpr (by unfold gap; linarith [hE.1])
  have hs : Real.sqrt ((x.depth - E) / gap x) ∈ Ioo 0 1 := by
    refine ⟨Real.sqrt_pos_of_pos (div_pos (sub_pos.mpr hE.2) hg), ?_⟩
    exact (Real.sqrt_lt' one_pos).mpr (by simpa using hUpper)
  have ht := m.decreasing
  rw [← m.atBand]
  cases well
  · exact (ht ⟨hs.1, hs.2.le⟩ ⟨one_pos, le_rfl⟩ hs.2).le
  · exact (ht ⟨hs.1.le, hs.2.le⟩ ⟨zero_le_one, le_rfl⟩ hs.2).le

private theorem roundtrip_eq (j S θ K : ℝ) (x : Trial) (E : ℝ) :
    returning (maxwellInput j S θ K) x 0 E =
      relax (relax (differentialFlux S θ (x.wall+E)) (background (max 0 E)) (turn x E))
        (background (max 0 E)) (turn x E) := by
  simp [returning, targets, maxwellInput]

private theorem photo_interval {θ : ℝ} (hθ : 0 < θ) (S W a b : ℝ) (hab : a ≤ b) :
    (∫ E in a..b, differentialFlux S θ (W+E)) =
      tail (differentialFlux S θ) (W+a) - tail (differentialFlux S θ) (W+b) := by
  rw [intervalIntegral.integral_comp_add_left]
  exact (intervalIntegral.integral_Ioi_sub_Ioi (photo_integrable hθ S _) (add_le_add_right hab W)).symm

private theorem outer_edge_lt {j S θ K : ℝ} {x : Trial} (hd : 0 < x.depth)
    (m : OuterMatch (maxwellInput j S θ K) x true)
    (hCur : outerCurrent (maxwellInput j S θ K) x = 0)
    (hθ : 0 < θ) (hCold : θ ≤ 1) (hGap : 1-j < θ) :
    differentialFlux S θ (x.wall+x.depth) < background x.depth := by
  by_contra! hEdge
  have hab : -x.band ≤ x.depth := by have := m.gap_pos; unfold gap at this; linarith
  have hRet : (∫ E in -x.band..x.depth, returning (maxwellInput j S θ K) x 0 E) ≤
      ∫ E in -x.band..x.depth, differentialFlux S θ (x.wall+E) := by
    apply intervalIntegral.integral_mono_on_of_le_Ioo hab m.returnIntegrable
      (Continuous.intervalIntegrable (by unfold differentialFlux; fun_prop) _ _)
    intro E hE
    have hle : background (max 0 E) ≤ differentialFlux S θ (x.wall+E) :=
      (Real.exp_le_exp.mpr (neg_le_neg (le_max_right 0 E))).trans
        (below_threshold hθ hCold hEdge hE.2.le)
    rw [roundtrip_eq]
    exact relax_le (relax_le le_rfl hle (turn_nonneg m hE)) hle (turn_nonneg m hE)
  rw [photo_interval hθ _ _ _ _ hab, ← sub_eq_add_neg, photo_tail hθ S (x.wall+x.depth)] at hRet
  change tail background x.depth + (∫ E in -x.band..x.depth, returning (maxwellInput j S θ K) x 0 E)
    - tail (differentialFlux S θ) (x.wall-x.band) - j = 0 at hCur
  rw [bg_tail] at hCur
  exact (edge_lt_of_current_bound hd.le hθ hCold hGap (by linarith)).not_ge hEdge

/-- Quantifies over every depth and both outer paths. Any globally matched branch
in this temperature and current range must be the positive-wall no-well branch. -/
theorem only_no_well {j S θ K : ℝ} (hθ : 0 < θ) (hCold : θ ≤ 1)
    (hGap : 1-j < θ) (hK : 1 ≤ 2*K) {k : Branch}
    (h : HasBranch (maxwellInput j S θ K) k) : k = .B_nw := by
  obtain ⟨x, _, hx⟩ := h
  cases k with
  | A =>
    obtain ⟨hd, _, _, _, hCur, hFar, _⟩ := hx
    exact (no_inner hd hθ hCold hGap hK hCur hFar).elim
  | C =>
    obtain ⟨hd, _, _, _, hCur, hFar, _⟩ := hx
    exact (no_inner hd hθ hCold hGap hK hCur hFar).elim
  | B_out =>
    obtain ⟨hd, _, m, hCur, hFar, _⟩ := hx
    have hTime := m.endpoint
    exact (no_far_match_of_edge_bound hθ hCold hK hTime.1.le
      (outer_edge_lt hd m hCur hθ hCold hGap).le hFar).elim
  | B_nw => rfl

/-- For weak positive emission even the last branch cannot balance current. -/
theorem no_branch_of_weak_emission {j S θ K : ℝ} (hS : 0 ≤ S) (hWeak : S < 1-j)
    (hθ : 0 < θ) (hCold : θ ≤ 1) (hGap : 1-j < θ) (hK : 1 ≤ 2*K) (k : Branch) :
    ¬ HasBranch (maxwellInput j S θ K) k := by
  intro h
  obtain rfl := only_no_well hθ hCold hGap hK h
  obtain ⟨x, _, hd, hb, m, hCur, _⟩ := h
  have hab : -x.band ≤ x.depth := by rw [hd]; linarith
  have hReturn : 0 ≤ ∫ E in -x.band..x.depth, returning (maxwellInput j S θ K) x 0 E := by
    have hMono := intervalIntegral.integral_mono_on_of_le_Ioo (f := fun _ => (0 : ℝ))
      hab intervalIntegrable_const m.returnIntegrable (fun E hE => by
        rw [roundtrip_eq]
        have hp : 0 ≤ differentialFlux S θ (x.wall+E) := by unfold differentialFlux; positivity
        have hq := (Real.exp_pos (-(max 0 E))).le
        exact relax_nonneg (relax_nonneg hp hq (turn_nonneg m hE)) hq (turn_nonneg m hE))
    simpa using hMono
  have hTrans : tail (differentialFlux S θ) (x.wall-x.band) ≤ S := by
    rw [tail, integral_differentialFlux _ _ hθ, escapingFlux]
    exact mul_le_of_le_one_right hS (Real.exp_le_one_iff.mpr
      (div_nonpos_of_nonpos_of_nonneg (by linarith [m.wallAbove]) hθ.le))
  change tail background x.depth + (∫ E in -x.band..x.depth, returning (maxwellInput j S θ K) x 0 E)
    - tail (differentialFlux S θ) (x.wall-x.band) - j = 0 at hCur
  rw [bg_tail] at hCur
  rw [show background x.depth = 1 by simp [background, hd]] at hCur
  linarith

/-- A far-neutral example with positive emission, positive available current and
a proton-to-electron mass ratio of 1836. The inequalities have strict slack. -/
theorem counterexample_to_universal_selection :
    let i := maxwellInput (1/2) (1/4) (3/4) (1836/(16*Real.pi))
    Admissible i ∧ i.ionFlux < tail i.inward 0 ∧
      tail i.inward (Real.log (4/3)) = i.ionFlux + tail i.emission 0 ∧ ¬ UniqueBranch i := by
  refine ⟨admissible_maxwell (by norm_num) (by norm_num) (by norm_num) (by positivity), ?_, ?_, ?_⟩
  · change (1:ℝ)/2 < tail background 0
    rw [bg_tail]
    norm_num [background]
  · change tail background _ = 1/2 + tail (differentialFlux (1/4) (3/4)) 0
    rw [bg_tail, background, Real.exp_neg, Real.exp_log (by norm_num)]
    norm_num [tail, integral_differentialFlux _ _ (by norm_num : 0 < (3:ℝ)/4), escapingFlux]
  rintro ⟨k, hk, _⟩
  apply no_branch_of_weak_emission (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) _ k hk
  rw [← mul_div_assoc]
  apply (le_div_iff₀ (by positivity : 0 < 16*Real.pi)).mpr
  linarith [Real.pi_le_four]

end
end SheathModel.Presheath
