module

public import SheathModel.NeutralValley
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Continuous fixed-reservoir presheath matching problem

Energy and potential use the same electron energy scale. The input distributions are
per unit normal energy for flux moments. The common conversion factor in the density
moment is absorbed into the density unit. The sheath uses potential as its independent
variable and its Poisson first integral (up to a positive constant).
-/

@[expose] public section

namespace SheathModel.Presheath
open Set MeasureTheory Filter

inductive Branch where
  | A | B_out | B_nw | C
  deriving DecidableEq

structure Input where
  inward : ℝ → ℝ
  outward : ℝ → ℝ
  emission : ℝ → ℝ
  ions : ℝ → ℝ
  ionFlux : ℝ
  ionLimit : ℝ

/-- The same input is used for all trial depths, edges and paths. -/
structure Trial where
  wall : ℝ
  band : ℝ
  depth : ℝ
  /-- Inverse optical path from the outer minimum (s=0) to the edge (s=1).
  For the no-well branch s→0 corresponds to infinity. -/
  path : ℝ → ℝ
  /-- Positive depth on the far side of a minimum, as a function of optical distance. -/
  farDepth : ℝ → ℝ
  /-- Optical distance at the turn of a background electron on the far side. -/
  farTurn : ℝ → ℝ

noncomputable section

def tail (f : ℝ → ℝ) (a : ℝ) := ∫ E in Ioi a, f E

def relax (initial target length : ℝ) :=
  Real.exp (-length) * initial + (1 - Real.exp (-length)) * target

def gap (x : Trial) := x.band + x.depth
def psi (x : Trial) (s : ℝ) := x.depth - gap x * s ^ 2
def turn (x : Trial) (E : ℝ) := x.path (Real.sqrt ((x.depth - E) / gap x))

def targets (i : Input) (d E : ℝ) : ℝ × ℝ :=
  let k := max 0 E
  let a := i.outward k
  let b := i.inward k
  let mix := if 0 < d then (1 - min 1 (k / d)) / 2 else 0
  (a + mix * (b-a), b - mix * (b-a))

def returning (i : Input) (x : Trial) (τ E : ℝ) :=
  let q := targets i x.depth E
  relax (relax (i.emission (x.wall + E)) q.1 (turn x E)) q.2 (turn x E - τ)

def farPhase (i : Input) (x : Trial) (τ v : ℝ) :=
  let E := x.farDepth τ + v ^ 2
  i.inward E + if E < x.depth then relax (i.inward E) (i.outward E) (τ - x.farTurn E)
    else relax (i.emission (x.wall + E)) (i.outward E) τ

def outerPhase (i : Input) (x : Trial) (s v : ℝ) :=
  let E := psi x s + v ^ 2
  let τ := x.path s
  let p := i.emission (x.wall + E)
  if E < x.depth then
    relax p (targets i x.depth E).1 τ + returning i x τ E
  else i.inward E + relax p (i.outward E) τ

/-- Density on the collisionless wall side. Reflections below the band return unchanged,
whereas electrons turning in the outer region undergo replacement on both legs. -/
def wallPhase (i : Input) (x : Trial) (outer : Bool) (φ v : ℝ) :=
  let E := v ^ 2 - φ
  let p := i.emission (x.wall + E)
  p + if x.depth ≤ E then i.inward E
      else if outer && decide (-x.band ≤ E) then returning i x 0 E else p

def upPhase (i : Input) (x : Trial) (φ v : ℝ) :=
  let E := v ^ 2 - φ
  i.inward E + if E < x.depth then i.inward E else i.emission (x.wall + E)

def density (f : ℝ → ℝ) := ∫ v in Ioi 0, f v
def neutral (f : ℝ → ℝ) (ions : ℝ) : Prop :=
  IntegrableOn f (Ioi 0) ∧ density f = ions

/-- Far-boundary normalization and flux conditions. The physical ion constitutive
law is supplied by the input (cold in the explicit counterexample). -/
structure Admissible (i : Input) : Prop where
  ionFlux_pos : 0 < i.ionFlux
  ionLimit_pos : 0 < i.ionLimit
  ionDensity_pos : 0 < i.ions 0
  nonneg : ∀ E ∈ Ici 0, 0 ≤ i.inward E ∧ 0 ≤ i.outward E ∧ 0 ≤ i.emission E
  incidentIntegrable : IntegrableOn i.inward (Ioi 0)
  emissionIntegrable : IntegrableOn i.emission (Ioi 0)
  source_pos : 0 < tail i.emission 0
  farNeutral : neutral (fun v => i.inward (v^2) + i.outward (v^2)) (i.ions 0)

/-- The upward neutral path, including the inverse turning-time relation and the far boundary. -/
structure FarMatch (i : Input) (x : Trial) (start startDepth : ℝ) : Prop where
  atStart : x.farDepth start = startDepth
  continuous : ContinuousOn x.farDepth (Ici start)
  decreasing : StrictAntiOn x.farDepth (Ici start)
  positive : ∀ τ ∈ Ici start, 0 < x.farDepth τ
  atInfinity : Tendsto x.farDepth atTop (nhds 0)
  turnBelow : ∀ E ∈ Ioo 0 startDepth, start ≤ x.farTurn E ∧ x.farDepth (x.farTurn E) = E
  turnAbove : ∀ E ∈ Icc startDepth x.depth, x.farTurn E = start
  neutrality : ∀ τ ∈ Ici start, neutral (farPhase i x τ) (i.ions (-x.farDepth τ))

/-- The neutral path on the surface side of an outer minimum or down to the far
reservoir for B_nw. Its energy coordinate is fixed by the potential, not by a mesh. -/
structure OuterMatch (i : Input) (x : Trial) (well : Bool) : Prop where
  gap_pos : 0 < gap x
  wallAbove : x.band < x.wall
  atBand : x.path 1 = 0
  decreasing : StrictAntiOn x.path (if well then Icc 0 1 else Ioc 0 1)
  continuous : ContinuousOn x.path (if well then Icc 0 1 else Ioc 0 1)
  endpoint : if well then
      0 < x.path 0 ∧ HasDerivWithinAt x.path 0 (Icc 0 1) 1
    else Tendsto x.path (nhdsWithin 0 (Ioi 0)) atTop
  neutrality : ∀ s ∈ (if well then Icc 0 1 else Ioc 0 1),
    neutral (outerPhase i x s) (i.ions (-psi x s))
  returnIntegrable : IntervalIntegrable (returning i x 0) volume (-x.band) x.depth

/-- Integral of electron excess from a field-free starting potential. -/
def fieldPrimitive (i : Input) (f : ℝ → ℝ → ℝ) (a φ : ℝ) :=
  ∫ u in a..φ, density (f u) - i.ions u

def realSegment (i : Input) (f : ℝ → ℝ → ℝ) (a b : ℝ) : Prop :=
  (∀ φ ∈ uIcc a b, IntegrableOn (f φ) (Ioi 0)) ∧
  IntervalIntegrable (fun φ => density (f φ) - i.ions φ) volume a b ∧
  ∀ φ ∈ Ioo (min a b) (max a b), 0 < fieldPrimitive i f a φ

/-- The field stays real in the open segment and is nonzero at a regular wall. -/
def regularWall (i : Input) (f : ℝ → ℝ → ℝ) (a W : ℝ) : Prop :=
  realSegment i f a W ∧ 0 < fieldPrimitive i f a W

def innerCurrent (i : Input) (x : Trial) :=
  tail i.inward x.depth - tail i.emission (x.wall + x.depth) - i.ionFlux

def outerCurrent (i : Input) (x : Trial) :=
  tail i.inward x.depth + (∫ E in -x.band..x.depth, returning i x 0 E) -
    tail i.emission (x.wall - x.band) - i.ionFlux

/-- Nondegenerate branch equations. A,C use a negative band. An outer minimum
has a fold at the band and a second, upward neutral path beyond the minimum. -/
def Matches (i : Input) (k : Branch) (x : Trial) : Prop :=
  x.wall < i.ionLimit ∧ (match k with
  | .A => 0 < x.depth ∧ -x.depth < x.band ∧ x.band < 0 ∧ -x.depth < x.wall ∧
      innerCurrent i x = 0 ∧ FarMatch i x 0 (-x.band) ∧
      regularWall i (wallPhase i x false) (-x.depth) x.wall ∧
      0 < density (wallPhase i x false (-x.depth)) - i.ions (-x.depth) ∧
      neutral (upPhase i x x.band) (i.ions x.band) ∧
      realSegment i (upPhase i x) (-x.depth) x.band ∧
      fieldPrimitive i (upPhase i x) (-x.depth) x.band = 0
  | .C => 0 < x.depth ∧ x.wall = -x.depth ∧ x.wall < x.band ∧ x.band < 0 ∧
      innerCurrent i x = 0 ∧ FarMatch i x 0 (-x.band) ∧
      neutral (upPhase i x x.band) (i.ions x.band) ∧ regularWall i (upPhase i x) x.band x.wall
  | .B_out => 0 < x.depth ∧ 0 < x.wall ∧
      OuterMatch i x true ∧ outerCurrent i x = 0 ∧ FarMatch i x (x.path 0) x.depth ∧
      neutral (wallPhase i x true x.band) (i.ions x.band) ∧ regularWall i (wallPhase i x true) x.band x.wall
  | .B_nw => x.depth = 0 ∧ 0 < x.band ∧ OuterMatch i x false ∧ outerCurrent i x = 0 ∧
      neutral (wallPhase i x true x.band) (i.ions x.band) ∧ regularWall i (wallPhase i x true) x.band x.wall)

def HasBranch (i : Input) (k : Branch) : Prop := ∃ x, Matches i k x

def UniqueBranch (i : Input) : Prop := ∃! k, HasBranch i k

/-- If C and A were both matched at the same reservoir, flux reflected below the A
barrier would force its valley to be deeper than the C wall, for any nonnegative
incident spectrum. Both roots and their outer paths may differ. -/
theorem inner_valley_deeper_than_c {i : Input} (hi : Admissible i) {a c : Trial}
    (ha : Matches i .A a) (hc : Matches i .C c)
    (reflected : 0 < ∫ E in 0..a.wall+a.depth, i.emission E) : c.depth < a.depth := by
  obtain ⟨_, had, _, _, hWall, hA, _⟩ := ha
  obtain ⟨_, _, hFloor, _, _, hC, _⟩ := hc
  have hDrop := intervalIntegral.integral_Ioi_sub_Ioi hi.emissionIntegrable
    (show 0 ≤ a.wall+a.depth by linarith)
  change tail i.emission 0 - tail i.emission (a.wall+a.depth) = _ at hDrop
  rw [innerCurrent, hFloor, neg_add_cancel] at hC
  unfold innerCurrent at hA
  have hLess : tail i.inward a.depth < tail i.inward c.depth := by linarith
  by_contra! hOrder
  have hDiff := intervalIntegral.integral_Ioi_sub_Ioi
    (hi.incidentIntegrable.mono_set (Ioi_subset_Ioi had.le)) hOrder
  change tail i.inward a.depth - tail i.inward c.depth = _ at hDiff
  have hNonneg : 0 ≤ ∫ E in a.depth..c.depth, i.inward E := intervalIntegral.integral_nonneg hOrder
    (fun E hE => (hi.nonneg E (had.le.trans hE.1)).1)
  linarith

end
end SheathModel.Presheath
