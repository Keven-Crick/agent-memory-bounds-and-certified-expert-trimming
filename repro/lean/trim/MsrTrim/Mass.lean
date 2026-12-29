-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertEdit.Top1

/-!
# When a cut expert would have been chosen: the bound in terms of its weight

The output of a layer is `Σ p e * v e` with the weights `p` of the router and the outputs `v` of the experts. Let the cut experts carry the weight `m` in total,
and let no output be longer than `B`. There are two ways to go on without them:

* drop them: the output moves by at most `m B` (`drop_bound`);
* let the next experts take their places and share the weight again: it moves by at most `2 m B` (`reroute_bound`), and no better constant is possible
  (`Sharp.reroute_tight`).

In the last layer this gives a certificate for the top token (`small_mass_top1`). In earlier layers the later ones would enter with their Lipschitz constants, and
no useful bound is known.
-/

namespace MsrTrim

open Lean.Grind Std CertEdit

universe u

/-- Output of a mixture of `E` experts at coordinate `i`. -/
def mix {K : Type u} [Field K] (E : Nat) (p : Nat → K) (v : Nat → Nat → K) (i : Nat) : K := sumTo (fun e => p e * v e i) E

/-- Total weight of the cut experts. -/
def cutMass {K : Type u} [Field K] (cut : Nat → Bool) (p : Nat → K) (E : Nat) : K := sumTo (fun e => if cut e then p e else 0) E

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- Triangle inequality for a finite sum of vectors. -/
theorem NormLe.sum {d E : Nat} {u : Nat → Nat → K} {b : Nat → K} (h : ∀ e, e < E → NormLe d (u e) (b e)) :
    NormLe d (fun i => sumTo (fun e => u e i) E) (sumTo b E) := by
  induction E with
  | zero =>
    refine ⟨by simp only [sumTo]; grind, ?_⟩
    have : dot d (fun i => sumTo (fun e => u e i) 0) (fun i => sumTo (fun e => u e i) 0) = 0 := sumTo_eq_zero fun i _ => by simp only [sumTo]; grind
    rw [this]; simp only [sumTo]; grind
  | succ E ih => exact (ih fun e he => h e (by omega)).add (h E (by omega))

theorem NormLe.smul {d : Nat} {x : Nat → K} {b c a : K} (hx : NormLe d x b) (hc : Near c a) : NormLe d (fun i => c * x i) (a * b) := by
  refine ⟨OrderedRing.mul_nonneg hc.nonneg hx.1, ?_⟩
  have e : dot d (fun i => c * x i) (fun i => c * x i) = c * c * dot d x x := by unfold dot; rw [← sumTo_mul_left]; exact sumTo_congr fun i _ => by grind
  have h1 := (hc.mul hc).2
  have h2 := OrderedRing.mul_le_mul_of_nonneg_right h1 (dot_self_nonneg d x)
  have h3 := OrderedRing.mul_le_mul_of_nonneg_left hx.2 (mul_self_nonneg a)
  rw [e]; grind

/-- Two mixtures of the same experts differ by at most `B` times the sum of the differences of their weights. -/
theorem mix_diff {d E : Nat} {p q b : Nat → K} {v : Nat → Nat → K} {B : K} (hv : ∀ e, e < E → NormLe d (v e) B) (hb : ∀ e, e < E → Near (p e - q e) (b e)) :
    NormLe d (fun i => mix E p v i - mix E q v i) (sumTo b E * B) := by
  have h := NormLe.sum (u := fun e i => (p e - q e) * v e i) (b := fun e => b e * B) fun e he => NormLe.smul (hv e he) (hb e he)
  rw [sumTo_mul_right] at h
  refine h.congr fun i _ => ?_
  show sumTo _ E - sumTo _ E = sumTo _ E
  rw [← sumTo_sub]; exact sumTo_congr fun e _ => by grind

/-- **Dropping.** The cut experts give nothing, the others keep their weights. -/
theorem drop_bound {d E : Nat} {p : Nat → K} {v : Nat → Nat → K} {cut : Nat → Bool} {B : K} (hp : ∀ e, e < E → 0 ≤ p e) (hv : ∀ e, e < E → NormLe d (v e) B) :
    NormLe d (fun i => mix E p v i - mix E (fun e => if cut e then 0 else p e) v i) (cutMass cut p E * B) := by
  refine mix_diff hv fun e he => ?_
  have := hp e he
  unfold Near; cases cut e <;> simp <;> grind

/-- **Rerouting.** The new weights `q` are zero on the cut experts and not smaller than the old ones elsewhere, and both sum to 1. -/
theorem reroute_bound {d E : Nat} {p q : Nat → K} {v : Nat → Nat → K} {cut : Nat → Bool} {B : K} (hp : ∀ e, e < E → 0 ≤ p e) (hv : ∀ e, e < E → NormLe d (v e) B)
    (hq0 : ∀ e, e < E → cut e = true → q e = 0) (hq : ∀ e, e < E → cut e = false → p e ≤ q e) (hp1 : sumTo p E = 1) (hq1 : sumTo q E = 1) :
    NormLe d (fun i => mix E p v i - mix E q v i) (2 * cutMass cut p E * B) := by
  have h := mix_diff (p := p) (q := q) (b := fun e => 2 * (if cut e then p e else 0) + (q e - p e)) hv fun e he => by
    have h1 := hp e he
    cases hc : cut e with
    | true => have h2 := hq0 e he hc; unfold Near; simp; grind
    | false => have h2 := hq e he hc; unfold Near; simp; grind
  have e1 : sumTo (fun e => 2 * (if cut e then p e else 0) + (q e - p e)) E = 2 * cutMass cut p E := by
    rw [sumTo_add, sumTo_mul_left, sumTo_sub, hp1, hq1]; unfold cutMass; grind
  rwa [e1] at h

/-- Renormalizing over the chosen experts satisfies the hypothesis of `reroute_bound`: a weight `s / Z` does not shrink if the total `Z` does not grow. It does not,
because the experts that move up have smaller scores than the ones they replace. -/
theorem renormalized_le {s Z Z' : K} (hs : 0 ≤ s) (hZ' : 0 < Z') (h : Z' ≤ Z) : s / Z ≤ s / Z' := by
  have hZ : 0 < Z := Std.lt_of_lt_of_le hZ' h
  have h1 := OrderedRing.mul_pos hZ hZ'
  refine le_of_mul_le h1 ?_
  have e1 : Z * Z' * (s / Z) = Z' * s := by grind
  have e2 : Z * Z' * (s / Z') = Z * s := by grind
  rw [e1, e2]
  exact OrderedRing.mul_le_mul_of_nonneg_right h hs

/-- **Top token of the last layer.** `h` is the hidden state without the mixture. If the lead of token `t` over every other token `j` exceeds the distance `L j` of their rows
in the head times the bound `D` for the change of the mixture, `t` stays on top. With `drop_bound` `D` is `m B`, with `reroute_bound` `2 m B`. -/
theorem small_mass_top1 {V d E : Nat} {g : Nat → Nat → K} {h : Nat → K} {p q : Nat → K} {v : Nat → Nat → K} {t : Nat} {D : K} {L : Nat → K} (ht : t < V)
    (hD : NormLe d (fun i => mix E p v i - mix E q v i) D) (hL : ∀ j, j < V → j ≠ t → NormLe d (fun i => g t i - g j i) (L j))
    (hm : ∀ j, j < V → j ≠ t → L j * D < score d g (fun i => h i + mix E p v i) t - score d g (fun i => h i + mix E p v i) j) :
    IsTop1 V (score d g fun i => h i + mix E q v i) t := by
  have h1 := top1_preserved_pairwise (h := fun i => h i + mix E p v i) (Δ := fun i => mix E q v i - mix E p v i) ht hL ?_ hm
  · have e : (fun i => h i + mix E p v i + (mix E q v i - mix E p v i)) = fun i => h i + mix E q v i := by funext i; grind
    rwa [e] at h1
  · have h2 := NormLe.smul hD (c := -1) (a := 1) (by unfold Near; constructor <;> grind)
    have h3 : (1 : K) * D = D := by grind
    rw [h3] at h2
    exact h2.congr fun i _ => by grind

end MsrTrim
