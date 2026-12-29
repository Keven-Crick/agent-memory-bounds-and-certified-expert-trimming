-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertEdit.Edit

/-!
# The most likely token does not change

The last block of the network ends in `z j = E j · (γ ⊙ h) * ρ` with the root-mean-square factor `ρ > 0`. Since `ρ` is the same for
all tokens, the order of the logits is the order of the scores `g j · h` with `g j = E j ⊙ γ`.
-/

namespace CertEdit

open Lean.Grind Std

universe u

section Defs

variable {K : Type u} [Field K]

/-- Token `t` has the strictly largest value among the first `V` tokens. -/
def IsTop1 [LT K] (V : Nat) (z : Nat → K) (t : Nat) : Prop := t < V ∧ ∀ j, j < V → j ≠ t → z j < z t

/-- Score of token `j`, up to a positive factor its logit. -/
def score (d : Nat) (g : Nat → Nat → K) (h : Nat → K) (j : Nat) : K := dot d (g j) h

/-- Logit after the final normalization with factor `ρ`. -/
def logit (d : Nat) (E : Nat → Nat → K) (γ : Nat → K) (ρ : K) (h : Nat → K) (j : Nat) : K := dot d (E j) fun i => γ i * (h i * ρ)

theorem logit_eq (d : Nat) (E : Nat → Nat → K) (γ : Nat → K) (ρ : K) (h : Nat → K) (j : Nat) :
    logit d E γ ρ h j = ρ * score d (fun j i => E j i * γ i) h j := by
  unfold logit score dot; rw [← sumTo_mul_left]; exact sumTo_congr fun i _ => by grind

end Defs

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- The largest logit is decided by the scores alone, whatever the normalization factor. -/
theorem top1_logit_iff {V d : Nat} {E : Nat → Nat → K} {γ : Nat → K} {ρ : K} {h : Nat → K} {t : Nat} (hρ : 0 < ρ) :
    IsTop1 V (logit d E γ ρ h) t ↔ IsTop1 V (score d (fun j i => E j i * γ i) h) t := by
  unfold IsTop1
  refine and_congr_right fun _ => forall_congr' fun j => forall_congr' fun _ => forall_congr' fun _ => ?_
  rw [logit_eq, logit_eq]
  constructor
  · intro h1
    rcases Std.le_total (a := score d (fun j i => E j i * γ i) h t) (b := score d (fun j i => E j i * γ i) h j) with h2 | h2
    · have := OrderedRing.mul_le_mul_of_nonneg_left h2 (Std.le_of_lt hρ); grind
    · by_cases h3 : score d (fun j i => E j i * γ i) h j = score d (fun j i => E j i * γ i) h t
      · rw [h3] at h1; grind
      · grind
  · intro h1
    have := OrderedRing.mul_pos hρ (b := score d (fun j i => E j i * γ i) h t - score d (fun j i => E j i * γ i) h j) (by grind)
    grind

/-- Moving `h` by `Δ` moves the score of token `j` by at most `‖g j‖ ‖Δ‖`. -/
theorem score_drift {d : Nat} {g : Nat → Nat → K} {h Δ : Nat → K} {j : Nat} {L e : K} (hg : NormLe d (g j) L)
    (hΔ : NormLe d Δ e) : Near (score d g (fun i => h i + Δ i) j - score d g h j) (L * e) := by
  have : score d g (fun i => h i + Δ i) j - score d g h j = dot d (g j) Δ := by
    unfold score; rw [dot_add_right]; grind
  rw [this]; exact hg.dot_near hΔ

/-- **Top-1 preservation.** If token `t` leads every other token by more than `2 L e`, where `L` bounds the norms of the rows of
the head and `e` the change of the hidden state, then `t` stays the strictly largest. -/
theorem top1_preserved {V d : Nat} {g : Nat → Nat → K} {h Δ : Nat → K} {t : Nat} {L e : K} (ht : t < V)
    (hg : ∀ j, j < V → NormLe d (g j) L) (hΔ : NormLe d Δ e)
    (hm : ∀ j, j < V → j ≠ t → 2 * (L * e) < score d g h t - score d g h j) :
    IsTop1 V (score d g fun i => h i + Δ i) t := by
  refine ⟨ht, fun j hj hjt => ?_⟩
  have h1 := score_drift (h := h) (hg j hj) hΔ
  have h2 := score_drift (h := h) (hg t ht) hΔ
  have h3 := hm j hj hjt
  unfold Near at h1 h2; grind

/-- The same with a bound for each pair of tokens, which is sharper. -/
theorem top1_preserved_pairwise {V d : Nat} {g : Nat → Nat → K} {h Δ : Nat → K} {t : Nat} {e : K} {L : Nat → K} (ht : t < V)
    (hg : ∀ j, j < V → j ≠ t → NormLe d (fun i => g t i - g j i) (L j)) (hΔ : NormLe d Δ e)
    (hm : ∀ j, j < V → j ≠ t → L j * e < score d g h t - score d g h j) :
    IsTop1 V (score d g fun i => h i + Δ i) t := by
  refine ⟨ht, fun j hj hjt => ?_⟩
  have h1 := (hg j hj hjt).dot_near hΔ
  have h2 := hm j hj hjt
  rw [dot_sub_left] at h1
  unfold score at *
  rw [dot_add_right, dot_add_right]
  unfold Near at h1; grind

omit [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K] in
/-- An edit `h + U c` changes the score of token `j` by an inner product of length `k`, with row `j` of the head taken into the
column space of `U`. -/
theorem score_patched (d k : Nat) (g U : Nat → Nat → K) (h c : Nat → K) (j : Nat) :
    score d g (fun i => h i + mulVec U k c i) j = score d g h j + dot k (tMulVec U d (g j)) c := by
  unfold score; rw [dot_add_right, dot_mulVec]

/-- Top-1 preservation in the `k` coordinates of the edit, with one bound `L` for each competitor of `t`. The largest `e` that satisfies
the hypothesis is the radius of the prompt: no edit with coefficients of norm at most `e` can change its top token. -/
theorem top1_reduced {V k : Nat} {G : Nat → Nat → K} {s c : Nat → K} {t : Nat} {e : K} (ht : t < V) (hc : NormLe k c e)
    (hm : ∀ j, j < V → j ≠ t → ∃ L, NormLe k (fun a => G t a - G j a) L ∧ L * e < s t - s j) :
    IsTop1 V (fun j => s j + dot k (G j) c) t := by
  refine ⟨ht, fun j hj hjt => ?_⟩
  obtain ⟨L, hL, h2⟩ := hm j hj hjt
  have h1 := hL.dot_near hc
  rw [dot_sub_left] at h1
  unfold Near at h1; grind

/-- **End-to-end certificate for an edit of the last output projection.** `r` is the residual stream before the last MLP output is
added, `x` the input of the edited projection. Both depend only on the tokens so far, not on the edited weights. If token `t` leads
in the unedited network by more than the bound, it is the top token of the edited network, for every normalization factor. -/
theorem edited_top1 {V d n k m : Nat} {E W U Vm Q R : Nat → Nat → K} {γ r x : Nat → K} {t : Nat} {ρ₁ u ε v ρ p q b L : K}
    (hρ₁ : 0 < ρ₁) (hU : ∀ c b, NormLe k c b → NormLe d (mulVec U k c) (u * b)) (hε : 0 ≤ ε) (hv : 0 ≤ v) (hρ : 0 ≤ ρ)
    (hleak : leakSq Vm Q n k m ≤ ε * ε) (hV : frobSq Vm n k ≤ v * v) (hR : frobSq R d n ≤ ρ * ρ)
    (hp : NormLe m (tMulVec Q n x) p) (hq : NormLe n (residual Q n m x) q) (hb : NormLe n x b)
    (hL : ∀ j, j < V → NormLe d (fun i => E j i * γ i) L)
    (hm : ∀ j, j < V → j ≠ t → 2 * (L * (u * (ε * p + v * q) + ρ * b)) <
      score d (fun j i => E j i * γ i) (fun i => r i + mulVec W n x i) t - score d (fun j i => E j i * γ i) (fun i => r i + mulVec W n x i) j)
    (ht : t < V) :
    IsTop1 V (logit d E γ ρ₁ fun i => r i + mulVec (fun i j => W i j + (lowRank U Vm k i j + R i j)) n x i) t := by
  have e : (fun i => r i + mulVec (fun i j => W i j + (lowRank U Vm k i j + R i j)) n x i) =
      fun i => (r i + mulVec W n x i) + mulVec (fun i j => lowRank U Vm k i j + R i j) n x i := by
    funext i
    have : mulVec (fun i j => W i j + (lowRank U Vm k i j + R i j)) n x i =
        mulVec W n x i + mulVec (fun i j => lowRank U Vm k i j + R i j) n x i := by
      show sumTo _ n = sumTo _ n + sumTo _ n
      rw [← sumTo_add]; exact sumTo_congr fun j _ => by grind
    rw [this]; grind
  rw [e, top1_logit_iff hρ₁]
  exact top1_preserved ht hL (perturbation_bound hU hε hv hρ hleak hV hR hp hq hb) hm

end CertEdit
