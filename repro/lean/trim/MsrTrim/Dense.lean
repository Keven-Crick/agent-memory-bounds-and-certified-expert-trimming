-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertEdit.Top1

/-!
# Cutting neurons or directions of a dense MLP

A dense MLP adds `W a` to the hidden state, where `a` are the activations of its neurons. Cutting a set of neurons sets their activations to zero. Cutting `k` directions,
for example a slice of the singular value decomposition, takes `U (Vᵀ a)` away. Both have the form `h - U c` with `k` coefficients `c` that can be read off in the uncut
network, so the change of every score is an inner product of length `k`.

There is no counterpart to a router here: a cut neuron leaves an input alone only if its activation is zero there (`free_iff`). In networks with smooth gates that
practically never happens, so all certificates need a lead. `signed_top1` uses the actual coefficients with their signs, which is never worse than a bound by
norms (`signed_of_norm`).
-/

namespace MsrTrim

open Lean.Grind Std CertEdit

universe u

section Exact

variable {K : Type u} [Field K]

/-- Activations after the cut. -/
def kept (cut : Nat → Bool) (a : Nat → K) (i : Nat) : K := if cut i then 0 else a i
/-- The part of the activations that the cut removes. -/
def gone (cut : Nat → Bool) (a : Nat → K) (i : Nat) : K := if cut i then a i else 0

theorem cut_output (W : Nat → Nat → K) (n : Nat) (cut : Nat → Bool) (a : Nat → K) (i : Nat) :
    mulVec W n (kept cut a) i = mulVec W n a i - mulVec W n (gone cut a) i := by
  show dot n _ _ = dot n _ _ - dot n _ _
  rw [← dot_sub_right]
  exact sumTo_congr fun j _ => by simp only [kept, gone]; cases cut j <;> simp <;> grind

/-- The score of token `j` changes by the inner product of the removed activations with row `j` of the head, taken back through `W`. -/
theorem cut_score (d n : Nat) (g W : Nat → Nat → K) (h a : Nat → K) (cut : Nat → Bool) (j : Nat) :
    score d g (fun i => h i + mulVec W n (kept cut a) i) j =
      score d g (fun i => h i + mulVec W n a i) j - dot n (tMulVec W d (g j)) (gone cut a) := by
  have e : (fun i => h i + mulVec W n (kept cut a) i) = fun i => (h i + mulVec W n a i) - mulVec W n (gone cut a) i := by
    funext i; rw [cut_output]; grind
  unfold score
  rw [e, dot_sub_right, dot_mulVec]

/-- The same for `k` directions: the cut takes `U c` away, with the coefficients `c = Vᵀ a`. -/
theorem slice_score (d k : Nat) (g U : Nat → Nat → K) (h c : Nat → K) (j : Nat) :
    score d g (fun i => h i - mulVec U k c i) j = score d g h j - dot k (tMulVec U d (g j)) c := by
  unfold score; rw [dot_sub_right, dot_mulVec]

/-- **When is a cut free?** If the output vectors of the cut neurons are linearly independent, the cut leaves the output for the activations `a` unchanged
if and only if every cut neuron is silent on `a`. -/
theorem free_iff {W : Nat → Nat → K} {d n : Nat} {cut : Nat → Bool} {a : Nat → K}
    (hW : ∀ c : Nat → K, (∀ i, i < n → cut i = false → c i = 0) → (∀ i, i < d → mulVec W n c i = 0) → ∀ i, i < n → c i = 0) :
    (∀ i, i < d → mulVec W n (kept cut a) i = mulVec W n a i) ↔ ∀ i, i < n → cut i = true → a i = 0 := by
  constructor
  · intro h i hi hc
    have h1 := hW (gone cut a) (fun j _ hj => by simp [gone, hj]) (fun j hj => by have := h j hj; rw [cut_output] at this; grind) i hi
    simpa [gone, hc] using h1
  · intro h i _
    rw [cut_output]
    have : mulVec W n (gone cut a) i = 0 := sumTo_eq_zero fun j hj => by
      show W i j * gone cut a j = 0
      unfold gone; cases hc : cut j with
      | true => simp only [↓reduceIte]; rw [h j hj hc]; grind
      | false => simp; grind
    rw [this]; grind

end Exact

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- **Certificate for a dense cut in the last layer.** `s j` is the score of token `j` in the uncut network and `G j` row `j` of the head in the coordinates of
the cut; the cut subtracts `G j · c`. The recorded coefficients are `c0`, the real ones lie within `r` of them. `z` are the logits that a machine computes for the cut
network, off by at most `τ j` in units of the scores, before the positive factor `ρ` of the normalization. -/
theorem signed_top1 {V k : Nat} {G : Nat → Nat → K} {s c c0 z τ : Nat → K} {t : Nat} {r ρ : K} (hρ : 0 < ρ) (ht : t < V) (hc : NormLe k (fun a => c a - c0 a) r)
    (hz : ∀ j, j < V → Near (z j - ρ * (s j - dot k (G j) c)) (ρ * τ j))
    (hm : ∀ j, j < V → j ≠ t → ∃ L, NormLe k (fun a => G t a - G j a) L ∧ dot k (fun a => G t a - G j a) c0 + L * r + (τ j + τ t) < s t - s j) :
    IsTop1 V z t := by
  refine ⟨ht, fun j hj hjt => ?_⟩
  obtain ⟨L, hL, h⟩ := hm j hj hjt
  have h1 := hL.dot_near hc
  rw [dot_sub_right, dot_sub_left] at h1
  rw [dot_sub_left] at h h1
  have h2 := hz j hj
  have h3 := hz t ht
  have h4 : 0 < (s t - dot k (G t) c) - (s j - dot k (G j) c) - (τ j + τ t) := by unfold Near at h1; grind
  have h5 := OrderedRing.mul_pos hρ h4
  unfold Near at h2 h3; grind

/-- A certificate by norms alone is a special case: the signed one is never weaker. -/
theorem signed_of_norm {k : Nat} {D c0 : Nat → K} {L n r lead : K} (hL : NormLe k D L) (hn : NormLe k c0 n) (h : L * (n + r) < lead) : dot k D c0 + L * r < lead := by
  have h1 := (hL.dot_near hn).2
  grind

end MsrTrim
