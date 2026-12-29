-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import MsrTrim.Route

/-!
# One certificate for all machines

Two machines round differently, so the router of a layer sees slightly different inputs and computes slightly different scores. If the cut experts stay
out by a margin, this does not matter: `excluded_in_ball` covers every input within a Euclidean distance `r` of the recorded one and every machine whose
scores are off by at most `τ`.
-/

namespace MsrTrim

open Lean.Grind Std CertEdit

universe u

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- Expert `j` stays ahead of expert `e`. `w` are the rows of the router, `x0` is the recorded input, `x` the real one, `g` are the computed scores. -/
theorem ahead_in_ball {n : Nat} {w : Nat → Nat → K} {x0 x g : Nat → K} {j e : Nat} {L r τ : K} (hL : NormLe n (fun i => w j i - w e i) L)
    (hx : NormLe n (fun i => x i - x0 i) r) (hj : Near (g j - dot n (w j) x) τ) (he : Near (g e - dot n (w e) x) τ)
    (hm : L * r + 2 * τ < dot n (w j) x0 - dot n (w e) x0) : g e < g j := by
  have h1 := hL.dot_near hx
  have e1 : dot n (fun i => w j i - w e i) (fun i => x i - x0 i) = (dot n (w j) x - dot n (w e) x) - (dot n (w j) x0 - dot n (w e) x0) := by
    rw [dot_sub_right, dot_sub_left, dot_sub_left]
  rw [e1] at h1
  unfold Near at h1 hj he; grind

variable [DecidableLT K] [DecidableEq K]

/-- **Certificate of a layer at a position.** For each cut expert there are `k` experts that stay ahead of it. Then no cut expert is chosen, for any input in
the ball and any scores within the tolerance. -/
theorem excluded_in_ball {n E k : Nat} {w : Nat → Nat → K} {x0 x g : Nat → K} {cut : Nat → Bool} {r τ : K} (dom : Nat → Nat → Bool)
    (hk : ∀ e, e < E → cut e = true → k ≤ (List.range E).countP (dom e))
    (hm : ∀ e, e < E → cut e = true → ∀ j, j < E → dom e j = true →
      ∃ L, NormLe n (fun i => w j i - w e i) L ∧ L * r + 2 * τ < dot n (w j) x0 - dot n (w e) x0)
    (hx : NormLe n (fun i => x i - x0 i) r) (hg : ∀ e, e < E → Near (g e - dot n (w e) x) τ) :
    ∀ e, e < E → cut e = true → k ≤ rank (better g) whole E e := by
  intro e he hc
  refine le_rank_of_dominators (dom e) (hk e he hc) fun j hj hd => ?_
  obtain ⟨L, hL, h⟩ := hm e he hc j hj hd
  have := ahead_in_ball hL hx (hg j hj) (hg e he) h
  simp [better, this]

/-- The same, stated as what the network does: the chosen experts are the same with and without the cut. -/
theorem route_eq_in_ball {n E k : Nat} {w : Nat → Nat → K} {x0 x g : Nat → K} {cut : Nat → Bool} {r τ : K} (dom : Nat → Nat → Bool)
    (hk : ∀ e, e < E → cut e = true → k ≤ (List.range E).countP (dom e))
    (hm : ∀ e, e < E → cut e = true → ∀ j, j < E → dom e j = true →
      ∃ L, NormLe n (fun i => w j i - w e i) L ∧ L * r + 2 * τ < dot n (w j) x0 - dot n (w e) x0)
    (hx : NormLe n (fun i => x i - x0 i) r) (hg : ∀ e, e < E → Near (g e - dot n (w e) x) τ) :
    route (better g) cut E k = route (better g) whole E k :=
  route_eq (better_isOrder g) (excluded_in_ball dom hk hm hx hg)

end MsrTrim
