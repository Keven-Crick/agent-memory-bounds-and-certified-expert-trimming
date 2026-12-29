-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertEdit.Norm

/-!
# Cutting experts that are not chosen

In a mixture of experts a router orders the experts of a layer for each token, and the `k` best ones compute the output. Cutting an expert means that
it can no longer be chosen; the next one in the order moves up. `route_eq`: if every cut expert has at least `k` experts before it, the list of chosen
experts stays the same, in the same places. This is a statement about the order alone. It holds for the scores as a machine computes them, with
whatever rounding, and for every rule that breaks ties consistently.
-/

namespace MsrTrim

universe u

/-- `before j e`: expert `j` is preferred to expert `e`. -/
structure IsOrder (before : Nat → Nat → Bool) : Prop where
  irrefl : ∀ e, before e e = false
  trans : ∀ {a b c}, before a b = true → before b c = true → before a c = true

/-- Number of experts below `E` that are preferred to `e` and are not cut. -/
def rank (before : Nat → Nat → Bool) (cut : Nat → Bool) (E e : Nat) : Nat := (List.range E).countP fun j => before j e && !cut j

/-- Nothing is cut. -/
def whole : Nat → Bool := fun _ => false

/-- Expert `e` is among the `k` best that are not cut. -/
def chosen (before : Nat → Nat → Bool) (cut : Nat → Bool) (E k e : Nat) : Bool := !cut e && decide (rank before cut E e < k)

/-- The chosen experts in the order of their numbers, which is the order in which their outputs are added. -/
def route (before : Nat → Nat → Bool) (cut : Nat → Bool) (E k : Nat) : List Nat := (List.range E).filter (chosen before cut E k)

theorem countP_lt {α : Type} {p q : α → Bool} {l : List α} (h : ∀ x, x ∈ l → p x = true → q x = true) {a : α} (ha : a ∈ l) (hq : q a = true) (hp : p a = false) :
    l.countP p < l.countP q := by
  induction l with
  | nil => simp at ha
  | cons x l ih =>
    have h1 := List.countP_mono_left (p := p) (q := q) (l := l) fun y hy => h y (List.mem_cons_of_mem _ hy)
    simp only [List.countP_cons]
    rcases List.mem_cons.mp ha with rfl | ha
    · simp only [hp, hq]; simp; omega
    · have h2 := ih (fun y hy => h y (List.mem_cons_of_mem _ hy)) ha
      have h3 := h x List.mem_cons_self
      cases hx : p x with
      | false => simp only [Bool.false_eq_true, ↓reduceIte]; split <;> omega
      | true => rw [h3 hx]; simp only [↓reduceIte]; omega

variable {before : Nat → Nat → Bool} {cut : Nat → Bool} {E k : Nat}

theorem rank_whole (e : Nat) : rank before whole E e = (List.range E).countP fun j => before j e := by
  unfold rank whole; congr 1; funext j; simp

theorem rank_le_whole (e : Nat) : rank before cut E e ≤ rank before whole E e := by
  rw [rank_whole]; exact List.countP_mono_left fun j _ h => by simp only [Bool.and_eq_true] at h; exact h.1

/-- If every cut expert has `k` experts before it, none of them stands before an expert that is chosen after the cut. -/
theorem no_cut_before (hb : IsOrder before) (h : ∀ e, e < E → cut e = true → k ≤ rank before whole E e) {e : Nat} (he : rank before cut E e < k) :
    ∀ j, j < E → cut j = true → before j e = false := by
  -- induction on the place of the cut expert
  have key : ∀ n j, rank before whole E j ≤ n → j < E → cut j = true → before j e = false := by
    intro n
    induction n with
    | zero => intro j hn hj hc; have := h j hj hc; omega
    | succ n ih =>
      intro j hn hj hc
      cases hje : before j e with
      | false => rfl
      | true =>
        exfalso
        by_cases h1 : ∃ i, i < E ∧ cut i = true ∧ before i j = true
        · obtain ⟨i, hi, hci, hij⟩ := h1
          have h2 : rank before whole E i < rank before whole E j := by
            rw [rank_whole, rank_whole]
            exact countP_lt (fun x _ hx => hb.trans hx hij) (List.mem_range.mpr hi) hij (hb.irrefl i)
          have h3 := ih i (by omega) hi hci
          rw [hb.trans hij hje] at h3; exact Bool.noConfusion h3
        · -- nobody before `j` is cut, so all of them stand before `e` as well
          have h2 : rank before whole E j ≤ rank before cut E e := by
            rw [rank_whole]
            refine List.countP_mono_left fun x hx hxj => ?_
            have h3 : cut x = false := by
              cases hcx : cut x with
              | false => rfl
              | true => exact absurd ⟨x, List.mem_range.mp hx, hcx, hxj⟩ h1
            simp [hb.trans hxj hje, h3]
          have := h j hj hc; omega
  exact fun j => key _ j (Nat.le_refl _)

/-- The place of an expert that is chosen after the cut is the one that it had before. -/
theorem rank_eq (hb : IsOrder before) (h : ∀ e, e < E → cut e = true → k ≤ rank before whole E e) {e : Nat} (he : rank before cut E e < k) :
    rank before cut E e = rank before whole E e := by
  rw [rank_whole]; unfold rank
  apply List.countP_congr
  intro j hj
  have h1 := no_cut_before hb h he j (List.mem_range.mp hj)
  cases hc : cut j with
  | false => simp
  | true => simp [h1 hc]

/-- **The choice stays the same** if every cut expert has at least `k` experts before it. -/
theorem route_eq (hb : IsOrder before) (h : ∀ e, e < E → cut e = true → k ≤ rank before whole E e) : route before cut E k = route before whole E k := by
  unfold route
  apply List.filter_congr
  intro e he
  have he := List.mem_range.mp he
  unfold chosen
  cases hc : cut e with
  | true =>
    have := h e he hc
    show (false && _) = (true && decide (rank before whole E e < k))
    rw [Bool.false_and, Bool.true_and]; exact (decide_eq_false (by omega)).symm
  | false =>
    show (true && decide (rank before cut E e < k)) = (true && decide (rank before whole E e < k))
    rw [Bool.true_and, Bool.true_and, decide_eq_decide]
    exact ⟨fun h1 => by have := rank_eq hb h h1; omega, fun h1 => Nat.lt_of_le_of_lt (rank_le_whole e) h1⟩

/-- The converse: a cut that takes a chosen expert changes the list. -/
theorem route_ne {e : Nat} (he : e < E) (hc : cut e = true) (h : rank before whole E e < k) : route before cut E k ≠ route before whole E k := by
  intro h1
  have h2 : e ∈ route before whole E k := by
    unfold route; rw [List.mem_filter]; exact ⟨List.mem_range.mpr he, by simp [chosen, whole] at h ⊢; exact h⟩
  rw [← h1] at h2
  unfold route at h2; rw [List.mem_filter] at h2
  simp [chosen, hc] at h2

/-- No cut expert is ever chosen. -/
theorem not_cut_of_mem {e : Nat} (h : e ∈ route before cut E k) : cut e = false := by
  unfold route at h; rw [List.mem_filter] at h
  have := h.2; simp only [chosen, Bool.and_eq_true, Bool.not_eq_true'] at this; exact this.1

/-- Experts that are known to stand before `e` give a lower bound for its place. -/
theorem le_rank_of_dominators {e : Nat} (dom : Nat → Bool) (hk : k ≤ (List.range E).countP dom) (h : ∀ j, j < E → dom j = true → before j e = true) :
    k ≤ rank before whole E e := by
  rw [rank_whole]
  exact Nat.le_trans hk (List.countP_mono_left fun j hj hd => h j (List.mem_range.mp hj) hd)

/-! ## The order of scores -/

section Scores

open Std

variable {K : Type u} [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [DecidableLT K] [DecidableEq K]

/-- The larger score wins, and among equal scores the smaller number. -/
def better (g : Nat → K) (j e : Nat) : Bool := decide (g e < g j) || (decide (g j = g e) && decide (j < e))

theorem better_isOrder (g : Nat → K) : IsOrder (better g) where
  irrefl e := by simp [better, Std.lt_irrefl]
  trans {a b c} h1 h2 := by
    simp only [better, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at *
    rcases h1 with h1 | ⟨h1, h1'⟩ <;> rcases h2 with h2 | ⟨h2, h2'⟩
    · exact Or.inl (Std.lt_trans h2 h1)
    · exact Or.inl (h2 ▸ h1)
    · exact Or.inl (h1 ▸ h2)
    · exact Or.inr ⟨h1.trans h2, by omega⟩

end Scores

end MsrTrim
