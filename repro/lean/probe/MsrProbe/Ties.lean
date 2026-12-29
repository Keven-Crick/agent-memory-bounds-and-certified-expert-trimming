-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import MsrTrim.Network
import CertEdit.Sum

/-!
# When exactly does cutting experts change nothing?

Three things can change when experts are taken out of a layer: which experts are chosen, their weights, and the order in which their outputs are added.

*The choice.* A library returns `k` experts with the largest scores. If the `k`-th and the next score are level, several choices are correct (`Best`), and libraries differ in which one they return. In BF16, with 8 significant
bits, that is common (counted for Qwen4 by M. West, autohalo, 2026). `every_choice_iff`: the network with and without the cut experts makes the same choice, whatever both libraries do with level scores, **if and only if**
no chosen expert is cut and the last chosen score is strictly above all others. `Net.exact`: then all states of the network are the same. With one fixed rule for level scores the second condition is not needed
(`route_eq_iff`), and the experts may even be renumbered, as long as they keep their order (`route_renumbered`).

*The weights.* A softmax over the chosen experts does not see the others. A softmax over all experts, divided by the sum over the chosen ones, gives the same in exact arithmetic (`renormalized`), but not in rounded
arithmetic (observed and explained by M. Marosi, arXiv:2612.04520): `drift` is an example in the 8 bits of BF16 in which an expert that is never chosen changes a weight by being there.
-/

namespace MsrProbe

open Lean.Grind Std CertEdit MsrTrim

universe u v

/-! ## One fixed rule for level scores -/

section Fixed

variable {before before' : Nat → Nat → Bool} {cut : Nat → Bool} {E E' k : Nat}

/-- **With one order of the experts**: the choice stays the same if and only if no chosen expert is cut. -/
theorem route_eq_iff (hb : IsOrder before) : route before cut E k = route before whole E k ↔ ∀ e, e < E → cut e = true → k ≤ rank before whole E e := by
  refine ⟨fun h e he hc => ?_, route_eq hb⟩
  rcases Nat.lt_or_ge (rank before whole E e) k with h1 | h1
  · exact absurd h (route_ne he hc h1)
  · exact h1

/-- **The experts may be renumbered.** `f` gives the old number of every expert that is kept. If the smaller network prefers its experts as the old one did, it chooses the same ones, in the same order. -/
theorem route_renumbered {f : Nat → Nat} (hf : (List.range E').map f = (List.range E).filter fun e => !cut e) (h : ∀ i j, i < E' → j < E' → before' i j = before (f i) (f j)) :
    (route before' whole E' k).map f = route before cut E k := by
  have hr : ∀ i, i < E' → rank before' whole E' i = rank before cut E (f i) := by
    intro i hi
    rw [rank_whole]; unfold rank
    have e1 : (List.range E').countP (fun j => before' j i) = (List.range E').countP ((fun j => before j (f i)) ∘ f) :=
      List.countP_congr fun j hj => by simp [h j i (List.mem_range.mp hj) hi]
    rw [e1, ← List.countP_map, hf, List.countP_filter]
  have e2 : route before cut E k = ((List.range E).filter fun e => !cut e).filter fun e => decide (rank before cut E e < k) := by
    unfold route; rw [List.filter_filter]
    exact List.filter_congr fun e _ => by unfold chosen; rw [Bool.and_comm]
  rw [e2, ← hf, List.filter_map]
  congr 1
  unfold route
  refine List.filter_congr fun i hi => ?_
  simp [chosen, whole, hr i (List.mem_range.mp hi)]

end Fixed

section Scores

variable {K : Type u} [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [DecidableLT K] [DecidableEq K]

omit [LE K] [LawfulOrderLT K] [IsLinearOrder K] in
/-- The usual rule, larger score first and then smaller number, survives when the kept experts move up in their old order. -/
theorem route_moved_up {f : Nat → Nat} {cut : Nat → Bool} {E E' k : Nat} (g : Nat → K) (hf : (List.range E').map f = (List.range E).filter fun e => !cut e) (hm : ∀ i j, i < j → f i < f j) :
    (route (better fun i => g (f i)) whole E' k).map f = route (better g) cut E k := by
  refine route_renumbered hf fun i j _ _ => ?_
  have : decide (i < j) = decide (f i < f j) := by
    rw [decide_eq_decide]
    refine ⟨hm i j, fun h => ?_⟩
    rcases Nat.lt_trichotomy i j with h1 | h1 | h1
    · exact h1
    · subst h1; omega
    · have := hm j i h1; omega
  simp only [better, this]

end Scores

/-! ## Any rule for level scores -/

section Any

variable {K : Type u} [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K]

/-- `S` marks a correct choice of `k` among the experts below `E` that are not cut: none of the others has a larger score. When scores are level there can be several of them, and a library may return any one. -/
structure Best (g : Nat → K) (cut : Nat → Bool) (E k : Nat) (S : Nat → Bool) : Prop where
  below : ∀ e, S e = true → e < E
  count : (List.range E).countP S = k
  kept : ∀ e, S e = true → cut e = false
  top : ∀ i j, j < E → S i = true → S j = false → cut j = false → g j ≤ g i

/-- The last chosen score is strictly above the scores of all experts that are left over. -/
def Gap (g : Nat → K) (cut : Nat → Bool) (E : Nat) (S : Nat → Bool) : Prop := ∀ i j, j < E → S i = true → S j = false → cut j = false → g j < g i

variable {g : Nat → K} {cut : Nat → Bool} {E k : Nat} {S S' : Nat → Bool}

/-- Two different choices of the same size: each one has an expert that the other one lacks. -/
theorem differ {p q : Nat → Bool} {E : Nat} (h : (List.range E).countP p = (List.range E).countP q) (hd : ∃ e, e < E ∧ p e ≠ q e) : ∃ i, i < E ∧ p i = true ∧ q i = false := by
  apply Classical.byContradiction
  intro hn
  have h1 : ∀ i, i < E → p i = true → q i = true := fun i hi hp => by
    cases hq : q i with
    | true => rfl
    | false => exact absurd ⟨i, hi, hp, hq⟩ hn
  obtain ⟨e, he, hpq⟩ := hd
  have hp : p e = false := by
    cases hp : p e with
    | false => rfl
    | true => exact absurd (hp.trans (h1 e he hp).symm) hpq
  have hq : q e = true := by
    cases hq : q e with
    | true => rfl
    | false => exact absurd (hp.trans hq.symm) hpq
  have := countP_lt (fun x hx hp => h1 x (List.mem_range.mp hx) hp) (List.mem_range.mpr he) hq hp
  omega

/-- With a strict gap there is only one correct choice, for the whole network and for every one from which other experts were cut. -/
theorem Best.unique (hb : ∀ e, S e = true → e < E) (hn : (List.range E).countP S = k) (hc : ∀ e, S e = true → cut e = false) (hg : Gap g cut E S) (h : Best g cut E k S') : S' = S := by
  funext e
  by_cases he : e < E
  · apply Classical.byContradiction
    intro hne
    obtain ⟨i, hi, h1, h2⟩ := differ (p := S) (q := S') (by rw [hn, h.count]) ⟨e, he, fun h3 => hne h3.symm⟩
    obtain ⟨j, hj, h3, h4⟩ := differ (p := S') (q := S) (by rw [hn, h.count]) ⟨e, he, hne⟩
    exact absurd (hg i j hj h1 h4 (h.kept j h3)) (Std.not_lt.mpr (h.top j i hi h3 h2 (hc i h1)))
  · cases h1 : S e with
    | true => exact absurd (hb e h1) he
    | false => cases h2 : S' e with
      | true => exact absurd (h.below e h2) he
      | false => rfl

/-- Changing one mark changes the number of marks by what one expects. -/
theorem countP_set (f : Nat → Bool) (b : Bool) {i E : Nat} (hi : i < E) :
    (List.range E).countP (fun e => if e = i then b else f e) + (if f i then 1 else 0) = (List.range E).countP f + (if b then 1 else 0) := by
  induction E with
  | zero => omega
  | succ E ih =>
    rw [List.range_succ, List.countP_append, List.countP_append]
    by_cases h : i = E
    · subst h
      have h1 : (List.range i).countP (fun e => if e = i then b else f e) = (List.range i).countP f :=
        List.countP_congr fun e he => by have := List.mem_range.mp he; simp [show e ≠ i by omega]
      rw [h1]; cases b <;> cases hf : f i <;> simp [hf]
    · have := ih (by omega)
      have h2 : ([E].countP fun e => if e = i then b else f e) = [E].countP f := by simp [show E ≠ i by omega]
      omega

omit [LT K] [LawfulOrderLT K] in
/-- If the scores of a chosen expert and of one that was left over are level, exchanging the two gives another correct choice. -/
theorem Best.exchange (h : Best g cut E k S) {i j : Nat} (hj : j < E) (h1 : S i = true) (h2 : S j = false) (h3 : cut j = false) (hl : g i ≤ g j) :
    Best g cut E k fun e => if e = i then false else if e = j then true else S e := by
  have hij : j ≠ i := fun e => by rw [e, h1] at h2; exact Bool.noConfusion h2
  have hi := h.below i h1
  refine ⟨fun e he => ?_, ?_, fun e he => ?_, fun a b hb ha hb' hcb => ?_⟩
  · by_cases e1 : e = i
    · simp [e1] at he
    · by_cases e2 : e = j
      · exact e2 ▸ hj
      · simp [e1, e2] at he; exact h.below e he
  · have c1 := countP_set S true hj
    have c2 := countP_set (fun e => if e = j then true else S e) false hi
    have hn := h.count
    simp only [h2, h1, Ne.symm hij, ite_false, ite_true, Bool.false_eq_true] at c1 c2
    omega
  · by_cases e1 : e = i
    · simp [e1] at he
    · by_cases e2 : e = j
      · exact e2 ▸ h3
      · simp [e1, e2] at he; exact h.kept e he
  · have ha' : a = j ∨ S a = true := by
      by_cases e1 : a = i
      · simp [e1] at ha
      · by_cases e2 : a = j
        · exact Or.inl e2
        · simp [e1, e2] at ha; exact Or.inr ha
    have hb'' : b = i ∨ S b = false := by
      by_cases e1 : b = i
      · exact Or.inl e1
      · by_cases e2 : b = j
        · simp [e2, hij] at hb'
        · simp [e1, e2] at hb'; exact Or.inr hb'
    have ji : g b ≤ g i := by
      rcases hb'' with rfl | hb''
      · exact Std.le_refl _
      · exact h.top i b hb h1 hb'' hcb
    rcases ha' with rfl | ha'
    · exact Std.le_trans ji hl
    · rcases hb'' with rfl | hb''
      · exact Std.le_trans hl (h.top a j hj ha' h2 h3)
      · exact h.top a b hb ha' hb'' hcb

/-- **The exact condition for the choice.** `S` is a choice of the whole network and `S'` one of the network without the cut experts. All correct choices of the two are the same if and only if no chosen expert is cut
and the last chosen score is strictly above all that are left over. So where the 8th and the 9th score are level, no cut can be exact for every library, however far behind the cut experts are. -/
theorem every_choice_iff (h : Best g whole E k S) (h' : Best g cut E k S') :
    (∀ A B, Best g whole E k A → Best g cut E k B → A = B) ↔ (∀ e, S e = true → cut e = false) ∧ Gap g whole E S := by
  constructor
  · intro ha
    have e1 := ha S S' h h'
    refine ⟨fun e he => h'.kept e (e1 ▸ he), fun i j hj h1 h2 h3 => ?_⟩
    apply Classical.byContradiction
    intro hn
    have e2 := ha _ S' (h.exchange hj h1 h2 h3 (Std.not_lt.mp hn)) h'
    have e3 : false = S' i := by rw [← e2]; simp
    rw [← e1, h1] at e3; exact Bool.noConfusion e3
  · intro ⟨hc, hg⟩ A B hA hB
    rw [Best.unique h.below h.count (fun _ _ => rfl) hg hA]
    exact (Best.unique h.below h.count hc (fun i j hj h1 h2 _ => hg i j hj h1 h2 rfl) hB).symm

/-- **Other rows in the router.** `g'` are the scores after the rows of the cut experts were changed or replaced. As long as these experts stay strictly behind, the choice is the old one. -/
theorem choice_after_edit {g' : Nat → K} (h : Best g whole E k S) (hg : Gap g whole E S) (hc : ∀ e, S e = true → cut e = false) (hs : ∀ e, e < E → cut e = false → g' e = g e)
    (hb : ∀ i j, j < E → S i = true → cut j = true → g' j < g' i) (h' : Best g' whole E k S') : S' = S := by
  refine Best.unique h.below h.count (fun _ _ => rfl) (fun i j hj h1 h2 _ => ?_) h'
  cases hcj : cut j with
  | true => exact hb i j hj h1 hcj
  | false => rw [hs j hj hcj, hs i (h.below i h1) (hc i h1)]; exact hg i j hj h1 h2 rfl

/-! ## The whole network -/

/-- A network of layers with experts. The router gives scores, `step` computes the new state from the marked experts. -/
structure Net (α : Type v) (K : Type u) where
  score : Nat → (Nat → α) → Nat → Nat → K
  step : Nat → (Nat → Nat → Bool) → (Nat → α) → Nat → α

variable {α : Type v}

/-- The states after `l` layers when `pick l` turns the scores of layer `l` into a choice. -/
def Net.run (N : Net α K) (pick : Nat → (Nat → K) → Nat → Bool) (s0 : Nat → α) : Nat → Nat → α
  | 0 => s0
  | l + 1 => N.step l (fun p => pick l (N.score l (N.run pick s0 l) p)) (N.run pick s0 l)

/-- Every position depends on itself and earlier ones only. -/
structure Net.Causal (N : Net α K) : Prop where
  score : ∀ l s s' p, (∀ q, q ≤ p → s q = s' q) → N.score l s p = N.score l s' p
  step : ∀ l r r' s s' p, (∀ q, q ≤ p → r q = r' q ∧ s q = s' q) → N.step l r s p = N.step l r' s' p

/-- **Exact for every library.** `pick` chooses among all experts and `pick'` among those that are not cut; both are correct and may treat level scores in any way. If in the run of the whole network no chosen expert is cut
and no expert that is left over is level with a chosen one, in the first `L` layers and at the first `T` positions, both networks have the same states there. -/
theorem Net.exact {N : Net α K} (hN : N.Causal) {cut : Nat → Nat → Bool} {E k L T : Nat} {pick pick' : Nat → (Nat → K) → Nat → Bool} {s0 : Nat → α} (h : ∀ l g, Best g whole E k (pick l g))
    (h' : ∀ l g, Best g (cut l) E k (pick' l g))
    (hg : ∀ l, l < L → ∀ p, p < T → (∀ e, pick l (N.score l (N.run pick s0 l) p) e = true → cut l e = false) ∧ Gap (N.score l (N.run pick s0 l) p) whole E (pick l (N.score l (N.run pick s0 l) p))) :
    ∀ l, l ≤ L → ∀ p, p < T → N.run pick' s0 l p = N.run pick s0 l p := by
  intro l
  induction l with
  | zero => intro _ p _; rfl
  | succ l ih =>
    intro hl p hp
    have hs := ih (by omega)
    show N.step l _ _ p = N.step l _ _ p
    refine hN.step l _ _ _ _ p fun q hq => ⟨?_, hs q (by omega)⟩
    show pick' l (N.score l (N.run pick' s0 l) q) = pick l (N.score l (N.run pick s0 l) q)
    rw [hN.score l _ (N.run pick s0 l) q fun i hi => hs i (by omega)]
    obtain ⟨h1, h2⟩ := hg l (by omega) q (by omega)
    have hb := h l (N.score l (N.run pick s0 l) q)
    exact Best.unique hb.below hb.count h1 (fun i j hj h3 h4 _ => h2 i j hj h3 h4 rfl) (h' l _)

end Any

/-! ## The weights -/

section Weights

variable {K : Type u} [Field K]

theorem sumTo_div (f : Nat → K) (z : K) (n : Nat) : sumTo (fun i => f i / z) n = sumTo f n / z := by
  induction n with
  | zero => simp only [sumTo]; grind
  | succ n ih => simp only [sumTo, ih]; grind

/-- **In exact arithmetic the experts that are not chosen cancel.** `e i` is the exponential of the score of the `i`-th chosen expert and `z` the sum over all experts. Dividing by `z` and then by the sum over the
`k` chosen ones gives what a softmax over the chosen ones gives, whatever `z` is. -/
theorem renormalized (e : Nat → K) (k : Nat) {z : K} (hz : z ≠ 0) (hs : sumTo e k ≠ 0) (i : Nat) : e i / z / sumTo (fun j => e j / z) k = e i / sumTo e k := by
  rw [sumTo_div]
  generalize sumTo e k = s at hs
  have : s / z ≠ 0 := by grind
  grind

end Weights

/-- `n / d` rounded to 8 significant bits is `m / 2 ^ s`: `m` has 8 bits, and no other number of this kind is as near. (There is no tie, so this does not depend on how ties are broken.) -/
def Rounds (n d m s : Nat) : Prop := 128 ≤ m ∧ m < 256 ∧ 2 * (n * 2 ^ s) < (2 * m + 1) * d ∧ (2 * m - 1) * d < 2 * (n * 2 ^ s)

instance (n d m s : Nat) : Decidable (Rounds n d m s) := inferInstanceAs (Decidable (_ ∧ _))

/-- **In BF16 they do not cancel.** Three experts have the exponentials 6, 4 and 1, and two of them are chosen. With all three rows in the router the softmax is 6/11 and 4/11, rounded 140/2^8 and 186/2^9; the sum
466/2^9 is rounded to 233/2^8; and the weight of the second expert is 204/2^9. Without the row of the third one, which is never chosen, the same steps give 6/10 and 4/10, 154/2^8 and 205/2^9, the sum 513/2^9, rounded to 128/2^7,
and the weight 205/2^9. -/
theorem drift :
    (Rounds 6 11 140 8 ∧ Rounds 4 11 186 9 ∧ Rounds (2 * 140 + 186) (2 ^ 9) 233 8 ∧ Rounds (186 * 2 ^ 8) (233 * 2 ^ 9) 204 9) ∧
      (Rounds 6 10 154 8 ∧ Rounds 4 10 205 9 ∧ Rounds (2 * 154 + 205) (2 ^ 9) 128 7 ∧ Rounds (205 * 2 ^ 7) (128 * 2 ^ 9) 205 9) := by decide

end MsrProbe
