-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import MsrTrim.Route
import MsrTrim.Worlds
import CertEdit.Greedy

/-!
# Cutting experts in a network of any depth

The state of the network assigns something to every position of a text: hidden vectors, recurrent states, caches, all together. In each layer the
router orders the experts at every position from the state, and the layer computes the new state from the chosen experts and the old state. Nothing
else is assumed about the layers, so the statements hold for the rounded arithmetic of a machine and need no Lipschitz constants.

`run_prefix`: in a causal network the cut network has the same states as the whole one at all positions before the first one at which a cut expert
would have been chosen in some layer. Only the run of the *whole* network has to be looked at.
-/

namespace MsrTrim

universe u v

structure Moe (α : Type u) where
  /-- layer, state, position: the order of the experts -/
  order : Nat → (Nat → α) → Nat → Nat → Nat → Bool
  /-- layer, chosen experts at every position, state: the new state -/
  step : Nat → (Nat → List Nat) → (Nat → α) → Nat → α

variable {α : Type u}

/-- The state after `l` layers when the experts `cut l` of each layer are cut. -/
def Moe.run (N : Moe α) (cut : Nat → Nat → Bool) (E k : Nat) (s0 : Nat → α) : Nat → Nat → α
  | 0 => s0
  | l + 1 => N.step l (fun p => route (N.order l (N.run cut E k s0 l) p) (cut l) E k) (N.run cut E k s0 l)

/-- The whole network. -/
abbrev Moe.full (N : Moe α) (E k : Nat) (s0 : Nat → α) : Nat → Nat → α := N.run (fun _ => whole) E k s0

/-- In the run of the whole network, no cut expert is chosen in the first `L` layers at the first `T` positions. -/
def Moe.Untouched (N : Moe α) (cut : Nat → Nat → Bool) (E k : Nat) (s0 : Nat → α) (L T : Nat) : Prop :=
  ∀ l, l < L → ∀ p, p < T → ∀ e, e < E → cut l e = true → k ≤ rank (N.order l (N.full E k s0 l) p) whole E e

/-- Every position depends on itself and earlier ones only. -/
structure Moe.Causal (N : Moe α) : Prop where
  order : ∀ l s s' p, (∀ q, q ≤ p → s q = s' q) → N.order l s p = N.order l s' p
  step : ∀ l r r' s s' p, (∀ q, q ≤ p → r q = r' q ∧ s q = s' q) → N.step l r s p = N.step l r' s' p

def Moe.IsOrder (N : Moe α) : Prop := ∀ l s p, MsrTrim.IsOrder (N.order l s p)

/-- **Exact up to the first touched position.** -/
theorem Moe.run_prefix {N : Moe α} (hN : N.Causal) (hO : N.IsOrder) {cut : Nat → Nat → Bool} {E k L T : Nat} {s0 : Nat → α} (h : N.Untouched cut E k s0 L T) :
    ∀ l, l ≤ L → ∀ p, p < T → N.run cut E k s0 l p = N.full E k s0 l p := by
  intro l
  induction l with
  | zero => intro _ p _; rfl
  | succ l ih =>
    intro hl p hp
    have hs := ih (by omega)
    show N.step l _ _ p = N.step l _ _ p
    refine hN.step l _ _ _ _ p fun q hq => ⟨?_, hs q (by omega)⟩
    show route (N.order l (N.run cut E k s0 l) q) (cut l) E k = route (N.order l (N.full E k s0 l) q) whole E k
    rw [hN.order l _ (N.full E k s0 l) q fun i hi => hs i (by omega)]
    exact route_eq (hO _ _ _) (h l (by omega) q (by omega))

/-- **Exact everywhere** if no position is touched. Causality is not needed. -/
theorem Moe.run_eq {N : Moe α} (hO : N.IsOrder) {cut : Nat → Nat → Bool} {E k L : Nat} {s0 : Nat → α} (h : ∀ T, N.Untouched cut E k s0 L T) :
    ∀ l, l ≤ L → N.run cut E k s0 l = N.full E k s0 l := by
  intro l
  induction l with
  | zero => intro _; rfl
  | succ l ih =>
    intro hl
    show N.step l _ _ = N.step l _ _
    rw [ih (by omega)]
    congr 1; funext p
    exact route_eq (hO _ _ _) (h (p + 1) l (by omega) p (by omega))

/-- **The weights of cut experts can be deleted.** A network whose layers agree with those of `N` whenever no cut expert is among the chosen
ones computes the same as `N` with the cut, on every text. -/
theorem Moe.run_deleted {N N' : Moe α} {cut : Nat → Nat → Bool} {E k : Nat} {s0 : Nat → α} (h1 : N'.order = N.order)
    (h2 : ∀ l r s, (∀ p e, e ∈ r p → cut l e = false) → N'.step l r s = N.step l r s) (l : Nat) : N'.run cut E k s0 l = N.run cut E k s0 l := by
  induction l with
  | zero => rfl
  | succ l ih =>
    show N'.step l _ _ = N.step l _ _
    rw [ih, h1]
    exact h2 l _ _ fun p e he => not_cut_of_mem he

/-- **Identical generations.** `start` turns a text into the initial state, `pick` reads the next token from the last state at the last position. If along the
text that the whole network writes no cut expert is chosen, the cut network writes the same text. -/
theorem Moe.generation_eq {N : Moe α} (hN : N.Causal) (hO : N.IsOrder) {cut : Nat → Nat → Bool} {E k L : Nat} (start : List Nat → Nat → α) (pick : α → Nat)
    {steps : Nat} {text : List Nat} (hne : text ≠ [])
    (h : ∀ t, t < steps → let x := CertEdit.greedy (fun x => pick (N.full E k (start x) L (x.length - 1))) t text; N.Untouched cut E k (start x) L x.length) :
    CertEdit.greedy (fun x => pick (N.run cut E k (start x) L (x.length - 1))) steps text =
      CertEdit.greedy (fun x => pick (N.full E k (start x) L (x.length - 1))) steps text := by
  have hlen : ∀ (next : List Nat → Nat) t (x : List Nat), x ≠ [] → CertEdit.greedy next t x ≠ [] := by
    intro next t
    induction t with
    | zero => intro x hx; exact hx
    | succ t ih => intro x _; exact ih _ (by simp)
  refine CertEdit.greedy_eq fun t ht => ?_
  have h1 := h t ht
  have h2 := hlen (fun x => pick (N.full E k (start x) L (x.length - 1))) t text hne
  simp only at h1
  generalize CertEdit.greedy (fun x => pick (N.full E k (start x) L (x.length - 1))) t text = x at h1 h2 ⊢
  have h3 : 0 < x.length := List.length_pos_iff.mpr h2
  show pick _ = pick _
  rw [Moe.run_prefix hN hO h1 L (Nat.le_refl _) (x.length - 1) (by omega)]

/-! ## How much can always be cut -/

/-- At `M` positions with at most `k` chosen experts each, at most `k M` experts of a layer are touched. So a text with fewer than `E / k` positions
leaves experts of every layer free; a large body of text may not. -/
theorem touched_le {E k : Nat} (pick : Nat → List Nat) (hk : ∀ p, (pick p).length ≤ k) (M : Nat) :
    (List.range E).countP (fun e => (List.range M).any fun p => (pick p).contains e) ≤ k * M := by
  have single : ∀ x E, (List.range E).countP (fun e => e == x) ≤ if x < E then 1 else 0 := by
    intro x E
    induction E with
    | zero => simp
    | succ E ih =>
      rw [List.range_succ, List.countP_append]
      by_cases h : E = x
      · subst h; simp at ih ⊢; omega
      · have h3 : (x < E + 1) = (x < E) := by apply propext; omega
        simp [h, h3] at ih ⊢; exact ih
  have one : ∀ r : List Nat, (List.range E).countP (fun e => r.contains e) ≤ r.length := by
    intro r
    induction r with
    | nil => simp
    | cons x r ih =>
      have h1 := countP_or_le (fun e => e == x) (fun e => r.contains e) (List.range E)
      have h2 := single x E
      have h3 : (fun e => (x :: r).contains e) = fun e => (e == x || r.contains e) := by funext e; exact List.contains_cons
      rw [h3, List.length_cons]
      split at h2 <;> omega
  induction M with
  | zero => simp
  | succ M ih =>
    have h1 := countP_or_le (fun e => (List.range M).any fun p => (pick p).contains e) (fun e => (pick M).contains e) (List.range E)
    have h2 := one (pick M)
    have h3 := hk M
    have h4 : (fun e => (List.range (M + 1)).any fun p => (pick p).contains e) = fun e => (((List.range M).any fun p => (pick p).contains e) || (pick M).contains e) := by
      funext e; rw [List.range_succ, List.any_append, List.any_cons, List.any_nil, Bool.or_false]
    rw [h4, Nat.mul_succ]; omega

end MsrTrim
