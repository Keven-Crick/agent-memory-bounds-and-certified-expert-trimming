-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertEdit.Top1

/-!
# From single steps to whole generations

Greedy decoding appends the top token and repeats. If the edited network has the same top token at every prefix that the
original network visits, both produce the same text: the edited network never leaves the visited prefixes.
-/

namespace CertEdit

/-- The token sequence after `T` greedy steps from the prompt `p`. -/
def greedy (next : List Nat → Nat) : Nat → List Nat → List Nat
  | 0, p => p
  | T + 1, p => greedy next T (p ++ [next p])

/-- **Identical generations.** Agreement of the next token along the original trajectory is enough. -/
theorem greedy_eq {next next' : List Nat → Nat} {T : Nat} {p : List Nat}
    (h : ∀ t, t < T → next' (greedy next t p) = next (greedy next t p)) : greedy next' T p = greedy next T p := by
  induction T generalizing p with
  | zero => rfl
  | succ T ih =>
    have h0 : next' p = next p := h 0 (by omega)
    show greedy next' T (p ++ [next' p]) = greedy next T (p ++ [next p])
    rw [h0]
    exact ih fun t ht => h (t + 1) (by omega)

/-- A decoder that returns the top token of the logits whenever there is a strict one. -/
def Decodes {K : Type u} [LT K] (V : Nat) (logits : List Nat → Nat → K) (next : List Nat → Nat) : Prop :=
  ∀ p t, IsTop1 V (logits p) t → next p = t

/-- If token `s i` is the certified top token of both networks at step `i`, both generate the same text. -/
theorem greedy_eq_of_top1 {K : Type u} [LT K] {V T : Nat} {z z' : List Nat → Nat → K} {next next' : List Nat → Nat} {p : List Nat}
    (hn : Decodes V z next) (hn' : Decodes V z' next') (s : Nat → Nat)
    (h : ∀ t, t < T → IsTop1 V (z (greedy next t p)) (s t) ∧ IsTop1 V (z' (greedy next t p)) (s t)) :
    greedy next' T p = greedy next T p :=
  greedy_eq fun t ht => (hn' _ _ (h t ht).2).trans (hn _ _ (h t ht).1).symm

end CertEdit
