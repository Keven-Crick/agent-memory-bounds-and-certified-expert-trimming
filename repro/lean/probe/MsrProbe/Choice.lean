-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0

/-!
# What a choice of units can reach at best

Unit `e` (an expert or a neuron) produces the part `t e` of the output on trivia questions and the part `c e` of the output on core texts. Cutting a set `S` of units takes away
`T S`, the sum of the `t e`, and `C S`, the sum of the `c e`. One wants `T S` large and `C S` small.

`choice_bound`: at every price `p / q`, no set at all has `q T S > p C S + gain`, where `gain = Σ (q t e - p c e)⁺` does not depend on `S`. So a set that takes much of the trivia
output has to take a certain amount of the core output (`collateral`). `byRatio_attains`: the set of all units with `q t e > p c e` attains the bound, so ranking by the ratio is the best
choice there is (`byRatio_best`).

All numbers are natural numbers, the subtraction stops at zero. The kernel evaluates `gain` on recorded data (`Bank`).
-/

namespace MsrProbe

/-- Total of `f` over the units that `S` takes. `b` is the number of the first unit of the list. -/
def taken (S : Nat → Bool) (f : Nat × Nat → Nat) : Nat → List (Nat × Nat) → Nat
  | _, [] => 0
  | b, x :: l => (if S b then f x else 0) + taken S f (b + 1) l

/-- `Σ (q t - p c)⁺` -/
def gain (p q : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | x :: l => (q * x.1 - p * x.2) + gain p q l

/-- **Bound for every choice.** -/
theorem choice_bound (p q : Nat) (S : Nat → Bool) (l : List (Nat × Nat)) (b : Nat) : q * taken S (·.1) b l ≤ p * taken S (·.2) b l + gain p q l := by
  induction l generalizing b with
  | nil => simp [taken]
  | cons x l ih =>
    have h := ih (b + 1)
    simp only [taken, gain, Nat.mul_add]
    cases S b with
    | false => simp only [Bool.false_eq_true, ↓reduceIte, Nat.mul_zero]; omega
    | true => simp only [↓reduceIte]; omega

/-- **Collateral damage.** A choice that takes at least `τ` of the trivia output takes at least `(q τ - gain) / p` of the core output. -/
theorem collateral {p q τ : Nat} {S : Nat → Bool} {l : List (Nat × Nat)} {b : Nat} (h : τ ≤ taken S (·.1) b l) : q * τ ≤ p * taken S (·.2) b l + gain p q l :=
  Nat.le_trans (Nat.mul_le_mul_left q h) (choice_bound p q S l b)

/-- The units with `q t > p c`. -/
def byRatio (p q : Nat) (l : List (Nat × Nat)) (b e : Nat) : Bool := let x := l.getD (e - b) (0, 0); Nat.blt (p * x.2) (q * x.1)

/-- The choice by ratio attains the bound. -/
theorem byRatio_attains (p q : Nat) (l : List (Nat × Nat)) (b : Nat) :
    q * taken (byRatio p q l b) (·.1) b l = p * taken (byRatio p q l b) (·.2) b l + gain p q l := by
  -- a list of units is chosen by its own ratios, wherever it starts
  suffices H : ∀ (l : List (Nat × Nat)) (b : Nat) (S : Nat → Bool), (∀ i, i < l.length → S (b + i) = byRatio p q l b (b + i)) →
      q * taken S (·.1) b l = p * taken S (·.2) b l + gain p q l from H l b _ fun _ _ => rfl
  intro l
  induction l with
  | nil => intro b S _; simp [taken, gain]
  | cons x l ih =>
    intro b S hS
    have h := ih (b + 1) S fun i hi => by
      have h1 := hS (i + 1) (by simp; omega)
      have e1 : b + 1 + i = b + (i + 1) := by omega
      rw [e1, h1]
      unfold byRatio
      have e2 : b + (i + 1) - b = i + 1 := by omega
      have e3 : b + (i + 1) - (b + 1) = i := by omega
      rw [e2, e3, List.getD_cons_succ]
    have h0 := hS 0 (by simp)
    unfold byRatio at h0
    rw [Nat.add_zero, Nat.sub_self, List.getD_cons_zero] at h0
    simp only [taken, gain, Nat.mul_add]
    cases hb : S b with
    | false =>
      rw [hb] at h0
      have h1 : ¬ p * x.2 < q * x.1 := fun hc => by rw [Nat.blt_eq.mpr hc] at h0; exact Bool.noConfusion h0
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.mul_zero]; omega
    | true =>
      rw [hb] at h0
      have h1 : p * x.2 < q * x.1 := Nat.blt_eq.mp h0.symm
      simp only [↓reduceIte]; omega

/-- **Ranking by the ratio is optimal**: a set that takes no more of the core output takes no more of the trivia output. -/
theorem byRatio_best {p q : Nat} (hq : 0 < q) {S : Nat → Bool} {l : List (Nat × Nat)} {b : Nat} (h : taken S (·.2) b l ≤ taken (byRatio p q l b) (·.2) b l) :
    taken S (·.1) b l ≤ taken (byRatio p q l b) (·.1) b l := by
  have h1 := choice_bound p q S l b
  have h2 := byRatio_attains p q l b
  have h3 := Nat.mul_le_mul_left p h
  exact Nat.le_of_mul_le_mul_left (by omega) hq

theorem taken_append (S : Nat → Bool) (f : Nat × Nat → Nat) (l m : List (Nat × Nat)) (b : Nat) : taken S f b (l ++ m) = taken S f b l + taken S f (b + l.length) m := by
  induction l generalizing b with
  | nil => simp [taken]
  | cons x l ih => simp only [List.cons_append, taken, ih, List.length_cons]; rw [show b + 1 + l.length = b + (l.length + 1) by omega]; omega

theorem gain_append (p q : Nat) (l m : List (Nat × Nat)) : gain p q (l ++ m) = gain p q l + gain p q m := by
  induction l with
  | nil => simp [gain]
  | cons x l ih => simp only [List.cons_append, gain, ih]; omega

/-! ## Recorded data -/

/-- `n` units in one number: 32 bits for `t` and 32 bits for `c`, the first unit in the lowest bits. -/
def units : Nat → Nat → List (Nat × Nat)
  | 0, _ => []
  | n + 1, z => (z % 2 ^ 32, z / 2 ^ 32 % 2 ^ 32) :: units n (z / 2 ^ 64)

/-- Units in pieces of 64, because long numbers take long to read, and the pieces in rows, so that no sum is nested deeply. -/
def bank (rows : List (List Nat)) : List (Nat × Nat) := rows.flatten.flatMap (units 64)

/-- `gain` of one piece, computed with the functions that the kernel evaluates fast. -/
def gainOf (p q : Nat) : Nat → Nat → Nat → Nat
  | 0, _, s => s
  | n + 1, z, s => gainOf p q n (Nat.shiftRight z 64) (Nat.add s (Nat.sub (Nat.mul q (Nat.land z 4294967295)) (Nat.mul p (Nat.land (Nat.shiftRight z 32) 4294967295))))

/-- The gain of one row of pieces, and of all rows. -/
def gainRow (p q : Nat) : List Nat → Nat
  | [] => 0
  | z :: zs => Nat.add (gainOf p q 64 z 0) (gainRow p q zs)

def gainAll (p q : Nat) : List (List Nat) → Nat
  | [] => 0
  | r :: rows => Nat.add (gainRow p q r) (gainAll p q rows)

theorem gainOf_eq (p q n z s : Nat) : gainOf p q n z s = s + gain p q (units n z) := by
  induction n generalizing z s with
  | zero => rfl
  | succ n ih =>
    have e1 : Nat.land z 4294967295 = z % 2 ^ 32 := Nat.and_two_pow_sub_one_eq_mod z 32
    have e2 : Nat.land (Nat.shiftRight z 32) 4294967295 = z / 2 ^ 32 % 2 ^ 32 := by
      have := Nat.and_two_pow_sub_one_eq_mod (z >>> 32) 32
      rw [Nat.shiftRight_eq_div_pow] at this
      show (z >>> 32) &&& 4294967295 = _
      rw [Nat.shiftRight_eq_div_pow]; exact this
    have e3 : Nat.shiftRight z 64 = z / 2 ^ 64 := Nat.shiftRight_eq_div_pow z 64
    unfold gainOf
    rw [ih, e1, e2, e3]
    simp only [units, gain]
    show s + (q * (z % 2 ^ 32) - p * (z / 2 ^ 32 % 2 ^ 32)) + _ = _
    omega

theorem gainRow_eq (p q : Nat) (zs : List Nat) : gainRow p q zs = gain p q (zs.flatMap (units 64)) := by
  induction zs with
  | nil => rfl
  | cons z zs ih =>
    show gainOf p q 64 z 0 + gainRow p q zs = gain p q (units 64 z ++ zs.flatMap (units 64))
    rw [gainOf_eq, ih, gain_append]; omega

theorem gainAll_eq (p q : Nat) (rows : List (List Nat)) : gainAll p q rows = gain p q (bank rows) := by
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    show gainRow p q r + gainAll p q rows = gain p q ((r ++ rows.flatten).flatMap (units 64))
    rw [ih, gainRow_eq, List.flatMap_append, gain_append]; rfl

/-- **What an evaluated `gainAll` means**: a floor for the damage of every choice of units, for the recorded data. -/
theorem floor_of_gain {p q τ g : Nat} {rows : List (List Nat)} (hg : gainAll p q rows = g) (S : Nat → Bool) (h : τ ≤ taken S (·.1) 0 (bank rows)) :
    q * τ ≤ p * taken S (·.2) 0 (bank rows) + g := by
  rw [← hg, gainAll_eq]; exact collateral h

/-! ## An example with numbers

Three units. The first produces mostly trivia, the second both, the third core only. Whoever takes 9 of the 10 parts of trivia takes at least 4 of the 10 parts of the core output. -/

example (S : Nat → Bool) (h : 9 ≤ taken S (·.1) 0 [(6, 1), (4, 4), (0, 5)]) : 4 ≤ taken S (·.2) 0 [(6, 1), (4, 4), (0, 5)] := by
  have h1 := collateral (p := 1) (q := 1) h
  have h2 : gain 1 1 [(6, 1), (4, 4), (0, 5)] = 5 := by decide +kernel
  omega

end MsrProbe
