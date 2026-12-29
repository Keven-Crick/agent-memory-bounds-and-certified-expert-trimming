-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import Init

/-!
# Ordered fields, exact casts of integers, and absolute bounds without absolute values

Every statement of this package is over an arbitrary linearly ordered field `K`, given by the ordinary core classes
(`Lean.Grind.Field`, `Std.IsLinearOrder`, `Lean.Grind.OrderedRing`). The rational and the real numbers are examples.
All finite binary floating-point numbers are rational, so the statements apply to them as exact numbers.
-/

namespace CertEdit

open Lean.Grind Std

universe u

section Casts

attribute [local instance] Semiring.natCast Ring.intCast

variable {K : Type u} [Field K]

/-- The canonical map from the integers. -/
def ofInt (z : Int) : K := (z : K)

theorem ofInt_zero : ofInt (K := K) 0 = 0 := Ring.intCast_zero
theorem ofInt_one : ofInt (K := K) 1 = 1 := Ring.intCast_one
theorem ofInt_add (a b : Int) : ofInt (K := K) (a + b) = ofInt a + ofInt b := Ring.intCast_add a b
theorem ofInt_sub (a b : Int) : ofInt (K := K) (a - b) = ofInt a - ofInt b := Ring.intCast_sub a b
theorem ofInt_neg (a : Int) : ofInt (K := K) (-a) = -ofInt a := Ring.intCast_neg a
theorem ofInt_mul (a b : Int) : ofInt (K := K) (a * b) = ofInt a * ofInt b := Ring.intCast_mul a b

end Casts

section OrderedCasts

attribute [local instance] Semiring.natCast Ring.intCast

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

theorem ofInt_nonneg {a : Int} (h : 0 ≤ a) : (0 : K) ≤ ofInt a := OrderedRing.nonneg_intCast_of_nonneg a h
theorem ofInt_pos {a : Int} (h : 0 < a) : (0 : K) < ofInt a := OrderedRing.pos_intCast_of_pos a h

theorem ofInt_le {a b : Int} (h : a ≤ b) : ofInt (K := K) a ≤ ofInt b := by
  have := ofInt_nonneg (K := K) (a := b - a) (by omega)
  rw [ofInt_sub] at this
  grind

theorem ofInt_lt {a b : Int} (h : a < b) : ofInt (K := K) a < ofInt b := by
  have := ofInt_pos (K := K) (a := b - a) (by omega)
  rw [ofInt_sub] at this
  grind

end OrderedCasts

section Bounds

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- `Near x b` says `|x| ≤ b`. -/
def Near (x b : K) : Prop := -b ≤ x ∧ x ≤ b

theorem Near.nonneg {x b : K} (h : Near x b) : 0 ≤ b := by unfold Near at h; grind
theorem Near.zero {b : K} (h : 0 ≤ b) : Near 0 b := by unfold Near; grind
theorem Near.mono {x a b : K} (h : Near x a) (hab : a ≤ b) : Near x b := by unfold Near at *; grind
theorem Near.add {x y a b : K} (hx : Near x a) (hy : Near y b) : Near (x + y) (a + b) := by unfold Near at *; grind
theorem Near.sub {x y a b : K} (hx : Near x a) (hy : Near y b) : Near (x - y) (a + b) := by unfold Near at *; grind
theorem Near.neg {x a : K} (hx : Near x a) : Near (-x) a := by unfold Near at *; grind

theorem Near.mul {x y a b : K} (hx : Near x a) (hy : Near y b) : Near (x * y) (a * b) := by
  unfold Near at *
  have e1 := OrderedRing.mul_nonneg (a := a - x) (b := b + y) (by grind) (by grind)
  have e2 := OrderedRing.mul_nonneg (a := a + x) (b := b - y) (by grind) (by grind)
  have e3 := OrderedRing.mul_nonneg (a := a - x) (b := b - y) (by grind) (by grind)
  have e4 := OrderedRing.mul_nonneg (a := a + x) (b := b + y) (by grind) (by grind)
  constructor <;> grind

theorem Near.ofInt_natAbs (a : Int) : Near (ofInt (K := K) a) (ofInt a.natAbs) := by
  unfold Near
  rw [← ofInt_neg]
  exact ⟨ofInt_le (by omega), ofInt_le (by omega)⟩

/-- Cancel a positive factor. -/
theorem le_of_mul_le {a b t : K} (ht : 0 < t) (h : t * a ≤ t * b) : a ≤ b := by
  rcases Std.le_total (a := a) (b := b) with h1 | h1
  · exact h1
  · by_cases h2 : a = b
    · grind
    · have := OrderedRing.mul_pos ht (b := a - b) (by grind)
      grind

theorem mul_self_nonneg (a : K) : 0 ≤ a * a := by
  have := OrderedRing.sq_nonneg (a := a)
  grind

/-- A square root is not needed to compare absolute values. -/
theorem Near.of_sq_le {x b : K} (hb : 0 ≤ b) (h : x * x ≤ b * b) : Near x b := by
  have key : ∀ y : K, y * y ≤ b * b → y ≤ b := by
    intro y hy
    rcases Std.le_total (a := y) (b := b) with h1 | h1
    · exact h1
    · by_cases h2 : y = b
      · grind
      · have := OrderedRing.mul_pos (a := y - b) (b := y + b) (by grind) (by grind)
        grind
  refine ⟨?_, key x h⟩
  have := key (-x) (by grind)
  grind

theorem mul_self_le {a b : K} (ha : 0 ≤ a) (h : a ≤ b) : a * a ≤ b * b := by
  have := OrderedRing.mul_nonneg (a := b - a) (b := b + a) (by grind) (by grind)
  grind

end Bounds

end CertEdit
