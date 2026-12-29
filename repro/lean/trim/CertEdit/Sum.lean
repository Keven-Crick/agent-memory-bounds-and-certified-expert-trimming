-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertEdit.Field

/-!
# Finite sums, vectors and matrices

A vector is a function `Nat → K` together with a length, a matrix a function `Nat → Nat → K` together with its two sizes.
Only the entries below the sizes matter.
-/

namespace CertEdit

open Lean.Grind Std

universe u

section Defs

variable {K : Type u} [Field K]

/-- `f 0 + ... + f (n-1)`. -/
def sumTo (f : Nat → K) : Nat → K
  | 0 => 0
  | n + 1 => sumTo f n + f n

/-- Inner product of the first `n` entries. -/
def dot (n : Nat) (x y : Nat → K) : K := sumTo (fun i => x i * y i) n

/-- `A x` for a matrix with `n` columns. -/
def mulVec (A : Nat → Nat → K) (n : Nat) (x : Nat → K) : Nat → K := fun i => dot n (A i) x

/-- `Aᵀ x` for a matrix with `n` rows. -/
def tMulVec (A : Nat → Nat → K) (n : Nat) (x : Nat → K) : Nat → K := fun a => sumTo (fun j => A j a * x j) n

/-- `(U Vᵀ) i j`, a matrix of rank at most `k`. -/
def lowRank (U V : Nat → Nat → K) (k : Nat) : Nat → Nat → K := fun i j => sumTo (fun a => U i a * V j a) k

/-- Squared Frobenius norm of the leading `m` by `n` part. -/
def frobSq (A : Nat → Nat → K) (m n : Nat) : K := sumTo (fun i => dot n (A i) (A i)) m

end Defs

section Algebra

variable {K : Type u} [Field K]

theorem sumTo_congr {f g : Nat → K} {n : Nat} (h : ∀ i, i < n → f i = g i) : sumTo f n = sumTo g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo]; rw [ih fun i hi => h i (by omega), h n (by omega)]

theorem sumTo_eq_zero {f : Nat → K} {n : Nat} (h : ∀ i, i < n → f i = 0) : sumTo f n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTo]; rw [ih fun i hi => h i (by omega), h n (by omega)]; grind

theorem sumTo_add (f g : Nat → K) (n : Nat) : sumTo (fun i => f i + g i) n = sumTo f n + sumTo g n := by
  induction n with
  | zero => simp only [sumTo]; grind
  | succ n ih => simp only [sumTo, ih]; grind

theorem sumTo_sub (f g : Nat → K) (n : Nat) : sumTo (fun i => f i - g i) n = sumTo f n - sumTo g n := by
  induction n with
  | zero => simp only [sumTo]; grind
  | succ n ih => simp only [sumTo, ih]; grind

theorem sumTo_mul_left (c : K) (f : Nat → K) (n : Nat) : sumTo (fun i => c * f i) n = c * sumTo f n := by
  induction n with
  | zero => simp only [sumTo]; grind
  | succ n ih => simp only [sumTo, ih]; grind

theorem sumTo_mul_right (c : K) (f : Nat → K) (n : Nat) : sumTo (fun i => f i * c) n = sumTo f n * c := by
  induction n with
  | zero => simp only [sumTo]; grind
  | succ n ih => simp only [sumTo, ih]; grind

/-- The order of two finite sums can be exchanged. -/
theorem sumTo_comm (f : Nat → Nat → K) (m n : Nat) :
    sumTo (fun i => sumTo (fun j => f i j) n) m = sumTo (fun j => sumTo (fun i => f i j) m) n := by
  induction m with
  | zero => simp only [sumTo]; exact (sumTo_eq_zero fun _ _ => rfl).symm
  | succ m ih => simp only [sumTo, ih, ← sumTo_add]

theorem dot_comm (n : Nat) (x y : Nat → K) : dot n x y = dot n y x := sumTo_congr fun i _ => by grind

theorem dot_add_right (n : Nat) (x y z : Nat → K) : dot n x (fun i => y i + z i) = dot n x y + dot n x z := by
  unfold dot; rw [← sumTo_add]; exact sumTo_congr fun i _ => by grind

theorem dot_sub_right (n : Nat) (x y z : Nat → K) : dot n x (fun i => y i - z i) = dot n x y - dot n x z := by
  unfold dot; rw [← sumTo_sub]; exact sumTo_congr fun i _ => by grind

theorem dot_sub_left (n : Nat) (x y z : Nat → K) : dot n (fun i => x i - y i) z = dot n x z - dot n y z := by
  unfold dot; rw [← sumTo_sub]; exact sumTo_congr fun i _ => by grind

theorem dot_smul_right (n : Nat) (c : K) (x y : Nat → K) : dot n x (fun i => c * y i) = c * dot n x y := by
  unfold dot; rw [← sumTo_mul_left]; exact sumTo_congr fun i _ => by grind

/-- Applying `U Vᵀ` as one matrix or as two factors is the same in exact arithmetic. -/
theorem lowRank_apply (U V : Nat → Nat → K) (k n : Nat) (x : Nat → K) (i : Nat) :
    mulVec (lowRank U V k) n x i = mulVec U k (tMulVec V n x) i := by
  show sumTo (fun j => sumTo (fun a => U i a * V j a) k * x j) n = sumTo (fun a => U i a * sumTo (fun j => V j a * x j) n) k
  have h1 : ∀ j, sumTo (fun a => U i a * V j a) k * x j = sumTo (fun a => U i a * V j a * x j) k := fun j =>
    (sumTo_mul_right (x j) (fun a => U i a * V j a) k).symm
  have h2 : ∀ a, U i a * sumTo (fun j => V j a * x j) n = sumTo (fun j => U i a * (V j a * x j)) n := fun a =>
    (sumTo_mul_left (U i a) (fun j => V j a * x j) n).symm
  rw [sumTo_congr fun j _ => h1 j, sumTo_congr fun a _ => h2 a, sumTo_comm]
  exact sumTo_congr fun a _ => sumTo_congr fun j _ => by grind

/-- `x · (A y) = (Aᵀ x) · y`. -/
theorem dot_mulVec (A : Nat → Nat → K) (m n : Nat) (x y : Nat → K) :
    dot m x (mulVec A n y) = dot n (tMulVec A m x) y := by
  show sumTo (fun i => x i * sumTo (fun j => A i j * y j) n) m = sumTo (fun j => sumTo (fun i => A i j * x i) m * y j) n
  rw [sumTo_congr fun i _ => (sumTo_mul_left (x i) (fun j => A i j * y j) n).symm,
    sumTo_congr fun j _ => (sumTo_mul_right (y j) (fun i => A i j * x i) m).symm, sumTo_comm]
  exact sumTo_congr fun j _ => sumTo_congr fun i _ => by grind

end Algebra

section Order

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

theorem sumTo_nonneg {f : Nat → K} {n : Nat} (h : ∀ i, i < n → 0 ≤ f i) : 0 ≤ sumTo f n := by
  induction n with
  | zero => simp only [sumTo]; grind
  | succ n ih => simp only [sumTo]; have := ih fun i hi => h i (by omega); have := h n (by omega); grind

theorem sumTo_le {f g : Nat → K} {n : Nat} (h : ∀ i, i < n → f i ≤ g i) : sumTo f n ≤ sumTo g n := by
  induction n with
  | zero => simp only [sumTo]; grind
  | succ n ih => simp only [sumTo]; have := ih fun i hi => h i (by omega); have := h n (by omega); grind

theorem sumTo_near {f b : Nat → K} {n : Nat} (h : ∀ i, i < n → Near (f i) (b i)) : Near (sumTo f n) (sumTo b n) := by
  induction n with
  | zero => simp only [sumTo]; exact Near.zero (by grind)
  | succ n ih => simp only [sumTo]; exact (ih fun i hi => h i (by omega)).add (h n (by omega))

theorem dot_self_nonneg (n : Nat) (x : Nat → K) : 0 ≤ dot n x x := sumTo_nonneg fun i _ => mul_self_nonneg (x i)

theorem frobSq_nonneg (A : Nat → Nat → K) (m n : Nat) : 0 ≤ frobSq A m n := sumTo_nonneg fun i _ => dot_self_nonneg n (A i)

end Order

end CertEdit
