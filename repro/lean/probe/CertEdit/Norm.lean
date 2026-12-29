-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertEdit.Sum

/-!
# Euclidean norm bounds without square roots

`NormLe n x b` says that the Euclidean norm of the first `n` entries of `x` is at most `b`. It is stated with squares, so it
makes sense over the rational numbers, and the numbers `b` can be exact rational upper bounds.
-/

namespace CertEdit

open Lean.Grind Std

universe u

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- `‖x‖₂ ≤ b`. -/
def NormLe (n : Nat) (x : Nat → K) (b : K) : Prop := 0 ≤ b ∧ dot n x x ≤ b * b

/-- **Cauchy-Schwarz**, by adding the squares of the 2 by 2 minors one column at a time. -/
theorem cauchy_schwarz (n : Nat) (x y : Nat → K) : dot n x y * dot n x y ≤ dot n x x * dot n y y := by
  induction n with
  | zero => simp only [dot, sumTo]; grind
  | succ n ih =>
    have hm := dot_self_nonneg n fun i => x i * y n - x n * y i
    have e : dot n (fun i => x i * y n - x n * y i) (fun i => x i * y n - x n * y i) =
        y n * y n * dot n x x - 2 * (x n * y n) * dot n x y + x n * x n * dot n y y := by
      unfold dot
      rw [← sumTo_mul_left, ← sumTo_mul_left, ← sumTo_mul_left, ← sumTo_sub, ← sumTo_add]
      exact sumTo_congr fun i _ => by grind
    rw [e] at hm
    show (dot n x y + x n * y n) * (dot n x y + x n * y n) ≤ (dot n x x + x n * x n) * (dot n y y + y n * y n)
    grind

omit [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K] in
theorem NormLe.nonneg {n : Nat} {x : Nat → K} {b : K} (h : NormLe n x b) : 0 ≤ b := h.1

theorem NormLe.mono {n : Nat} {x : Nat → K} {a b : K} (h : NormLe n x a) (hab : a ≤ b) : NormLe n x b :=
  ⟨by have := h.1; grind, by have := h.2; have := mul_self_le h.1 hab; grind⟩

omit [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K] in
theorem NormLe.congr {n : Nat} {x y : Nat → K} {b : K} (h : NormLe n x b) (hxy : ∀ i, i < n → y i = x i) : NormLe n y b :=
  ⟨h.1, by rw [show dot n y y = dot n x x from sumTo_congr fun i hi => by rw [hxy i hi]]; exact h.2⟩

/-- `|x · y| ≤ ‖x‖ ‖y‖`. -/
theorem NormLe.dot_near {n : Nat} {x y : Nat → K} {a b : K} (hx : NormLe n x a) (hy : NormLe n y b) :
    Near (dot n x y) (a * b) := by
  refine Near.of_sq_le (OrderedRing.mul_nonneg hx.1 hy.1) ?_
  have h1 := cauchy_schwarz n x y
  have h2 := OrderedRing.mul_le_mul_of_nonneg_right hx.2 (dot_self_nonneg n y)
  have h3 := OrderedRing.mul_le_mul_of_nonneg_left hy.2 (mul_self_nonneg a)
  grind

/-- Triangle inequality. -/
theorem NormLe.add {n : Nat} {x y : Nat → K} {a b : K} (hx : NormLe n x a) (hy : NormLe n y b) :
    NormLe n (fun i => x i + y i) (a + b) := by
  refine ⟨by have := hx.1; have := hy.1; grind, ?_⟩
  have e : dot n (fun i => x i + y i) (fun i => x i + y i) = dot n x x + 2 * dot n x y + dot n y y := by
    unfold dot; rw [← sumTo_mul_left, ← sumTo_add, ← sumTo_add]; exact sumTo_congr fun i _ => by grind
  have h := (hx.dot_near hy).2
  have := hx.2; have := hy.2
  rw [e]; grind

/-- `‖A x‖ ≤ ‖A‖_F ‖x‖`. -/
theorem NormLe.mulVec {A : Nat → Nat → K} {m n : Nat} {x : Nat → K} {f b : K} (hf : 0 ≤ f) (hA : frobSq A m n ≤ f * f)
    (hx : NormLe n x b) : NormLe m (mulVec A n x) (f * b) := by
  refine ⟨OrderedRing.mul_nonneg hf hx.1, ?_⟩
  have h1 : dot m (CertEdit.mulVec A n x) (CertEdit.mulVec A n x) ≤ frobSq A m n * dot n x x := by
    unfold frobSq; rw [← sumTo_mul_right]
    exact sumTo_le fun i _ => cauchy_schwarz n (A i) x
  have h2 := OrderedRing.mul_le_mul_of_nonneg_right hA (dot_self_nonneg n x)
  have h3 := OrderedRing.mul_le_mul_of_nonneg_left hx.2 (mul_self_nonneg f)
  grind

/-- The same for the transpose. -/
theorem NormLe.tMulVec {A : Nat → Nat → K} {m n : Nat} {x : Nat → K} {f b : K} (hf : 0 ≤ f) (hA : frobSq A m n ≤ f * f)
    (hx : NormLe m x b) : NormLe n (tMulVec A m x) (f * b) := by
  refine ⟨OrderedRing.mul_nonneg hf hx.1, ?_⟩
  have e : ∀ a, CertEdit.tMulVec A m x a = dot m (fun j => A j a) x := fun a => rfl
  have h1 : dot n (CertEdit.tMulVec A m x) (CertEdit.tMulVec A m x) ≤ frobSq A m n * dot m x x := by
    have e2 : frobSq A m n = sumTo (fun a => dot m (fun j => A j a) (fun j => A j a)) n := sumTo_comm (fun i j => A i j * A i j) m n
    rw [e2, ← sumTo_mul_right]
    exact sumTo_le fun a _ => cauchy_schwarz m (fun j => A j a) x
  have h2 := OrderedRing.mul_le_mul_of_nonneg_right hA (dot_self_nonneg m x)
  have h3 := OrderedRing.mul_le_mul_of_nonneg_left hx.2 (mul_self_nonneg f)
  grind

/-- **Spectral bound from the Gram matrix.** If the entries of `Uᵀ U` are bounded in absolute value by a symmetric `B` whose row
sums are at most `s * s`, then `‖U c‖ ≤ s ‖c‖`. For nearly orthogonal columns this is much sharper than the Frobenius norm. -/
theorem NormLe.gram {U B : Nat → Nat → K} {d k : Nat} {s b : K} {c : Nat → K} (hs : 0 ≤ s)
    (hG : ∀ a, a < k → ∀ a', a' < k → Near (dot d (fun i => U i a) (fun i => U i a')) (B a a'))
    (hB : ∀ a a', B a a' = B a' a) (hrow : ∀ a, a < k → sumTo (B a) k ≤ s * s) (hc : NormLe k c b) :
    NormLe d (CertEdit.mulVec U k c) (s * b) := by
  refine ⟨OrderedRing.mul_nonneg hs hc.1, ?_⟩
  -- the square is a double sum over the Gram matrix
  have e : dot d (CertEdit.mulVec U k c) (CertEdit.mulVec U k c) =
      sumTo (fun a => sumTo (fun a' => c a * c a' * dot d (fun i => U i a) (fun i => U i a')) k) k := by
    rw [dot_mulVec]
    refine sumTo_congr fun a _ => ?_
    show sumTo (fun i => U i a * dot k (U i) c) d * c a = _
    rw [← sumTo_mul_right]
    have h1 : ∀ i, U i a * dot k (U i) c * c a = sumTo (fun a' => c a * c a' * (U i a * U i a')) k := fun i => by
      unfold dot
      rw [show U i a * sumTo (fun j => U i j * c j) k * c a = (U i a * c a) * sumTo (fun j => U i j * c j) k by grind, ← sumTo_mul_left]
      exact sumTo_congr fun a' _ => by grind
    rw [sumTo_congr fun i _ => h1 i, sumTo_comm]
    exact sumTo_congr fun a' _ => sumTo_mul_left _ _ _
  -- each term is at most the mean of two squares times the bound
  have hterm : ∀ a, a < k → ∀ a', a' < k →
      2 * (c a * c a' * dot d (fun i => U i a) (fun i => U i a')) ≤ B a a' * (c a * c a) + B a a' * (c a' * c a') := by
    intro a ha a' ha'
    have hg := hG a ha a' ha'
    have hg0 := hg.nonneg
    unfold Near at hg
    have p1 := OrderedRing.mul_nonneg (a := B a a' - dot d (fun i => U i a) (fun i => U i a')) (by grind)
      (mul_self_nonneg (c a + c a'))
    have p2 := OrderedRing.mul_nonneg (a := B a a' + dot d (fun i => U i a) (fun i => U i a')) (by grind)
      (mul_self_nonneg (c a - c a'))
    grind
  have hsum : 2 * dot d (CertEdit.mulVec U k c) (CertEdit.mulVec U k c) ≤
      sumTo (fun a => sumTo (fun a' => B a a' * (c a * c a) + B a a' * (c a' * c a')) k) k := by
    rw [e, ← sumTo_mul_left]
    refine sumTo_le fun a ha => ?_
    rw [← sumTo_mul_left]
    exact sumTo_le fun a' ha' => hterm a ha a' ha'
  have hhalf : sumTo (fun a => sumTo (fun a' => B a a' * (c a * c a)) k) k ≤ s * s * dot k c c := by
    unfold dot; rw [← sumTo_mul_left]
    refine sumTo_le fun a ha => ?_
    rw [sumTo_mul_right]
    exact OrderedRing.mul_le_mul_of_nonneg_right (hrow a ha) (mul_self_nonneg (c a))
  have hswap : sumTo (fun a => sumTo (fun a' => B a a' * (c a' * c a')) k) k = sumTo (fun a => sumTo (fun a' => B a a' * (c a * c a)) k) k := by
    rw [sumTo_comm]
    exact sumTo_congr fun a _ => sumTo_congr fun a' _ => by rw [hB a' a]
  have hsplit : sumTo (fun a => sumTo (fun a' => B a a' * (c a * c a) + B a a' * (c a' * c a')) k) k =
      sumTo (fun a => sumTo (fun a' => B a a' * (c a * c a)) k) k + sumTo (fun a => sumTo (fun a' => B a a' * (c a' * c a')) k) k := by
    rw [← sumTo_add]; exact sumTo_congr fun a _ => sumTo_add _ _ _
  rw [hsplit, hswap] at hsum
  have h2 := OrderedRing.mul_le_mul_of_nonneg_left hc.2 (mul_self_nonneg s)
  grind

end CertEdit
