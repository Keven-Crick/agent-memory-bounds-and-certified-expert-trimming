-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertEdit.Norm

/-!
# Rank-`k` weight edits: invariance on a protected subspace and the bound outside it

A linear layer `y = W x` with `d` outputs and `n` inputs is edited to `W + U Vᵀ`. The columns of `Q` span the inputs that must
not be affected.
-/

namespace CertEdit

open Lean.Grind Std

universe u

section Exact

variable {K : Type u} [Field K]

/-- `Vᵀ (Q c) = (Vᵀ Q) c`. -/
theorem tMulVec_span (V Q : Nat → Nat → K) (n m : Nat) (c : Nat → K) (a : Nat) :
    tMulVec V n (mulVec Q m c) a = sumTo (fun s => sumTo (fun j => V j a * Q j s) n * c s) m := by
  show sumTo (fun j => V j a * sumTo (fun s => Q j s * c s) m) n = _
  rw [sumTo_congr fun j _ => (sumTo_mul_left (V j a) (fun s => Q j s * c s) m).symm,
    sumTo_congr fun s _ => (sumTo_mul_right (c s) (fun j => V j a * Q j s) n).symm, sumTo_comm]
  exact sumTo_congr fun s _ => sumTo_congr fun j _ => by grind

/-- **Null-space invariance.** If every column of `V` is orthogonal to every column of `Q`, the edit vanishes on the whole span
of `Q`, not only on the columns. -/
theorem nullspace_invariance {U V Q : Nat → Nat → K} {k n m : Nat}
    (h : ∀ a, a < k → ∀ s, s < m → sumTo (fun j => V j a * Q j s) n = 0) (c : Nat → K) (i : Nat) :
    mulVec (lowRank U V k) n (mulVec Q m c) i = 0 := by
  rw [lowRank_apply]
  refine sumTo_eq_zero fun a ha => ?_
  rw [tMulVec_span, sumTo_eq_zero fun s hs => by rw [h a ha s hs]; grind]
  grind

/-- The edited layer computes the same output as the original one on the protected span. -/
theorem edited_eq_on_span {W U V Q : Nat → Nat → K} {k n m : Nat}
    (h : ∀ a, a < k → ∀ s, s < m → sumTo (fun j => V j a * Q j s) n = 0) (c : Nat → K) (i : Nat) :
    mulVec (fun i j => W i j + lowRank U V k i j) n (mulVec Q m c) i = mulVec W n (mulVec Q m c) i := by
  have e : mulVec (fun i j => W i j + lowRank U V k i j) n (mulVec Q m c) i =
      mulVec W n (mulVec Q m c) i + mulVec (lowRank U V k) n (mulVec Q m c) i := by
    show sumTo _ n = sumTo _ n + sumTo _ n
    rw [← sumTo_add]; exact sumTo_congr fun j _ => by grind
  rw [e, nullspace_invariance h]; grind

/-- Orthogonality is also necessary when `U` has full column rank: an edit that vanishes on the columns of `Q` has `Vᵀ Q = 0`. -/
theorem orthogonal_of_invariance {U V Q : Nat → Nat → K} {d k n : Nat} {s : Nat}
    (hU : ∀ c : Nat → K, (∀ i, i < d → mulVec U k c i = 0) → ∀ a, a < k → c a = 0)
    (h : ∀ i, i < d → mulVec (lowRank U V k) n (fun j => Q j s) i = 0) :
    ∀ a, a < k → sumTo (fun j => V j a * Q j s) n = 0 :=
  hU (tMulVec V n fun j => Q j s) fun i hi => by rw [← lowRank_apply]; exact h i hi

/-- What is left of `x` after its projection `Q Qᵀ x`. No property of `Q` is assumed. -/
def residual (Q : Nat → Nat → K) (n m : Nat) (x : Nat → K) : Nat → K := fun j => x j - mulVec Q m (tMulVec Q n x) j

/-- Splitting `Vᵀ x` into a part from the protected subspace and a part from the residual. This is an identity for every matrix
`Q`; that `Q` is only approximately orthonormal in finite precision does not matter. -/
theorem tMulVec_split (V Q : Nat → Nat → K) (n m : Nat) (x : Nat → K) (a : Nat) :
    tMulVec V n x a =
      sumTo (fun s => sumTo (fun j => V j a * Q j s) n * tMulVec Q n x s) m + tMulVec V n (residual Q n m x) a := by
  rw [← tMulVec_span]
  show sumTo _ n = sumTo _ n + sumTo _ n
  rw [← sumTo_add]; exact sumTo_congr fun j _ => by simp only [residual]; grind

end Exact

section Bound

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- Squared Frobenius norm of `Vᵀ Q`, which is zero for an exact null-space edit. -/
def leakSq (V Q : Nat → Nat → K) (n k m : Nat) : K := frobSq (fun a s => sumTo (fun j => V j a * Q j s) n) k m

/-- Coefficients of the edit: `‖Vᵀ x‖ ≤ ε ‖Qᵀ x‖ + v ‖x - Q Qᵀ x‖`, where `ε` bounds the leak `Vᵀ Q` and `v` bounds `V`. -/
theorem coeff_bound {V Q : Nat → Nat → K} {n k m : Nat} {x : Nat → K} {ε v p r : K} (hε : 0 ≤ ε) (hv : 0 ≤ v)
    (hleak : leakSq V Q n k m ≤ ε * ε) (hV : frobSq V n k ≤ v * v)
    (hp : NormLe m (tMulVec Q n x) p) (hr : NormLe n (residual Q n m x) r) :
    NormLe k (tMulVec V n x) (ε * p + v * r) :=
  ((hp.mulVec (A := fun a s => sumTo (fun j => V j a * Q j s) n) hε hleak).add (hr.tMulVec hv hV)).congr fun a _ => tMulVec_split V Q n m x a

/-- **Perturbation bound for the stored edit.** The stored weights are `W + U Vᵀ + R`: `R` is everything that rounding to the
storage format did to the edit. With `u` a bound for the operator norm of `U`, and `ε`, `v`, `ρ` bounds for `Vᵀ Q`, `V` and `R`,

`‖(U Vᵀ + R) x‖ ≤ u (v ‖(I - Q Qᵀ) x‖ + ε ‖Qᵀ x‖) + ρ ‖x‖`. -/
theorem perturbation_bound {U V Q R : Nat → Nat → K} {d n k m : Nat} {x : Nat → K} {u ε v ρ p r b : K}
    (hU : ∀ c b, NormLe k c b → NormLe d (mulVec U k c) (u * b)) (hε : 0 ≤ ε) (hv : 0 ≤ v) (hρ : 0 ≤ ρ)
    (hleak : leakSq V Q n k m ≤ ε * ε) (hV : frobSq V n k ≤ v * v) (hR : frobSq R d n ≤ ρ * ρ)
    (hp : NormLe m (tMulVec Q n x) p) (hr : NormLe n (residual Q n m x) r) (hb : NormLe n x b) :
    NormLe d (mulVec (fun i j => lowRank U V k i j + R i j) n x) (u * (ε * p + v * r) + ρ * b) := by
  refine ((hU _ _ (coeff_bound hε hv hleak hV hp hr)).add (hb.mulVec hρ hR)).congr fun i _ => ?_
  rw [← lowRank_apply]
  show sumTo _ n = sumTo _ n + sumTo _ n
  rw [← sumTo_add]; exact sumTo_congr fun j _ => by grind

/-- Rounding `V` to a stored `V'` changes the coefficients by at most `‖V' - V‖_F ‖x‖`. -/
theorem coeff_quantized {V V' : Nat → Nat → K} {n k : Nat} {x : Nat → K} {c q b : K} (hq : 0 ≤ q)
    (hc : NormLe k (tMulVec V n x) c) (hE : frobSq (fun j a => V' j a - V j a) n k ≤ q * q) (hb : NormLe n x b) :
    NormLe k (tMulVec V' n x) (c + q * b) := by
  refine (hc.add (hb.tMulVec hq hE)).congr fun a _ => ?_
  show sumTo _ n = sumTo _ n + sumTo _ n
  rw [← sumTo_add]; exact sumTo_congr fun j _ => by grind

end Bound

end CertEdit
