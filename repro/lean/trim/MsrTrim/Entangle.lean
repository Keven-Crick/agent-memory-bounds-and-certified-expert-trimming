-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import CertEdit.Edit

/-!
# Entanglement: when a cut cannot hit the trivia alone

`M` is any change of a linear layer, for example minus the part of its weights that is cut out. The columns of `X` are inputs that have to be left alone, `x` is an input
whose output shall change.

* `span_obstruction`: a change that vanishes on the protected inputs vanishes on everything they span. If `x` lies in the span, no free cut touches it.
* `span_rigid`: if the protected inputs span the whole space, the only free change is no change.
* `entanglement_floor`: in numbers. Write `x = X α + rest`. Then the effect on `x` is at most the drift `D` on the protected inputs times `‖α‖`, plus `‖M‖ ‖rest‖`.
  An effect of size `η` therefore costs a drift of at least `(η - ‖M‖ ‖rest‖) / ‖α‖`, for every cut, structured or not.

The obstruction holds for each matrix with the inputs that it really receives. In a dense network every MLP receives all inputs. In a mixture of experts an expert
receives only the ones that are routed to it, so its protected inputs may span little or nothing (`Sharp.routing_escapes`).
-/

namespace MsrTrim

open Lean.Grind Std CertEdit

universe u

section Exact

variable {K : Type u} [Field K]

/-- `M (X α) = (M X) α`. -/
theorem mulVec_comb (M X : Nat → Nat → K) (n m : Nat) (α : Nat → K) (i : Nat) :
    mulVec M n (mulVec X m α) i = mulVec (fun i s => mulVec M n (fun j => X j s) i) m α i := by
  show sumTo (fun j => M i j * sumTo (fun s => X j s * α s) m) n = sumTo (fun s => sumTo (fun j => M i j * X j s) n * α s) m
  rw [sumTo_congr fun j _ => (sumTo_mul_left (M i j) (fun s => X j s * α s) m).symm,
    sumTo_congr fun s _ => (sumTo_mul_right (α s) (fun j => M i j * X j s) n).symm, sumTo_comm]
  exact sumTo_congr fun s _ => sumTo_congr fun j _ => by grind

/-- **Obstruction.** A change without effect on the protected inputs has no effect on their combinations. -/
theorem span_obstruction {M X : Nat → Nat → K} {d n m : Nat} (h : ∀ s, s < m → ∀ i, i < d → mulVec M n (fun j => X j s) i = 0) (α : Nat → K) :
    ∀ i, i < d → mulVec M n (mulVec X m α) i = 0 := by
  intro i hi
  rw [mulVec_comb]
  exact sumTo_eq_zero fun s hs => by show mulVec M n (fun j => X j s) i * α s = 0; rw [h s hs i hi]; grind

theorem sumTo_single {n j : Nat} (hj : j < n) (f : Nat → K) : sumTo (fun i => f i * if i = j then 1 else 0) n = f j := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumTo]
    by_cases h : n = j
    · subst h; rw [sumTo_eq_zero fun i hi => by rw [ite_eq_right (by omega)]; grind]; simp; grind
    · rw [ih (by omega), ite_eq_right h]; grind

/-- **Rigidity.** If every unit vector is a combination of protected inputs, a change without effect on them is zero, entry by entry. -/
theorem span_rigid {M X : Nat → Nat → K} {d n m : Nat} (h : ∀ s, s < m → ∀ i, i < d → mulVec M n (fun j => X j s) i = 0)
    (hX : ∀ j, j < n → ∃ α : Nat → K, ∀ i, i < n → mulVec X m α i = if i = j then 1 else 0) : ∀ i, i < d → ∀ j, j < n → M i j = 0 := by
  intro i hi j hj
  obtain ⟨α, hα⟩ := hX j hj
  have h1 := span_obstruction h α i hi
  have h2 : mulVec M n (mulVec X m α) i = M i j := by
    show sumTo (fun q => M i q * mulVec X m α q) n = M i j
    rw [sumTo_congr fun q hq => by rw [hα q hq], sumTo_single hj]
  rw [← h2]; exact h1

end Exact

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- **Entanglement floor.** `D` bounds the drift on all `m` protected inputs together (the root of the sum of the squared lengths), `F` the Frobenius norm of the change,
`A` the length of `α` and `R` the length of the part of `x` that `X α` leaves. -/
theorem entanglement_floor {M X : Nat → Nat → K} {d n m : Nat} {x α : Nat → K} {D F A R : K} (hD : 0 ≤ D) (hF : 0 ≤ F)
    (hdrift : frobSq (fun i s => mulVec M n (fun j => X j s) i) d m ≤ D * D) (hM : frobSq M d n ≤ F * F)
    (hα : NormLe m α A) (hR : NormLe n (fun j => x j - mulVec X m α j) R) : NormLe d (mulVec M n x) (D * A + F * R) := by
  refine ((hα.mulVec hD hdrift).add (hR.mulVec hF hM)).congr fun i _ => ?_
  rw [← mulVec_comb]
  show sumTo _ n = sumTo _ n + sumTo _ n
  rw [← sumTo_add]; exact sumTo_congr fun j _ => by grind

/-- The floor as a lower bound for the damage: an effect of at least `η` on `x` needs a drift `D` with `η ≤ D A + F R`. -/
theorem drift_needed {M X : Nat → Nat → K} {d n m : Nat} {x α : Nat → K} {D F A R η : K} (hD : 0 ≤ D) (hF : 0 ≤ F)
    (hdrift : frobSq (fun i s => mulVec M n (fun j => X j s) i) d m ≤ D * D) (hM : frobSq M d n ≤ F * F)
    (hα : NormLe m α A) (hR : NormLe n (fun j => x j - mulVec X m α j) R) (hη : η * η ≤ dot d (mulVec M n x) (mulVec M n x)) : η ≤ D * A + F * R := by
  have h := entanglement_floor hD hF hdrift hM hα hR
  exact (Near.of_sq_le h.1 (Std.le_trans hη h.2)).2

end MsrTrim
