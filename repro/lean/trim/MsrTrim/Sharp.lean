-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import MsrTrim.Margin
import MsrTrim.Mass
import MsrTrim.Dense
import MsrTrim.Entangle
import MsrTrim.Network

/-!
# The bounds are attained, and no hypothesis can be dropped

Small examples over the rational numbers.
-/

namespace MsrTrim.Sharp

open CertEdit

/-- The router picks the best ones, and among equal scores the smaller numbers. -/
theorem route_picks_the_best :
    route (better fun e => ([1, 5, 2, 4] : List Rat).getD e 0) whole 4 2 = [1, 3] ∧
      route (better fun e => ([1, 1, 1] : List Rat).getD e 0) whole 3 2 = [0, 1] ∧
      route (better fun e => ([1, 5, 2, 4] : List Rat).getD e 0) (fun e => e == 1) 4 2 = [2, 3] := by decide +kernel

/-- `route_eq` needs `k` experts ahead of every cut one. With `k - 1` of them the choice changes. -/
theorem one_short :
    let g : Nat → Rat := fun e => ([1, 5, 2, 4] : List Rat).getD e 0
    rank (better g) whole 4 3 = 1 ∧ route (better g) (fun e => e == 3) 4 2 ≠ route (better g) whole 4 2 := by decide +kernel

/-- `ahead_in_ball` needs a strict inequality: here the lead equals `L r`, the two scores meet in the ball, and the cut expert wins the tie. -/
theorem margin_is_sharp :
    let w : Nat → Nat → Rat := fun e _ => if e = 0 then -1 else 1
    NormLe 1 (fun i => w 1 i - w 0 i) 2 ∧ NormLe 1 (fun i => (fun _ => (0 : Rat)) i - (fun _ => (1 : Rat)) i) 1 ∧
      2 * 1 = dot 1 (w 1) (fun _ => 1) - dot 1 (w 0) (fun _ => 1) ∧ route (better fun e => dot 1 (w e) fun _ => 0) whole 2 1 = [0] := by
  refine ⟨⟨by decide +kernel, by decide +kernel⟩, ⟨by decide +kernel, by decide +kernel⟩, by decide +kernel, by decide +kernel⟩

/-- **The row of a cut expert in the router has to stay** where the weights are a softmax over all experts. The expert with number 2 is not chosen, and yet the weight of the chosen one changes
if it is taken out of the sum. -/
theorem softmax_without_the_cut_expert :
    let s : Nat → Rat := fun e => ([3, 2, 1] : List Rat).getD e 0
    route (better s) (fun e => e == 2) 3 1 = route (better s) whole 3 1 ∧ s 0 / sumTo s 3 ≠ s 0 / sumTo (fun e => if e == 2 then 0 else s e) 3 := by decide +kernel

/-- `drop_bound` is attained. -/
theorem drop_tight :
    let p : Nat → Rat := fun _ => 1 / 2
    let v : Nat → Nat → Rat := fun e _ => if e = 0 then 0 else 1
    let cut : Nat → Bool := fun e => e == 1
    mix 2 p v 0 - mix 2 (fun e => if cut e then 0 else p e) v 0 = cutMass cut p 2 * 1 ∧ cutMass cut p 2 = 1 / 2 := by decide +kernel

/-- `reroute_bound` is attained: the factor 2 is needed when the weight goes to another expert. -/
theorem reroute_tight :
    let p : Nat → Rat := fun e => if e = 2 then 0 else 1 / 2
    let q : Nat → Rat := fun e => if e = 1 then 0 else 1 / 2
    let v : Nat → Nat → Rat := fun e _ => if e = 1 then -1 else 1
    let cut : Nat → Bool := fun e => e == 1
    sumTo p 3 = 1 ∧ sumTo q 3 = 1 ∧ mix 3 q v 0 - mix 3 p v 0 = 2 * cutMass cut p 3 * 1 := by decide +kernel

/-- The signed certificate accepts a cut that the bound by norms refuses. -/
theorem signed_is_stronger :
    let D : Nat → Rat := fun a => if a = 0 then 1 else -1
    let c : Nat → Rat := fun _ => 1
    dot 2 D c = 0 ∧ dot 2 D D * dot 2 c c = 2 * 2 := by decide +kernel

/-- `entanglement_floor` is attained: the change that moves `x = 2 x₀` by 2 moves the protected `x₀` by 1. -/
theorem floor_tight :
    let M : Nat → Nat → Rat := fun _ _ => 1
    let X : Nat → Nat → Rat := fun _ _ => 1
    frobSq (fun i s => mulVec M 1 (fun j => X j s) i) 1 1 = 1 * 1 ∧ mulVec M 1 (mulVec X 1 fun _ => 2) 0 = 1 * 2 := by decide +kernel

/-- **Routing escapes the obstruction.** The protected input 1 spans the whole space, so in a dense layer no change is free (`span_rigid`). In a mixture of two linear experts, of which the router
sends positive inputs to the first and negative ones to the second, the second can be cut: the protected input keeps its output, the input -1 does not. -/
theorem routing_escapes :
    let g : Rat → Nat → Rat := fun x e => if e = 0 then x else -x
    let out : (Nat → Bool) → Rat → Rat := fun cut x => ((route (better (g x)) cut 2 1).map fun e => (if e = 0 then 1 else 5) * x).sum
    out (fun e => e == 1) 1 = out whole 1 ∧ out (fun e => e == 1) (-1) ≠ out whole (-1) := by decide +kernel

/-- A network of identical layers with two experts. The second one is chosen where the state exceeds 3. -/
def toy : Moe Rat where
  order _ s p := better fun e => if e = 0 then 1 else s p - 2
  step _ r s p := s p + ((r p).map fun e => if e = 0 then (1 : Rat) else 10).sum

/-- The initial state of position `p` is `p`. -/
def toyStart (p : Nat) : Rat := p

/-- **The hypotheses of `Moe.run_prefix` can be met, and its range is exact.** The toy network is causal, its router is an order, and with the second expert cut no position before 3 is touched in two
layers. At position 3 the cut network differs. -/
theorem prefix_is_exact :
    toy.Causal ∧ toy.IsOrder ∧ toy.Untouched (fun _ e => e == 1) 2 1 toyStart 2 3 ∧
      toy.run (fun _ e => e == 1) 2 1 toyStart 2 3 ≠ toy.full 2 1 toyStart 2 3 := by
  refine ⟨⟨fun l s s' p h => ?_, fun l r r' s s' p h => ?_⟩, fun _ _ _ => better_isOrder _, ?_, by decide +kernel⟩
  · show better _ = better _
    rw [h p (Nat.le_refl p)]
  · show s p + _ = s' p + _
    rw [(h p (Nat.le_refl p)).1, (h p (Nat.le_refl p)).2]
  · unfold Moe.Untouched; decide +kernel

/-- And what `span_rigid` says about the dense layer of the same size: a change that spares the input 1 is zero. -/
theorem dense_is_rigid (M : Nat → Nat → Rat) (h : mulVec M 1 (fun _ => 1) 0 = 0) : M 0 0 = 0 := by
  refine span_rigid (M := M) (X := fun _ _ => 1) (d := 1) (n := 1) (m := 1) (fun s _ i hi => ?_) (fun j hj => ⟨fun _ => 1, fun i hi => ?_⟩) 0 (by omega) 0 (by omega)
  · have : i = 0 := by omega
    subst this; exact h
  · have h1 : i = 0 := by omega
    have h2 : j = 0 := by omega
    subst h1; subst h2; decide +kernel

end MsrTrim.Sharp
