-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import MsrTrim.Network
import CertEdit.Field

/-!
# A certificate that the kernel can check

For each layer and position of a text the certificate names `k` experts, their recorded scores and the recorded scores of all cut experts of the layer, as
integers. `Sheet.ok` checks that every named expert is ahead of every cut one by more than `slack`. `Sheet.excluded` says what this means for the real scores: if they
are within half the slack of the recorded ones, no cut expert is chosen. With `untouched_of_sheets` and the theorems of `Network` the network with the cut then
computes the same numbers as the whole one.
-/

namespace MsrTrim

open Lean.Grind Std CertEdit

universe u v

/-- `n` numbers of `w` bits each, lowest first. -/
def fields (w : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | n + 1, z => Nat.mod z (Nat.pow 2 w) :: fields w n (Nat.shiftRight z w)

/-- Strictly increasing, starting at `b` or later. -/
def increasing : Nat → List Nat → Bool
  | _, [] => true
  | b, x :: t => Nat.ble b x && increasing (x + 1) t

/-- The certificate of one layer for one text. -/
structure Sheet where
  /-- the cut experts of this layer -/
  cuts : List Nat
  /-- number of positions -/
  positions : Nat
  /-- for each position `k` numbers of experts, their `k` scores, and one score for each cut expert, 16 bits each -/
  data : Nat

/-- One position: the named experts are different ones and lead all cut experts by more than the slack. -/
def cellOk (E k slack : Nat) (c : List Nat) : Bool :=
  let ids := c.take k; let top := (c.drop k).take k; let low := (c.drop (2 * k)).foldr Nat.max 0
  increasing 0 ids && ids.all (fun j => Nat.blt j E) && top.all fun s => Nat.blt (Nat.add low slack) s

def cellsOk (E k slack w : Nat) : Nat → Nat → Bool
  | 0, _ => true
  | n + 1, z => cellOk E k slack (fields 16 w z) && cellsOk E k slack w n (Nat.shiftRight z (Nat.mul 16 w))

/-- The fields of position `p`. -/
def Sheet.cell (S : Sheet) (k p : Nat) : List Nat := fields 16 (2 * k + S.cuts.length) (S.data >>> (16 * (2 * k + S.cuts.length) * p))

/-- **The check of a sheet.** -/
def Sheet.ok (S : Sheet) (E k slack : Nat) : Bool := cellsOk E k slack (2 * k + S.cuts.length) S.positions S.data

theorem length_fields (w n z : Nat) : (fields w n z).length = n := by
  induction n generalizing z with
  | zero => rfl
  | succ n ih => simp only [fields, List.length_cons, ih]

theorem cellsOk_spec {E k slack w n z : Nat} (h : cellsOk E k slack w n z = true) {p : Nat} (hp : p < n) :
    cellOk E k slack (fields 16 w (z >>> (16 * w * p))) = true := by
  induction n generalizing z p with
  | zero => omega
  | succ n ih =>
    simp only [cellsOk, Bool.and_eq_true] at h
    cases p with
    | zero => simpa using h.1
    | succ p =>
      have h1 := ih h.2 (p := p) (by omega)
      have e : z.shiftRight (Nat.mul 16 w) >>> (16 * w * p) = z >>> (16 * w * (p + 1)) := by
        show (z >>> (16 * w)) >>> (16 * w * p) = _
        rw [← Nat.shiftRight_add, Nat.mul_succ, Nat.add_comm]
      rwa [e] at h1

theorem le_of_increasing {b : Nat} {l : List Nat} (h : increasing b l = true) : ∀ y, y ∈ l → b ≤ y := by
  induction l generalizing b with
  | nil => intro y hy; simp at hy
  | cons x t ih =>
    simp only [increasing, Bool.and_eq_true] at h
    have h1 := Nat.le_of_ble_eq_true h.1
    intro y hy
    rcases List.mem_cons.mp hy with rfl | hy
    · exact h1
    · have := ih h.2 y hy; omega

/-- Different numbers below `E` are counted once each. -/
theorem length_le_countP {E b : Nat} {l : List Nat} (h : increasing b l = true) (hE : ∀ y, y ∈ l → y < E) : l.length ≤ (List.range E).countP fun j => l.contains j := by
  induction l generalizing b with
  | nil => simp
  | cons x t ih =>
    simp only [increasing, Bool.and_eq_true] at h
    have h1 := ih h.2 fun y hy => hE y (List.mem_cons_of_mem _ hy)
    have h2 : (List.range E).countP (fun j => t.contains j) < (List.range E).countP fun j => (x :: t).contains j := by
      refine countP_lt (fun y _ hy => ?_) (List.mem_range.mpr (hE x List.mem_cons_self)) (by simp) ?_
      · rw [List.contains_cons, hy, Bool.or_true]
      · cases hx : t.contains x with
        | false => rfl
        | true => have := le_of_increasing h.2 x (by simpa using hx); omega
    rw [List.length_cons]; omega

theorem le_foldr_max {l : List Nat} {x : Nat} (h : x ∈ l) : x ≤ l.foldr Nat.max 0 := by
  induction l with
  | nil => simp at h
  | cons y l ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih h) (Nat.le_max_right _ _)

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- The real scores `g` at position `p` are close to the recorded ones: `scale * g + offset` is within `tol` of the integer, for the named and for the cut experts. -/
def Sheet.Reads (S : Sheet) (k scale offset tol p : Nat) (g : Nat → K) : Prop :=
  (∀ i, i < k → Near (ofInt scale * g ((S.cell k p).getD i 0) + ofInt offset - ofInt ((S.cell k p).getD (k + i) 0)) (ofInt tol)) ∧
    ∀ i, i < S.cuts.length → Near (ofInt scale * g (S.cuts.getD i 0) + ofInt offset - ofInt ((S.cell k p).getD (2 * k + i) 0)) (ofInt tol)

theorem getD_mem {l : List Nat} {i : Nat} (h : i < l.length) : l.getD i 0 ∈ l := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]; exact List.getElem_mem h

theorem getD_take {l : List Nat} {i n : Nat} (h : i < n) : (l.take n).getD i 0 = l.getD i 0 := by
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_take]; simp [h]

theorem getD_drop {l : List Nat} {i n : Nat} : (l.drop n).getD i 0 = l.getD (n + i) 0 := by
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_drop]

variable [DecidableLT K] [DecidableEq K]

/-- **What a passed check means.** For all scores within the tolerance, each cut expert has at least `k` experts ahead of it. -/
theorem Sheet.excluded {S : Sheet} {E k slack scale offset tol p : Nat} (h : S.ok E k slack = true) (hs : 0 < scale) (ht : 2 * tol ≤ slack) (hp : p < S.positions)
    {g : Nat → K} (hg : S.Reads k scale offset tol p g) : ∀ e, e ∈ S.cuts → k ≤ rank (better g) whole E e := by
  intro e he
  have hc := cellsOk_spec h hp
  change cellOk E k slack (S.cell k p) = true at hc
  have hl : (S.cell k p).length = 2 * k + S.cuts.length := length_fields _ _ _
  obtain ⟨hn, hcut⟩ := hg
  generalize S.cell k p = c at hc hl hn hcut
  simp only [cellOk, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at hc
  obtain ⟨⟨h1, h2⟩, h3⟩ := hc
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp he
  have hlen : (c.take k).length = k := by rw [List.length_take]; omega
  refine le_rank_of_dominators (fun j => (c.take k).contains j) ?_ fun j _ hj => ?_
  · have := length_le_countP h1 h2; omega
  · -- one named expert against one cut expert
    obtain ⟨q, hq, hqj⟩ := List.mem_iff_getElem.mp (by simpa using hj : j ∈ c.take k)
    rw [hlen] at hq
    have e1 : c.getD q 0 = j := by
      rw [← getD_take hq, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega), hqj]; rfl
    have e2 : S.cuts.getD i 0 = S.cuts[i] := by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; rfl
    have a1 := hn q hq
    have a2 := hcut i hi
    rw [e1] at a1; rw [e2] at a2
    have b1 : c.getD (k + q) 0 ∈ (c.drop k).take k := by
      rw [← getD_drop, ← getD_take hq]; exact getD_mem (by rw [List.length_take, List.length_drop]; omega)
    have b2 : c.getD (2 * k + i) 0 ≤ (c.drop (2 * k)).foldr Nat.max 0 := by
      rw [← getD_drop]; exact le_foldr_max (getD_mem (by rw [List.length_drop]; omega))
    have b3 : (c.drop (2 * k)).foldr Nat.max 0 + slack < c.getD (k + q) 0 := h3 _ b1
    have b4 : ofInt (K := K) ((c.getD (2 * k + i) 0 + 2 * tol : Nat) : Int) < ofInt ((c.getD (k + q) 0 : Nat) : Int) := ofInt_lt (by omega)
    have b5 : ofInt (K := K) ((c.getD (2 * k + i) 0 + 2 * tol : Nat) : Int) = ofInt ((c.getD (2 * k + i) 0 : Nat) : Int) + 2 * ofInt (tol : Int) := by
      rw [show ((c.getD (2 * k + i) 0 + 2 * tol : Nat) : Int) = (c.getD (2 * k + i) 0 : Int) + ((tol : Int) + (tol : Int)) by omega, ofInt_add, ofInt_add]; grind
    have hs' : (0 : K) < ofInt scale := ofInt_pos (by omega)
    have b6 : ofInt scale * g S.cuts[i] < ofInt scale * g j := by unfold Near at a1 a2; grind
    have b7 : g S.cuts[i] < g j := by
      rcases Std.le_total (a := g j) (b := g S.cuts[i]) with h4 | h4
      · have := OrderedRing.mul_le_mul_of_nonneg_left h4 (Std.le_of_lt hs'); grind
      · by_cases h5 : g j = g S.cuts[i]
        · rw [h5] at b6; exact absurd b6 (Std.lt_irrefl)
        · grind
    simp [better, b7]

/-- **Certified text.** One passed sheet for every layer, and the scores of the whole network within the tolerance of the recorded ones: no cut expert is chosen anywhere in the
text. `Moe.run_prefix` and `Moe.generation_eq` then apply. -/
theorem untouched_of_sheets {α : Type v} {N : Moe α} {score : Nat → Nat → Nat → K} {sheets : List Sheet} {E k slack scale offset tol T : Nat} {s0 : Nat → α} {cut : Nat → Nat → Bool}
    (hN : ∀ l p, N.order l (N.full E k s0 l) p = better (score l p)) (hok : sheets.all (fun S => S.ok E k slack && Nat.ble T S.positions) = true)
    (hs : 0 < scale) (ht : 2 * tol ≤ slack) (hcut : ∀ l, l < sheets.length → ∀ e, e < E → cut l e = true → e ∈ (sheets.getD l ⟨[], 0, 0⟩).cuts)
    (hg : ∀ l, l < sheets.length → ∀ p, p < T → (sheets.getD l ⟨[], 0, 0⟩).Reads k scale offset tol p (score l p)) :
    N.Untouched cut E k s0 sheets.length T := by
  intro l hl p hp e he hc
  rw [hN]
  have h1 : sheets.getD l ⟨[], 0, 0⟩ ∈ sheets := by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hl]; exact List.getElem_mem hl
  have h2 := (List.all_eq_true.mp hok) _ h1
  rw [Bool.and_eq_true] at h2
  exact Sheet.excluded h2.1 hs ht (Nat.lt_of_lt_of_le hp (Nat.le_of_ble_eq_true h2.2)) (hg l hl p hp) e (hcut l hl e he hc)

end MsrTrim
