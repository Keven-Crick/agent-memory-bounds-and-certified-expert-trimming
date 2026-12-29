-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import MsrProbe.Packed
import MsrTrim.Cert

/-!
# Certificates for whole prompts

For each layer and position of a prompt a certificate has ten numbers of 16 bits: the 8 chosen experts in increasing order, `bar` and `low`. All chosen experts have at least the recorded score `low`, and all cut
experts of the layer stay below `bar` by the slack. If `bar < low`, no cut expert is chosen (`Strip.excluded`), and that holds for all machines whose scores are off by up to half of the slack.
`Text.exact` puts this together for all layers and positions: a network without the cut experts computes the same states as the whole one, whatever its layers do. The numbers do not depend on how many
experts are cut. 32 positions form one block, which the kernel checks with a few operations on large numbers (`Packed`).
-/

namespace MsrProbe

open Lean.Grind Std CertEdit MsrTrim

universe u v

/-- A top bit in all 320 digits of a block. -/
def tops : Nat := 0x80008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000
/-- 1 in all digits. -/
def ones : Nat := 0x10001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001000100010001
/-- A top bit where a digit has to be smaller than the next one: the experts among themselves, and `bar` before `low`. -/
def pairs : Nat := 0x8000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000000080000000800080008000800080008000800000008000000080008000800080008000800080000000800000008000800080008000800080008000
/-- 1 at the last expert of each position. -/
def lasts : Nat := 0x100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000

theorem tops_eq : tops = val (fun _ => 32768) 320 := by decide +kernel
theorem ones_eq : ones = val (fun _ => 1) 320 := by decide +kernel
theorem pairs_eq : pairs = val (fun i => if i % 10 < 7 ∨ i % 10 = 8 then 32768 else 0) 320 := by decide +kernel
theorem lasts_eq : lasts = val (fun i => if i % 10 = 7 then 1 else 0) 320 := by decide +kernel

/-- The check of a block for a model with `E` experts in a layer. -/
def blockOk (E z : Nat) : Bool :=
  Nat.beq (Nat.shiftRight z 5120) 0 && (Nat.beq (Nat.land z tops) 0 && (Nat.beq (Nat.land (Nat.add z (Nat.mul (Nat.sub 32768 E) lasts)) tops) 0 &&
    Nat.beq (Nat.land (Nat.sub (Nat.add (Nat.shiftRight z 16) tops) (Nat.add z ones)) pairs) pairs))

theorem val_mul (c : Nat) (f : Nat → Nat) (n : Nat) : val (fun i => c * f i) n = c * val f n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [val, ih, Nat.mul_add, Nat.mul_assoc]

theorem lt_of_shift {z n : Nat} (h : z >>> (16 * n) = 0) : z < 2 ^ (16 * n) := by
  rw [Nat.shiftRight_eq_div_pow] at h
  exact Nat.lt_of_div_eq_zero (Nat.pow_pos (by decide)) h

theorem dig_high {z n : Nat} (h : z < 2 ^ (16 * n)) : dig z n = 0 := by unfold dig; rw [Nat.div_eq_of_lt h]

set_option exponentiation.threshold 5200 in
/-- **What a passed block means**, for each of its 32 positions. -/
theorem blockOk_spec {E z : Nat} (h : blockOk E z = true) {p : Nat} (hp : p < 32) :
    (∀ i, i < 7 → dig z (10 * p + i) < dig z (10 * p + (i + 1))) ∧ dig z (10 * p + 7) < E ∧ dig z (10 * p + 8) < dig z (10 * p + 9) := by
  simp only [blockOk, Bool.and_eq_true] at h
  obtain ⟨hz, h0, h1, h2⟩ := h
  have hz : z < 2 ^ (16 * 320) := lt_of_shift (n := 320) (Nat.eq_of_beq_eq_true hz)
  have h0 : z &&& tops = 0 := Nat.eq_of_beq_eq_true h0
  have h1 : (z + (32768 - E) * lasts) &&& tops = 0 := Nat.eq_of_beq_eq_true h1
  have h2 : (z >>> 16 + tops - (z + ones)) &&& pairs = pairs := Nat.eq_of_beq_eq_true h2
  have ht : ∀ i, i < 320 → 32768 ≤ dig tops i := fun i hi => by rw [tops_eq, dig_val (fun _ _ => by decide) hi]; exact Nat.le_refl _
  have a1 : ∀ i, i < 320 → dig z i < 32768 := fun i hi => clear_of_and h0 (ht i hi)
  have a2 : ∀ i, i < 320 → dig (z / 65536) i < 32768 := fun i hi => by
    rw [dig_shift]
    by_cases hi' : i + 1 < 320
    · exact a1 _ hi'
    · have : i + 1 = 320 := by omega
      rw [this, dig_high (n := 320) hz]; decide
  have less : ∀ i, i < 320 → (i % 10 < 7 ∨ i % 10 = 8) → dig z i < dig z (i + 1) := fun i hi hm => by
    rw [← dig_shift]
    refine less_of_guard hz (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hz) a1 a2 ?_ hi (m := pairs) ?_
    · rw [← tops_eq, ← ones_eq]; rw [Nat.shiftRight_eq_div_pow] at h2; exact h2
    · rw [pairs_eq, dig_val (fun j _ => by split <;> decide) hi, ite_eq_left hm]; exact Nat.le_refl _
  refine ⟨fun i hi => less _ (by omega) (by omega), ?_, less _ (by omega) (by omega)⟩
  have e : (32768 - E) * lasts = val (fun i => (32768 - E) * if i % 10 = 7 then 1 else 0) 320 := by rw [val_mul, lasts_eq]
  have b : ∀ i, i < 320 → ((32768 - E) * if i % 10 = 7 then 1 else 0) ≤ 32768 := fun i _ => by split <;> omega
  refine below_of_add hz a1 (fun i hi => ?_) ?_ h1 (i := 10 * p + 7) (by omega) (ht _ (by omega)) ?_
  · rw [e, dig_val (fun j hj => by have := b j hj; omega) hi]; exact b i hi
  · rw [e]; exact val_lt fun j hj => by have := b j hj; omega
  · rw [e, dig_val (fun j hj => by have := b j hj; omega) (by omega), ite_eq_left (by omega), Nat.mul_one]

/-- One layer of a prompt, in blocks of 32 positions. -/
abbrev Strip := List Nat

/-- The check of a layer for a prompt of `T` tokens. -/
def Strip.ok (E T : Nat) (S : Strip) : Bool := Nat.ble T (32 * S.length) && S.all (blockOk E)

/-- Number `i` of position `p`: 0 to 7 the chosen experts, 8 `bar`, 9 `low`. -/
def Strip.at (S : Strip) (p i : Nat) : Nat := dig (S.getD (p / 32) 0) (10 * (p % 32) + i)

theorem Strip.ok_spec {E T : Nat} {S : Strip} (h : S.ok E T = true) {p : Nat} (hp : p < T) :
    (∀ i, i < 7 → S.at p i < S.at p (i + 1)) ∧ S.at p 7 < E ∧ S.at p 8 < S.at p 9 := by
  simp only [Strip.ok, Bool.and_eq_true] at h
  have h1 := Nat.le_of_ble_eq_true h.1
  have h2 : S.getD (p / 32) 0 ∈ S := getD_mem (by omega)
  exact blockOk_spec (List.all_eq_true.mp h.2 _ h2) (Nat.mod_lt _ (by decide))

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- The real scores `g` at position `p` keep the recorded limits up to `tol`, in units of `1 / scale`. -/
def Strip.Keeps (S : Strip) (cut : Nat → Bool) (E scale offset slack tol p : Nat) (g : Nat → K) : Prop :=
  (∀ i, i < 8 → ofInt (S.at p 9) ≤ ofInt scale * g (S.at p i) + ofInt offset + ofInt tol) ∧
    ∀ e, e < E → cut e = true → ofInt scale * g e + ofInt offset + ofInt slack ≤ ofInt (S.at p 8) + ofInt tol

variable [DecidableLT K] [DecidableEq K]

/-- **What a passed check means for the network.** Every cut expert has at least 8 experts ahead of it. -/
theorem Strip.excluded {S : Strip} {cut : Nat → Bool} {E scale offset slack tol T p : Nat} (h : S.ok E T = true) (hs : 0 < scale) (ht : 2 * tol ≤ slack) (hp : p < T)
    {g : Nat → K} (hg : S.Keeps cut E scale offset slack tol p g) : ∀ e, e < E → cut e = true → 8 ≤ rank (better g) whole E e := by
  intro e he hce
  obtain ⟨h1, h2, h3⟩ := S.ok_spec h hp
  obtain ⟨hn, hcut⟩ := hg
  have a2 := hcut e he hce
  -- each named expert is ahead of the cut one
  have ahead : ∀ i, i < 8 → g e < g (S.at p i) := fun i hi => by
    have a1 := hn i hi
    have b4 : ofInt (K := K) ((S.at p 8 : Nat) : Int) < ofInt ((S.at p 9 : Nat) : Int) := ofInt_lt (by omega)
    have b5 : ofInt (K := K) (tol : Int) + ofInt (tol : Int) ≤ ofInt (slack : Int) := by rw [← ofInt_add]; exact ofInt_le (by omega)
    have hs' : (0 : K) < ofInt scale := ofInt_pos (by omega)
    have b6 : ofInt scale * g e < ofInt scale * g (S.at p i) := by grind
    rcases Std.le_total (a := g (S.at p i)) (b := g e) with h4 | h4
    · have := OrderedRing.mul_le_mul_of_nonneg_left h4 (Std.le_of_lt hs'); grind
    · by_cases h5 : g (S.at p i) = g e
      · rw [h5] at b6; exact absurd b6 (Std.lt_irrefl)
      · grind
  have c0 : S.at p 0 < S.at p 1 := h1 0 (by decide)
  have c1 : S.at p 1 < S.at p 2 := h1 1 (by decide)
  have c2 : S.at p 2 < S.at p 3 := h1 2 (by decide)
  have c3 : S.at p 3 < S.at p 4 := h1 3 (by decide)
  have c4 : S.at p 4 < S.at p 5 := h1 4 (by decide)
  have c5 : S.at p 5 < S.at p 6 := h1 5 (by decide)
  have c6 : S.at p 6 < S.at p 7 := h1 6 (by decide)
  let l := [S.at p 0, S.at p 1, S.at p 2, S.at p 3, S.at p 4, S.at p 5, S.at p 6, S.at p 7]
  have hinc : increasing 0 l = true := by
    simp only [l, increasing, Bool.and_eq_true, Nat.ble_eq]
    exact ⟨Nat.zero_le _, c0, c1, c2, c3, c4, c5, c6, trivial⟩
  refine le_rank_of_dominators (fun j => l.contains j) ?_ fun j _ hj => ?_
  · refine Nat.le_trans (Nat.le_of_eq rfl) (length_le_countP hinc fun y hy => ?_)
    simp only [l, List.mem_cons, List.not_mem_nil, or_false] at hy; omega
  · have hj : j ∈ l := by simpa using hj
    have : g e < g j := by
      simp only [l, List.mem_cons, List.not_mem_nil, or_false] at hj
      rcases hj with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> exact ahead _ (by decide)
    simp [better, this]

/-- The check of `T` tokens: one strip for each layer. -/
def promptOk (E T : Nat) (P : List Strip) : Bool := P.all fun S => S.ok E T

/-- 24537 at `bar` and 8184 at `low`: with that added, the top bit tells whether `bar` is at least 8231 and whether `low` is at least 24584. -/
def limits : Nat := 0x1ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd9000000000000000000000000000000001ff85fd900000000000000000000000000000000
/-- A top bit at `bar`. -/
def bars : Nat := 0x8000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000000080000000000000000000000000000000000000008000000000000000000000000000000000000000800000000000000000000000000000000000

/-- Both limits of every position stand for scores between -8 and 8 (as integers: 1024 for one unit, plus 16384). Used where scores are rounded to BF16, whose steps are at most 1/32 there (`Rounded`). -/
def rangeOk (z : Nat) : Bool := Nat.beq (Nat.land (Nat.add z limits) tops) bars

/-- `cuts` names the cut experts of each layer. -/
def inCuts (cuts : List (List Nat)) (l e : Nat) : Bool := (cuts.getD l []).contains e

/-- **The certificate of a text**: the cut experts of each layer, and for the prefix, which several texts may share, and for the text behind it the number of tokens and one strip for each layer. -/
structure Text where
  cuts : List (List Nat)
  prefixLength : Nat
  prefixStrips : List Strip
  length : Nat
  strips : List Strip

/-- The check of a certificate for a network of `L` layers with `E` experts each. -/
def Text.ok (E L : Nat) (x : Text) : Bool :=
  Nat.beq x.prefixStrips.length L && (Nat.beq x.strips.length L && (promptOk E x.prefixLength x.prefixStrips && promptOk E x.length x.strips))

/-- All limits of the certificate stand for scores between -8 and 8. -/
def Text.inRange (x : Text) : Bool := x.prefixStrips.all (fun S => S.all rangeOk) && x.strips.all fun S => S.all rangeOk

/-- `score l p` are the scores of the whole network in layer `l` at position `p`. They keep the recorded limits at all positions of the prefix and of the text. -/
def Text.Keeps (x : Text) (E L scale offset slack tol : Nat) (score : Nat → Nat → Nat → K) : Prop :=
  ∀ l, l < L → (∀ p, p < x.prefixLength → (x.prefixStrips.getD l []).Keeps (inCuts x.cuts l) E scale offset slack tol p (score l p)) ∧
    ∀ p, p < x.length → (x.strips.getD l []).Keeps (inCuts x.cuts l) E scale offset slack tol p (score l (x.prefixLength + p))

/-- **Certified text.** If the check passes and the scores of the whole network keep the recorded limits, the network without the cut experts has the same states as the whole one after every layer and at every
position of prefix and text. Nothing is assumed about the layers except that a position depends on itself and earlier ones only. -/
theorem Text.exact {α : Type v} {N : Moe α} (hN : N.Causal) {score : Nat → Nat → Nat → K} {x : Text} {E L scale offset slack tol : Nat} {s0 : Nat → α}
    (hord : ∀ l s p, ∃ g : Nat → K, N.order l s p = better g) (hrun : ∀ l p, N.order l (N.full E 8 s0 l) p = better (score l p)) (hok : x.ok E L = true)
    (hs : 0 < scale) (ht : 2 * tol ≤ slack) (hg : x.Keeps E L scale offset slack tol score) :
    ∀ l, l ≤ L → ∀ p, p < x.prefixLength + x.length → N.run (inCuts x.cuts) E 8 s0 l p = N.full E 8 s0 l p := by
  simp only [Text.ok, Bool.and_eq_true] at hok
  obtain ⟨n1, n2, k1, k2⟩ := hok
  have n1 := Nat.eq_of_beq_eq_true n1
  have n2 := Nat.eq_of_beq_eq_true n2
  have mem : ∀ (P : List Strip) l, l < P.length → P.getD l [] ∈ P := fun P l hl => by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hl]; exact List.getElem_mem hl
  refine Moe.run_prefix hN (fun l s p => ?_) fun l hl p hp => ?_
  · obtain ⟨g, h⟩ := hord l s p
    rw [h]; exact better_isOrder g
  · rw [hrun]
    by_cases hp' : p < x.prefixLength
    · exact Strip.excluded (List.all_eq_true.mp k1 _ (mem _ l (by omega))) hs ht hp' ((hg l hl).1 p hp')
    · have h1 := (hg l hl).2 (p - x.prefixLength) (by omega)
      rw [show x.prefixLength + (p - x.prefixLength) = p by omega] at h1
      exact Strip.excluded (List.all_eq_true.mp k2 _ (mem _ l (by omega))) hs ht (by omega) h1

/-- **The weights of the cut experts can be deleted.** `N'` is any network that agrees with `N` as long as no cut expert is chosen, for example the one from which the weights of the cut experts were removed. -/
theorem Text.exact_deleted {α : Type v} {N N' : Moe α} (hN : N.Causal) {score : Nat → Nat → Nat → K} {x : Text} {E L scale offset slack tol : Nat} {s0 : Nat → α}
    (hord : ∀ l s p, ∃ g : Nat → K, N.order l s p = better g) (hrun : ∀ l p, N.order l (N.full E 8 s0 l) p = better (score l p)) (hok : x.ok E L = true)
    (hs : 0 < scale) (ht : 2 * tol ≤ slack) (hg : x.Keeps E L scale offset slack tol score) (h1 : N'.order = N.order)
    (h2 : ∀ l r s, (∀ p e, e ∈ r p → inCuts x.cuts l e = false) → N'.step l r s = N.step l r s) :
    ∀ l, l ≤ L → ∀ p, p < x.prefixLength + x.length → N'.run (inCuts x.cuts) E 8 s0 l p = N.full E 8 s0 l p := by
  intro l hl p hp
  rw [Moe.run_deleted h1 h2 l]
  exact Text.exact hN hord hrun hok hs ht hg l hl p hp

end MsrProbe
