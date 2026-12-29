-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import MsrProbe.Strip

/-!
# Certificates for routers that round their scores

Many engines keep the scores of the router in BF16, that is with 8 significant bits. Between 4 and 8 a step of this format is 1/32, so experts that are a little apart become level. A certificate with a slack of 46/1024
covers this: the scores may be off by up to 7/1024 and are then rounded to a nearest number of the format, which moves them by up to 16/1024 more. The cut experts stay strictly behind the chosen ones, so neither ties
in the rounding nor ties among scores matter for them. `Text.exact_rounded` is `Text.exact` for such a router.
-/

namespace MsrProbe

open Lean.Grind Std CertEdit MsrTrim

universe u v

theorem limits_eq : limits = val (fun i => if i % 10 = 8 then 24537 else if i % 10 = 9 then 8184 else 0) 320 := by decide +kernel
theorem bars_eq : bars = val (fun i => if i % 10 = 8 then 32768 else 0) 320 := by decide +kernel

set_option exponentiation.threshold 5200 in
/-- What the test of the range means, for each of the 32 positions of a block. -/
theorem rangeOk_spec {E z : Nat} (hb : blockOk E z = true) (h : rangeOk z = true) {p : Nat} (hp : p < 32) : 8231 ≤ dig z (10 * p + 8) ∧ dig z (10 * p + 9) < 24584 := by
  simp only [blockOk, Bool.and_eq_true] at hb
  have hz : z < 2 ^ (16 * 320) := lt_of_shift (n := 320) (Nat.eq_of_beq_eq_true hb.1)
  have h0 : z &&& tops = 0 := Nat.eq_of_beq_eq_true hb.2.1
  have h1 : (z + limits) &&& tops = bars := Nat.eq_of_beq_eq_true h
  have ht : ∀ i, i < 320 → 32768 ≤ dig tops i := fun i hi => by rw [tops_eq, dig_val (fun _ _ => by decide) hi]; exact Nat.le_refl _
  have a1 : ∀ i, i < 320 → dig z i < 32768 := fun i hi => clear_of_and h0 (ht i hi)
  have b : ∀ i, i < 320 → (if i % 10 = 8 then 24537 else if i % 10 = 9 then 8184 else 0) < 32768 := fun i _ => by split <;> (try split) <;> omega
  -- no digit carries into the next one
  have e : ∀ i, i < 320 → dig (z + limits) i = dig z i + if i % 10 = 8 then 24537 else if i % 10 = 9 then 8184 else 0 := fun i hi => by
    have e1 : z + limits = val (fun i => dig z i + if i % 10 = 8 then 24537 else if i % 10 = 9 then 8184 else 0) 320 := by
      rw [val_add, val_dig, Nat.mod_eq_of_lt hz, limits_eq]
    rw [e1, dig_val (fun j hj => by have := a1 j hj; have := b j hj; omega) hi]
  have bit : ∀ i, i < 320 → decide (32768 ≤ dig (z + limits) i) = decide (32768 ≤ dig bars i) := fun i hi => by
    have h2 : ((z + limits) &&& tops).testBit (16 * i + 15) = bars.testBit (16 * i + 15) := by rw [h1]
    rw [Nat.testBit_and, top_bit, top_bit, top_bit, decide_eq_true (ht i hi), Bool.and_true] at h2; exact h2
  constructor
  · have h2 := bit (10 * p + 8) (by omega)
    rw [bars_eq, dig_val (fun j _ => by split <;> omega) (by omega), e _ (by omega), decide_eq_decide] at h2
    simp only [show (10 * p + 8) % 10 = 8 by omega, ite_true] at h2
    have := h2.mpr (Nat.le_refl _); omega
  · have h2 := bit (10 * p + 9) (by omega)
    rw [bars_eq, dig_val (fun j _ => by split <;> omega) (by omega), e _ (by omega), decide_eq_decide] at h2
    simp only [show (10 * p + 9) % 10 = 9 by omega, show ¬ (9 : Nat) = 8 by decide, ite_true, ite_false] at h2
    rcases Nat.lt_or_ge (dig z (10 * p + 9)) 24584 with h3 | h3
    · exact h3
    · exact absurd (h2.mp (by omega)) (by decide)

theorem Strip.range_spec {E T : Nat} {S : Strip} (h : S.ok E T = true) (hr : S.all rangeOk = true) {p : Nat} (hp : p < T) : 8231 ≤ S.at p 8 ∧ S.at p 9 < 24584 := by
  simp only [Strip.ok, Bool.and_eq_true] at h
  have h1 := Nat.le_of_ble_eq_true h.1
  have h2 : S.getD (p / 32) 0 ∈ S := getD_mem (by omega)
  exact rangeOk_spec (List.all_eq_true.mp h.2 _ h2) (List.all_eq_true.mp hr _ h2) (Nat.mod_lt _ (by decide))

variable {K : Type u} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- `rd` rounds to a nearest number of the format `F`: whatever distance `d` some number of the format keeps from `a`, the rounded value keeps it as well. How ties are broken is left open. -/
structure Nearest (F : K → Prop) (rd : K → K) : Prop where
  mem : ∀ a, F (rd a)
  best : ∀ a f d, F f → Near (f - a) d → Near (rd a - a) d

/-- Rounding keeps the order, though it may make numbers level. -/
theorem Nearest.mono {F : K → Prop} {rd : K → K} (h : Nearest F rd) {a b : K} (hab : a ≤ b) : rd a ≤ rd b := by
  rcases Std.le_total (a := rd a) (b := rd b) with h1 | h1
  · exact h1
  · -- otherwise `rd b` is at least as good for `a` and `rd a` for `b`, which leaves only `a = b`
    have ha : rd b + rd a ≤ a + a ∨ rd a ≤ rd b := by
      rcases Std.le_total (a := rd b) (b := a) with h2 | h2
      · have := h.best a (rd b) (a - rd b) (h.mem b) (by unfold Near; constructor <;> grind)
        unfold Near at this; left; grind
      · have := h.best a (rd b) (rd b - a) (h.mem b) (by unfold Near; constructor <;> grind)
        unfold Near at this; right; grind
    have hb : b + b ≤ rd b + rd a ∨ rd a ≤ rd b := by
      rcases Std.le_total (a := b) (b := rd a) with h2 | h2
      · have := h.best b (rd a) (rd a - b) (h.mem a) (by unfold Near; constructor <;> grind)
        unfold Near at this; left; grind
      · have := h.best b (rd a) (b - rd a) (h.mem a) (by unfold Near; constructor <;> grind)
        unfold Near at this; right; grind
    rcases ha with ha | ha
    · rcases hb with hb | hb
      · have e : a = b := by grind
        rw [e]; exact Std.le_refl _
      · exact hb
    · exact ha

/-- The format has all multiples of 1/32 from -8 to 8. BF16 has, because these numbers need no more than 8 significant bits. -/
def Fine (F : K → Prop) : Prop := ∀ m : Int, -256 ≤ m → m ≤ 256 → ∃ f, F f ∧ ofInt 32 * f = ofInt m

/-- Between -8 and 8 rounding moves a number by at most 1/64. Here for numbers `n / 1024`, times 1024. -/
theorem Nearest.limit {F : K → Prop} {rd : K → K} (h : Nearest F rd) (hF : Fine F) {n : Int} (h1 : -8192 ≤ n) (h2 : n ≤ 8192) {a : K} (ha : ofInt 1024 * a = ofInt n) :
    Near (ofInt 1024 * rd a - ofInt n) (ofInt 16) := by
  obtain ⟨f, hf, e⟩ := hF ((n + 16) / 32) (by omega) (by omega)
  have b1 : -16 ≤ 32 * ((n + 16) / 32) - n := by omega
  have b2 : 32 * ((n + 16) / 32) - n ≤ 16 := by omega
  generalize (n + 16) / 32 = m at e b1 b2
  have c1 := ofInt_le (K := K) b1
  have c2 := ofInt_le (K := K) b2
  rw [ofInt_sub, ofInt_mul] at c1 c2
  rw [ofInt_neg] at c1
  have hp : (0 : K) < ofInt 1024 := ofInt_pos (by decide)
  have h32 : ofInt (K := K) 1024 = ofInt 32 * ofInt 32 := by rw [← ofInt_mul]; rfl
  have hf' : ofInt 1024 * f = ofInt 32 * ofInt m := by rw [h32]; grind
  have h0 : ofInt (K := K) 1024 ≠ 0 := by intro h3; rw [h3] at hp; exact Std.lt_irrefl hp
  have hd : ofInt 1024 * ((ofInt 1024)⁻¹ * ofInt 16) = ofInt (K := K) 16 := by grind
  generalize (ofInt (K := K) 1024)⁻¹ * ofInt 16 = d at hd
  have hn : Near (f - a) d := by
    unfold Near
    constructor
    · refine le_of_mul_le hp ?_; grind
    · refine le_of_mul_le hp ?_; grind
  have h4 := h.best a f d hf hn
  unfold Near at h4 ⊢
  have h5 := OrderedRing.mul_le_mul_of_nonneg_left h4.1 (Std.le_of_lt hp)
  have h6 := OrderedRing.mul_le_mul_of_nonneg_left h4.2 (Std.le_of_lt hp)
  constructor <;> grind

/-- Scores that keep the recorded limits up to 7/1024 keep them up to 23/1024 after rounding. -/
theorem Strip.Keeps.rounded {F : K → Prop} {rd : K → K} (h : Nearest F rd) (hF : Fine F) {S : Strip} {cut : Nat → Bool} {E p : Nat} {g : Nat → K} (hr : 8231 ≤ S.at p 8 ∧ S.at p 9 < 24584)
    (hl : S.at p 8 < S.at p 9) (hg : S.Keeps cut E 1024 16384 46 7 p g) : S.Keeps cut E 1024 16384 46 23 p fun e => rd (g e) := by
  have hp : (0 : K) < ofInt ((1024 : Nat) : Int) := ofInt_pos (by decide)
  have h0 : ofInt (K := K) ((1024 : Nat) : Int) ≠ 0 := by intro h3; rw [h3] at hp; exact Std.lt_irrefl hp
  have inv : ∀ n : Int, ofInt ((1024 : Nat) : Int) * ((ofInt ((1024 : Nat) : Int))⁻¹ * ofInt n) = ofInt (K := K) n := fun n => by grind
  obtain ⟨hn, hc⟩ := hg
  have s1 : ofInt (K := K) ((23 : Nat) : Int) = ofInt ((7 : Nat) : Int) + ofInt 16 := by rw [← ofInt_add]; rfl
  constructor
  · intro i hi
    have a1 := hn i hi
    -- the limit as a score
    have h1 := inv ((S.at p 9 : Int) - 16391)
    generalize (ofInt (K := K) ((1024 : Nat) : Int))⁻¹ * ofInt ((S.at p 9 : Int) - 16391) = a at h1
    have h2 := h.limit hF (n := (S.at p 9 : Int) - 16391) (by omega) (by omega) h1
    have h3 : ofInt (K := K) ((S.at p 9 : Int) - 16391) = ofInt (S.at p 9 : Int) - ofInt ((16384 : Nat) : Int) - ofInt ((7 : Nat) : Int) := by rw [← ofInt_sub, ← ofInt_sub]; congr 1; omega
    have h4 : a ≤ g (S.at p i) := by refine le_of_mul_le hp ?_; rw [h1, h3]; grind
    have h5 := OrderedRing.mul_le_mul_of_nonneg_left (h.mono h4) (Std.le_of_lt hp)
    unfold Near at h2
    have h6 : ofInt (K := K) 1024 = ofInt ((1024 : Nat) : Int) := rfl
    rw [h6, h3] at h2; rw [s1]; grind
  · intro e he hce
    have a1 := hc e he hce
    have h1 := inv ((S.at p 8 : Int) - 16423)
    generalize (ofInt (K := K) ((1024 : Nat) : Int))⁻¹ * ofInt ((S.at p 8 : Int) - 16423) = a at h1
    have h2 := h.limit hF (n := (S.at p 8 : Int) - 16423) (by omega) (by omega) h1
    have h3 : ofInt (K := K) ((S.at p 8 : Int) - 16423) = ofInt (S.at p 8 : Int) - ofInt ((16384 : Nat) : Int) - ofInt ((46 : Nat) : Int) + ofInt ((7 : Nat) : Int) := by
      rw [← ofInt_sub, ← ofInt_sub, ← ofInt_add]; congr 1; omega
    have h4 : g e ≤ a := by refine le_of_mul_le hp ?_; rw [h1, h3]; grind
    have h5 := OrderedRing.mul_le_mul_of_nonneg_left (h.mono h4) (Std.le_of_lt hp)
    unfold Near at h2
    have h6 : ofInt (K := K) 1024 = ofInt ((1024 : Nat) : Int) := rfl
    rw [h6, h3] at h2; rw [s1]; grind

/-- **The assumptions can be met.** Between 4 and 8 the numbers of BF16 are the multiples of 1/32. Rounding to the nearest multiple of 1/32, here with ties upwards, is `Nearest`, and the format is `Fine`. -/
theorem nearest_multiple : Nearest (fun x : Rat => ∃ m : Int, 32 * x = m) (fun a => ((32 * a + 1 / 2).floor : Rat) / 32) ∧ Fine fun x : Rat => ∃ m : Int, 32 * x = m := by
  refine ⟨⟨fun a => ⟨(32 * a + 1 / 2).floor, by grind⟩, fun a f d ⟨m, hm⟩ hd => ?_⟩, fun m _ _ => ⟨(m : Rat) / 32, ⟨m, by grind⟩, ?_⟩⟩
  · have h1 : ((32 * a + 1 / 2).floor : Rat) ≤ 32 * a + 1 / 2 := Rat.floor_le _
    have h2 : 32 * a + 1 / 2 < ((32 * a + 1 / 2).floor : Rat) + 1 := by have := Rat.lt_floor_add_one (32 * a + 1 / 2); grind
    generalize (32 * a + 1 / 2).floor = n at h1 h2
    unfold Near at hd ⊢
    rcases Int.lt_trichotomy m n with h3 | h3 | h3
    · have h4 : (m : Rat) + 1 ≤ (n : Rat) := by have := Rat.intCast_le_intCast.mpr (show m + 1 ≤ n by omega); grind
      constructor <;> grind
    · subst h3; constructor <;> grind
    · have h4 : (n : Rat) + 1 ≤ (m : Rat) := by have := Rat.intCast_le_intCast.mpr (show n + 1 ≤ m by omega); grind
      constructor <;> grind
  · show ((32 : Int) : Rat) * ((m : Rat) / 32) = (m : Rat)
    grind

variable [DecidableLT K] [DecidableEq K]

/-- **Certified text, for a router that rounds its scores.** `score l p` are the scores before rounding. They keep the recorded limits up to 7/1024, and then a router in BF16, or in any other format with at least these
numbers, rounds them to a nearest one. The network without the cut experts has the same states as the whole one after every layer and at every position of the text. -/
theorem Text.exact_rounded {α : Type v} {N : Moe α} (hN : N.Causal) {F : K → Prop} {rd : K → K} (h : Nearest F rd) (hF : Fine F) {score : Nat → Nat → Nat → K} {x : Text} {E L : Nat} {s0 : Nat → α}
    (hord : ∀ l s p, ∃ g : Nat → K, N.order l s p = better g) (hrun : ∀ l p, N.order l (N.full E 8 s0 l) p = better fun e => rd (score l p e)) (hok : x.ok E L = true) (hr : x.inRange = true)
    (hg : x.Keeps E L 1024 16384 46 7 score) : ∀ l, l ≤ L → ∀ p, p < x.prefixLength + x.length → N.run (inCuts x.cuts) E 8 s0 l p = N.full E 8 s0 l p := by
  refine Text.exact (score := fun l p e => rd (score l p e)) (scale := 1024) (offset := 16384) (slack := 46) (tol := 23) hN hord hrun hok (by decide) (by decide) ?_
  simp only [Text.ok, Bool.and_eq_true] at hok
  obtain ⟨n1, n2, k1, k2⟩ := hok
  have n1 := Nat.eq_of_beq_eq_true n1
  have n2 := Nat.eq_of_beq_eq_true n2
  simp only [Text.inRange, Bool.and_eq_true] at hr
  have mem : ∀ (P : List Strip) l, l < P.length → P.getD l [] ∈ P := fun P l hl => by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hl]; exact List.getElem_mem hl
  intro l hl
  refine ⟨fun p hp => ?_, fun p hp => ?_⟩
  · have m := mem x.prefixStrips l (by omega)
    have o := List.all_eq_true.mp k1 _ m
    exact Strip.Keeps.rounded h hF (Strip.range_spec o (List.all_eq_true.mp hr.1 _ m) hp) (Strip.ok_spec o hp).2.2 ((hg l hl).1 p hp)
  · have m := mem x.strips l (by omega)
    have o := List.all_eq_true.mp k2 _ m
    exact Strip.Keeps.rounded h hF (Strip.range_spec o (List.all_eq_true.mp hr.2 _ m) hp) (Strip.ok_spec o hp).2.2 ((hg l hl).2 p hp)

end MsrProbe
