-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0

/-!
# Many comparisons in one subtraction

A number is read as digits of 16 bits. If all digits are below 2^15, the top bit of each digit is free, and one subtraction of large numbers compares all pairs of digits at once: with
`guard` in every top bit, the top bit of digit `i` of `b + guard - (a + ones)` stays set exactly if `a i < b i`, and no digit borrows from the next. The kernel calculates with large numbers
quickly, so a certificate with thousands of comparisons takes a few steps.
-/

namespace MsrProbe

/-- Digit `i` of 16 bits. -/
def dig (z i : Nat) : Nat := z / 2 ^ (16 * i) % 65536

/-- The number with the digits `f 0, …, f (n - 1)`. -/
def val (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => val f n + f n * 2 ^ (16 * n)

theorem pow_step (n : Nat) : 2 ^ (16 * (n + 1)) = 2 ^ (16 * n) * 65536 := by rw [Nat.mul_succ, Nat.pow_add]

theorem dig_lt (z i : Nat) : dig z i < 65536 := Nat.mod_lt _ (by decide)

theorem val_lt {f : Nat → Nat} {n : Nat} (h : ∀ i, i < n → f i < 65536) : val f n < 2 ^ (16 * n) := by
  induction n with
  | zero => simp [val]
  | succ n ih =>
    have h1 := ih fun i hi => h i (by omega)
    have h2 : f n * 2 ^ (16 * n) ≤ 65535 * 2 ^ (16 * n) := Nat.mul_le_mul_right _ (by have := h n (by omega); omega)
    rw [pow_step]; simp only [val]; omega

/-- Reading a digit of a number that was written digit by digit. -/
theorem dig_val {f : Nat → Nat} {n : Nat} (h : ∀ i, i < n → f i < 65536) {i : Nat} (hi : i < n) : dig (val f n) i = f i := by
  induction n with
  | zero => omega
  | succ n ih =>
    have hp : 0 < 2 ^ (16 * i) := Nat.pow_pos (by decide)
    by_cases hin : i < n
    · have h1 := ih (fun j hj => h j (by omega)) hin
      have e : f n * 2 ^ (16 * n) = 2 ^ (16 * i) * (65536 * (f n * 2 ^ (16 * (n - i - 1)))) := by
        have : 2 ^ (16 * n) = 2 ^ (16 * i) * (65536 * 2 ^ (16 * (n - i - 1))) := by
          rw [show (65536 : Nat) = 2 ^ 16 by decide, ← Nat.pow_add, ← Nat.pow_add]; congr 1; omega
        rw [this]; simp only [Nat.mul_left_comm, Nat.mul_comm, Nat.mul_assoc]
      unfold dig at h1 ⊢
      simp only [val]
      rw [e, Nat.add_mul_div_left _ _ hp, Nat.add_mul_mod_self_left]; exact h1
    · have : i = n := by omega
      subst this
      unfold dig; simp only [val]
      rw [Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt (val_lt fun j hj => h j (by omega)), Nat.zero_add]
      exact Nat.mod_eq_of_lt (h i (by omega))

/-- A number is given by its digits. -/
theorem val_dig (z n : Nat) : val (dig z) n = z % 2 ^ (16 * n) := by
  induction n with
  | zero => simp [val, Nat.mod_one]
  | succ n ih => rw [pow_step, Nat.mod_mul]; simp only [val, ih, dig]; rw [Nat.mul_comm (2 ^ (16 * n))]

theorem val_congr {f g : Nat → Nat} {n : Nat} (h : ∀ i, i < n → f i = g i) : val f n = val g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [val]; rw [ih fun i hi => h i (by omega), h n (by omega)]

theorem val_add (f g : Nat → Nat) (n : Nat) : val (fun i => f i + g i) n = val f n + val g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [val, ih, Nat.add_mul]; omega

/-- Shifting by one digit. -/
theorem dig_shift (z i : Nat) : dig (z / 65536) i = dig z (i + 1) := by
  unfold dig; rw [Nat.div_div_eq_div_mul, pow_step, Nat.mul_comm 65536]

/-- The top bit of a digit. -/
theorem top_bit (z i : Nat) : z.testBit (16 * i + 15) = decide (32768 ≤ dig z i) := by
  rw [Nat.testBit_eq_decide_div_mod_eq, Nat.pow_add, ← Nat.div_div_eq_div_mul, decide_eq_decide]
  unfold dig; generalize z / 2 ^ (16 * i) = x
  have : (2 : Nat) ^ 15 = 32768 := by decide
  omega

/-- `z &&& m = 0`: where `m` has a top bit, `z` has none. -/
theorem clear_of_and {z m i : Nat} (h : z &&& m = 0) (hm : 32768 ≤ dig m i) : dig z i < 32768 := by
  have h1 : (z &&& m).testBit (16 * i + 15) = false := by rw [h]; exact Nat.zero_testBit _
  rw [Nat.testBit_and, top_bit, top_bit, decide_eq_true hm, Bool.and_true] at h1
  have := of_decide_eq_false h1; omega

/-- `z &&& m = m`: where `m` has a top bit, `z` has one as well. -/
theorem set_of_and {z m i : Nat} (h : z &&& m = m) (hm : 32768 ≤ dig m i) : 32768 ≤ dig z i := by
  have h1 : (z &&& m).testBit (16 * i + 15) = true := by rw [h, top_bit]; exact decide_eq_true hm
  rw [Nat.testBit_and, top_bit, top_bit, decide_eq_true hm, Bool.and_true] at h1
  exact of_decide_eq_true h1

/-- **All comparisons at once.** The digits of `a` and `b` are below 2^15, and the marks `m` have a top bit in digit `i`. Then the test for the marked digits gives `a i < b i`. -/
theorem less_of_guard {a b m n i : Nat} (ha : a < 2 ^ (16 * n)) (hb : b < 2 ^ (16 * n)) (h1 : ∀ i, i < n → dig a i < 32768) (h2 : ∀ i, i < n → dig b i < 32768)
    (h : (b + val (fun _ => 32768) n - (a + val (fun _ => 1) n)) &&& m = m) (hi : i < n) (hm : 32768 ≤ dig m i) : dig a i < dig b i := by
  have e : b + val (fun _ => 32768) n - (a + val (fun _ => 1) n) = val (fun i => dig b i + 32768 - (dig a i + 1)) n := by
    have e1 : val (fun i => dig b i + 32768 - (dig a i + 1)) n + val (fun i => dig a i + 1) n = val (fun i => dig b i + 32768) n := by
      rw [← val_add]; exact val_congr fun j hj => by have := h1 j hj; omega
    have ea : val (dig a) n = a := by rw [val_dig, Nat.mod_eq_of_lt ha]
    have eb : val (dig b) n = b := by rw [val_dig, Nat.mod_eq_of_lt hb]
    have e2 := val_add (dig a) (fun _ => 1) n
    have e3 := val_add (dig b) (fun _ => 32768) n
    rw [ea] at e2; rw [eb] at e3; omega
  rw [e] at h
  have h3 := set_of_and h hm
  rw [dig_val (fun j hj => by have := h2 j hj; omega) hi] at h3
  have := h1 i hi; omega

/-- A digit stays below a limit `E`: adding `2^15 - E` does not reach the top bit. -/
theorem below_of_add {z c m n i E : Nat} (hz : z < 2 ^ (16 * n)) (h1 : ∀ i, i < n → dig z i < 32768) (hc : ∀ i, i < n → dig c i ≤ 32768) (hc' : c < 2 ^ (16 * n)) (h : (z + c) &&& m = 0)
    (hi : i < n) (hm : 32768 ≤ dig m i) (hE : dig c i = 32768 - E) : dig z i < E := by
  have e : z + c = val (fun i => dig z i + dig c i) n := by rw [val_add, val_dig, val_dig, Nat.mod_eq_of_lt hz, Nat.mod_eq_of_lt hc']
  rw [e] at h
  have h3 := clear_of_and h hm
  rw [dig_val (fun j hj => by have := h1 j hj; have := hc j hj; omega) hi] at h3
  have := h1 i hi; omega

end MsrProbe
