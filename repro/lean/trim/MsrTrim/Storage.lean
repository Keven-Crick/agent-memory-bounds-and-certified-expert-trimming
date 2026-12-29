-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import MsrTrim.Agent

/-!
# How many facts fit into NVFP4 weights

In NVFP4 a block of 16 weights has one 4-bit E2M1 code for each weight and one E4M3 scale. The two zeros of E2M1 are the same number, so a code has 15 different values. The scale is a
non-negative finite E4M3 number, one of 127. What a network computes depends on these values alone, whatever its architecture. A block therefore holds less than 70 bits, 4.35 bits for
each weight. This is an upper limit for every training method. Language models that were trained on synthetic biographies stored about 2 bits for each parameter (Allen-Zhu and Li,
arXiv:2404.05405); that number is measured, and the bound here does not explain it.
-/

namespace MsrTrim

/-- Twice the value of each E2M1 code. -/
def e2m1 : List Int := [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]

/-- The value of an E4M3 code below 127, in units of 2^-10. -/
def e4m3 (c : Nat) : Nat := if c / 8 = 0 then 2 * (c % 8) else (8 + c % 8) * 2 ^ (c / 8)

theorem e2m1_values : e2m1.length = 16 ∧ e2m1.eraseDups.length = 15 := by decide +kernel
theorem e4m3_values : ((List.range 127).map e4m3).eraseDups.length = 127 := by decide +kernel

/-- Different contents of a block of 16 weights. -/
def blockValues : Nat := 15 ^ 16 * 127

theorem block_bits : 2 ^ 69 < blockValues ∧ blockValues < 2 ^ 70 := by decide +kernel

/-- **Capacity of NVFP4.** `b` blocks of 16 weights hold at most `70 b / h` facts of `h` bits. -/
theorem nvfp4_capacity {b n h : Nat} (H : Knows (blockValues ^ b) (List.replicate n (2 ^ h)) 0) : n * h ≤ 70 * b := by
  rw [knows_iff, size_replicate, ← Nat.pow_mul] at H
  have h1 : blockValues ^ b ≤ (2 ^ 70) ^ b := Nat.pow_le_pow_left (Nat.le_of_lt block_bits.2) b
  rw [← Nat.pow_mul] at h1
  have h2 := (Nat.pow_le_pow_iff_right (a := 2) (by omega)).mp (Nat.le_trans H h1)
  rwa [Nat.mul_comm h] at h2

/-- With a look-up tool the same weights are free for skills: the bound for an agent without the tool counts skills and facts together. -/
theorem nvfp4_agent {b i k n h : Nat} (H : ClosedBook (blockValues ^ b) (List.replicate i (2 ^ k)) (List.replicate n (2 ^ h))) : i * k + n * h ≤ 70 * b := by
  rw [closed_iff, size_replicate, size_replicate, ← Nat.pow_mul, ← Nat.pow_mul, ← Nat.pow_add] at H
  have h1 : blockValues ^ b ≤ (2 ^ 70) ^ b := Nat.pow_le_pow_left (Nat.le_of_lt block_bits.2) b
  rw [← Nat.pow_mul] at h1
  have h2 := (Nat.pow_le_pow_iff_right (a := 2) (by omega)).mp (Nat.le_trans H h1)
  rwa [Nat.mul_comm k, Nat.mul_comm h] at h2

end MsrTrim
