-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import Init

/-!
# How many worlds a fixed number of parameter settings can know

A world is a table of facts: question `q` has one of `a` possible answers, and `as` lists the numbers of possible answers. A model
is a function `eval θ q` of its parameters `θ` and the question. Nothing is assumed about `eval`: any architecture, any arithmetic, any
way of training. The only limit is that `θ` takes at most `P` values, for example `P = 2^p` for `p` bits of weights.

`recall_count_le` counts the worlds that at least one parameter setting knows with at most `e` wrong answers. Exact storage, storage with errors
and random facts are special cases. That a model with too few bits cannot store all tables is the pigeonhole principle; Allen-Zhu and
Li (arXiv:2404.05405) use such a bound for language models, Houliston et al. (arXiv:2508.20755) for memory against tools.
-/

namespace MsrTrim

/-- All tables whose entry number `q` is below entry `q` of the list. -/
def worlds : List Nat → List (List Nat)
  | [] => [[]]
  | a :: as => (List.range a).flatMap fun x => (worlds as).map (x :: ·)

/-- The number of these tables. -/
def size : List Nat → Nat
  | [] => 1
  | a :: as => a * size as

/-- The number of questions to which `g` gives another answer than the table. -/
def wrong (g : Nat → Nat) : List Nat → Nat
  | [] => 0
  | x :: t => (if g 0 = x then 0 else 1) + wrong (fun q => g (q + 1)) t

/-- The number of tables with at most `e` deviations from a given one. -/
def ball : List Nat → Nat → Nat
  | [], _ => 1
  | _ :: as, 0 => ball as 0
  | a :: as, e + 1 => ball as (e + 1) + (a - 1) * ball as e

theorem ball_zero (as : List Nat) : ball as 0 = 1 := by
  induction as with
  | nil => rfl
  | cons a as ih => exact ih

theorem ball_mono (as : List Nat) (e : Nat) : ball as e ≤ ball as (e + 1) := by
  induction as generalizing e with
  | nil => exact Nat.le_refl _
  | cons a as ih =>
    cases e with
    | zero => simp only [ball]; exact Nat.le_trans (ih 0) (Nat.le_add_right _ _)
    | succ e => simp only [ball]; exact Nat.add_le_add (ih _) (Nat.mul_le_mul_left _ (ih _))

/-! ## Sums over lists -/

theorem countP_or_le {α : Type} (p q : α → Bool) (l : List α) : l.countP (fun x => p x || q x) ≤ l.countP p + l.countP q := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.countP_cons]; cases p x <;> cases q x <;> simp <;> omega

/-- A sum over `x < a` in which one summand may be larger than the others. -/
theorem sum_special (c P Q : Nat) (h : Q ≤ P) (f : Nat → Nat) (hc : f c ≤ P) (hf : ∀ x, x ≠ c → f x ≤ Q) (a : Nat) :
    ((List.range a).map f).sum ≤ P + (a - 1) * Q := by
  -- before `c` has been passed only the common bound is used up
  have key : ∀ a, ((List.range a).map f).sum ≤ (if c < a then P + (a - 1) * Q else a * Q) := by
    intro a
    induction a with
    | zero => simp
    | succ a ih =>
      rw [List.range_succ, List.map_append, List.sum_append]
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
      rcases Nat.lt_trichotomy c a with h1 | h1 | h1
      · rw [ite_eq_left h1] at ih; rw [ite_eq_left (by omega)]
        have h2 := hf a (by omega)
        have h3 : (a + 1 - 1) * Q = (a - 1) * Q + Q := by rw [← Nat.succ_mul]; congr 1; omega
        omega
      · subst h1; rw [ite_eq_right (by omega)] at ih; rw [ite_eq_left (by omega), Nat.add_sub_cancel]; omega
      · rw [ite_eq_right (by omega)] at ih; rw [ite_eq_right (by omega), Nat.succ_mul]; have := hf a (by omega); omega
  refine Nat.le_trans (key a) ?_
  split
  · exact Nat.le_refl _
  · cases a with
    | zero => simp
    | succ a => rw [Nat.succ_mul, Nat.add_sub_cancel]; omega

/-! ## Counting -/

theorem length_worlds (as : List Nat) : (worlds as).length = size as := by
  induction as with
  | nil => rfl
  | cons a as ih =>
    have h : ∀ l : List Nat, (l.flatMap fun x => (worlds as).map (x :: ·)).length = l.length * size as := by
      intro l
      induction l with
      | nil => simp
      | cons x l ihl => rw [List.flatMap_cons, List.length_append, ihl, List.length_map, ih, List.length_cons, Nat.succ_mul, Nat.add_comm]
    show (List.flatMap _ _).length = a * size as
    rw [h, List.length_range]

/-- One model knows at most `ball as e` worlds with at most `e` wrong answers. -/
theorem count_ball_le (as : List Nat) (g : Nat → Nat) (e : Nat) : (worlds as).countP (fun t => decide (wrong g t ≤ e)) ≤ ball as e := by
  induction as generalizing g e with
  | nil => simp [worlds, ball, wrong]
  | cons a as ih =>
    have h : ∀ l : List Nat, (l.flatMap fun x => (worlds as).map (x :: ·)).countP (fun t => decide (wrong g t ≤ e)) =
        (l.map fun x => (worlds as).countP fun t => decide ((if g 0 = x then 0 else 1) + wrong (fun q => g (q + 1)) t ≤ e)).sum := by
      intro l
      induction l with
      | nil => simp
      | cons x l ihl => rw [List.flatMap_cons, List.countP_append, ihl, List.countP_map, List.map_cons, List.sum_cons]; rfl
    show (List.flatMap _ _).countP _ ≤ _
    rw [h]
    let f : Nat → Nat := fun x => (worlds as).countP fun t => decide ((if g 0 = x then 0 else 1) + wrong (fun q => g (q + 1)) t ≤ e)
    show ((List.range a).map f).sum ≤ _
    have hsame : f (g 0) ≤ ball as e := by simpa [f] using ih (fun q => g (q + 1)) e
    cases e with
    | zero =>
      have hother : ∀ x, x ≠ g 0 → f x ≤ 0 := by
        intro x hx
        have h3 : ¬ g 0 = x := fun h => hx h.symm
        rw [Nat.le_zero, List.countP_eq_zero]
        intro t _ h4
        have h5 := of_decide_eq_true h4
        rw [ite_eq_right h3] at h5; omega
      have h1 := sum_special (g 0) (ball as 0) 0 (Nat.zero_le _) f hsame hother a
      simpa [ball] using h1
    | succ e =>
      have hother : ∀ x, x ≠ g 0 → f x ≤ ball as e := by
        intro x hx
        have h3 : ¬ g 0 = x := fun h => hx h.symm
        refine Nat.le_trans (Nat.le_of_eq ?_) (ih (fun q => g (q + 1)) e)
        apply List.countP_congr
        intro t _
        rw [ite_eq_right h3, decide_eq_true_eq, decide_eq_true_eq]; omega
      exact sum_special (g 0) (ball as (e + 1)) (ball as e) (ball_mono as e) f hsame hother a

/-- **Counting law.** At most `P * ball as e` of the `size as` possible worlds are known, with at most `e` wrong answers, by any of `P`
parameter settings. Divided by `size as` this bounds the chance that a random world can be stored. -/
theorem recall_count_le (as : List Nat) (eval : Nat → Nat → Nat) (P e : Nat) :
    (worlds as).countP (fun t => (List.range P).any fun θ => decide (wrong (eval θ) t ≤ e)) ≤ P * ball as e := by
  induction P with
  | zero => simp
  | succ P ih =>
    have h1 := countP_or_le (fun t => (List.range P).any fun θ => decide (wrong (eval θ) t ≤ e)) (fun t => decide (wrong (eval P) t ≤ e)) (worlds as)
    have h2 := count_ball_le as (eval P) e
    rw [Nat.succ_mul]
    refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_trans h1 (Nat.add_le_add ih h2))
    congr 1; funext t
    rw [List.range_succ, List.any_append]; simp

/-! ## The capacity of a memory -/

/-- `P` parameter settings are enough to know every world, up to `e` wrong answers in each. -/
def Knows (P : Nat) (as : List Nat) (e : Nat) : Prop := ∃ eval : Nat → Nat → Nat, ∀ t, t ∈ worlds as → ∃ θ, θ < P ∧ wrong (eval θ) t ≤ e

/-- Knowing every world, with `e` errors allowed, takes at least `size as / ball as e` settings. -/
theorem Knows.lower {P e : Nat} {as : List Nat} (h : Knows P as e) : size as ≤ P * ball as e := by
  obtain ⟨eval, h⟩ := h
  rw [← length_worlds]
  refine Nat.le_trans (Nat.le_of_eq (Eq.symm ?_)) (recall_count_le as eval P e)
  rw [List.countP_eq_length]
  intro t ht
  obtain ⟨θ, h1, h2⟩ := h t ht
  exact List.any_eq_true.mpr ⟨θ, List.mem_range.mpr h1, decide_eq_true h2⟩

theorem wrong_self (t : List Nat) : wrong (fun q => t.getD q 0) t = 0 := by
  induction t with
  | nil => rfl
  | cons x t ih => simpa [wrong] using ih

/-- **Exact capacity.** All facts can be known without error if and only if there are as many parameter settings as worlds. -/
theorem knows_iff {P : Nat} {as : List Nat} : Knows P as 0 ↔ size as ≤ P := by
  constructor
  · intro h; have := h.lower; rwa [ball_zero, Nat.mul_one] at this
  · intro h
    refine ⟨fun θ q => ((worlds as).getD θ []).getD q 0, fun t ht => ?_⟩
    obtain ⟨θ, h1, h2⟩ := List.mem_iff_getElem.mp ht
    refine ⟨θ, by rw [length_worlds] at h1; omega, ?_⟩
    have h3 : (worlds as).getD θ [] = t := by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h1, h2]; rfl
    show wrong (fun q => ((worlds as).getD θ []).getD q 0) t ≤ 0
    rw [h3, wrong_self]; exact Nat.le_refl _

theorem size_append (as bs : List Nat) : size (as ++ bs) = size as * size bs := by
  induction as with
  | nil => simp [size]
  | cons a as ih => simp only [List.cons_append, size, ih, Nat.mul_assoc]

theorem size_replicate (n a : Nat) : size (List.replicate n a) = a ^ n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.replicate_succ, size, ih, Nat.pow_succ, Nat.mul_comm]

/-- **In bits.** `n` facts of `h` bits each need exactly `n h` bits of parameters: one bit less is not enough, and `n h` are. -/
theorem bits_iff {p n h : Nat} : Knows (2 ^ p) (List.replicate n (2 ^ h)) 0 ↔ n * h ≤ p := by
  rw [knows_iff, size_replicate, ← Nat.pow_mul, Nat.mul_comm h n]
  exact Nat.pow_le_pow_iff_right (by omega)

theorem ball_le (n a e : Nat) : ball (List.replicate n a) e ≤ ((a - 1) * n + 1) ^ e := by
  induction n generalizing e with
  | zero => simp [ball]
  | succ n ih =>
    rw [List.replicate_succ]
    cases e with
    | zero => simpa [ball] using ih 0
    | succ e =>
      have h1 := ih (e + 1)
      have h2 := Nat.mul_le_mul_left (a - 1) (ih e)
      have h3 : ((a - 1) * n + 1) ^ (e + 1) + (a - 1) * ((a - 1) * n + 1) ^ e = ((a - 1) * n + 1) ^ e * ((a - 1) * (n + 1) + 1) := by
        rw [Nat.pow_succ]; grind
      have h4 : ((a - 1) * n + 1) ^ e ≤ ((a - 1) * (n + 1) + 1) ^ e := Nat.pow_le_pow_left (by rw [Nat.mul_succ]; omega) e
      have h5 : ((a - 1) * n + 1) ^ e * ((a - 1) * (n + 1) + 1) ≤ ((a - 1) * (n + 1) + 1) ^ (e + 1) := by
        rw [Nat.pow_succ]; exact Nat.mul_le_mul_right _ h4
      simp only [ball]; omega

/-- **Errors save little.** With `e` wrong answers allowed, `n` facts with `a` answers still need `a^n / ((a-1) n + 1)^e` settings: each tolerated error saves no more
bits than it takes to name one fact and another answer to it. -/
theorem errors_save_little {P n a e : Nat} (h : Knows P (List.replicate n a) e) : a ^ n ≤ P * ((a - 1) * n + 1) ^ e := by
  have h1 := h.lower
  rw [size_replicate] at h1
  exact Nat.le_trans h1 (Nat.mul_le_mul_left _ (ball_le n a e))

/-- Facts with one bit each: every bit of the weights below their number halves the share of worlds that can be known. -/
theorem share_of_worlds (p m : Nat) (eval : Nat → Nat → Nat) :
    2 ^ m * (worlds (List.replicate (p + m) 2)).countP (fun t => (List.range (2 ^ p)).any fun θ => decide (wrong (eval θ) t ≤ 0)) ≤
      (worlds (List.replicate (p + m) 2)).length := by
  have h := recall_count_le (List.replicate (p + m) 2) eval (2 ^ p) 0
  rw [ball_zero, Nat.mul_one] at h
  rw [length_worlds, size_replicate, Nat.pow_add, Nat.mul_comm (2 ^ p)]
  exact Nat.mul_le_mul_left _ h

end MsrTrim
