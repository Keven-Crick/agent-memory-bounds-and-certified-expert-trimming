-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
import MsrTrim.Worlds

/-!
# What an agent has to store, with and without a look-up tool

An agent has skills and facts. A skill is a choice, for example which tool serves which kind of request; it has to be in the weights. A fact can be in
the weights or be looked up. All minima below are exact, for any architecture:

* without a tool the agent needs `size skills * size facts` parameter settings (`closed_iff`);
* with a tool it needs `size skills`, for all collections of facts of all sizes at once (`open_iff`), and the depth of a plan costs nothing (`executes_iff`);
* in between, settings of the weights times possible transcripts of the tool is at least the number of worlds, and every split is possible
  (`conservation`, `conservation_tight`);
* an agent that keeps a part of the facts and knows which part pays for that knowledge, too (`self_knowledge`).
-/

namespace MsrTrim

/-! ## Tables one after the other -/

theorem length_of_mem {as t : List Nat} (h : t ∈ worlds as) : t.length = as.length := by
  induction as generalizing t with
  | nil => simp only [worlds, List.mem_singleton] at h; subst h; rfl
  | cons a as ih =>
    simp only [worlds, List.mem_flatMap, List.mem_map] at h
    obtain ⟨x, _, s, hs, rfl⟩ := h
    simp [ih hs]

theorem mem_append_worlds {as bs t : List Nat} : t ∈ worlds (as ++ bs) ↔ ∃ r s, r ∈ worlds as ∧ s ∈ worlds bs ∧ t = r ++ s := by
  induction as generalizing t with
  | nil => simp [worlds]
  | cons a as ih =>
    simp only [List.cons_append, worlds, List.mem_flatMap, List.mem_map]
    constructor
    · rintro ⟨x, hx, u, hu, rfl⟩
      obtain ⟨r, s, hr, hs, rfl⟩ := ih.mp hu
      exact ⟨x :: r, s, ⟨x, hx, r, hr, rfl⟩, hs, rfl⟩
    · rintro ⟨r', s, ⟨x, hx, r, hr, rfl⟩, hs, rfl⟩
      exact ⟨x, hx, r ++ s, ih.mpr ⟨r, s, hr, hs, rfl⟩, rfl⟩

theorem wrong_congr {g g' : Nat → Nat} {t : List Nat} (h : ∀ q, q < t.length → g q = g' q) : wrong g t = wrong g' t := by
  induction t generalizing g g' with
  | nil => rfl
  | cons x t ih =>
    simp only [wrong]
    rw [h 0 (by simp), ih fun q hq => h (q + 1) (by simpa using hq)]

theorem wrong_append (g : Nat → Nat) (r s : List Nat) : wrong g (r ++ s) = wrong g r + wrong (fun q => g (q + r.length)) s := by
  induction r generalizing g with
  | nil => simp [wrong]
  | cons x r ih =>
    simp only [List.cons_append, wrong, ih, List.length_cons, Nat.add_assoc]

theorem if_shift {α : Type} (f g : Nat → α) (n q : Nat) : (if q + n < n then f (q + n) else g (q + n - n)) = g q := by
  rw [ite_eq_right (by omega), Nat.add_sub_cancel]

/-! ## Two kinds of agent -/

/-- What an agent is asked: a choice that is a skill, or a fact. -/
inductive Ask where
  | skill (i : Nat)
  | fact (q : Nat)

/-- All skills and all facts are in the weights: for every world there is a setting of the weights that gives every right answer. -/
def ClosedBook (P : Nat) (skills facts : List Nat) : Prop :=
  ∃ act : Nat → Ask → Nat, ∀ r, r ∈ worlds skills → ∀ t, t ∈ worlds facts →
    ∃ θ, θ < P ∧ wrong (fun i => act θ (.skill i)) r = 0 ∧ wrong (fun q => act θ (.fact q)) t = 0

/-- The agent can ask a tool that knows the facts. Its weights depend on the skills alone: one setting serves every collection of facts, however large. -/
def OpenBook (P : Nat) (skills : List Nat) : Prop :=
  ∃ act : Nat → (Nat → Nat) → Ask → Nat, ∀ r, r ∈ worlds skills → ∃ θ, θ < P ∧ ∀ facts t : List Nat, t ∈ worlds facts →
    wrong (fun i => act θ (fun q => t.getD q 0) (.skill i)) r = 0 ∧ wrong (fun q => act θ (fun q => t.getD q 0) (.fact q)) t = 0

/-- **Without a tool** the weights carry the skills and all facts. -/
theorem closed_iff {P : Nat} {skills facts : List Nat} : ClosedBook P skills facts ↔ size skills * size facts ≤ P := by
  rw [← size_append, ← knows_iff]
  constructor
  · rintro ⟨act, h⟩
    refine ⟨fun θ q => if q < skills.length then act θ (.skill q) else act θ (.fact (q - skills.length)), fun u hu => ?_⟩
    obtain ⟨r, t, hr, ht, rfl⟩ := mem_append_worlds.mp hu
    obtain ⟨θ, h1, h2, h3⟩ := h r hr t ht
    refine ⟨θ, h1, Nat.le_of_eq ?_⟩
    rw [wrong_append, length_of_mem hr]
    rw [wrong_congr (g' := fun i => act θ (.skill i)) fun q hq => by rw [length_of_mem hr] at hq; exact ite_eq_left hq, h2]
    rw [wrong_congr (g' := fun q => act θ (.fact q)) fun q _ => if_shift (fun q => act θ (.skill q)) (fun q => act θ (.fact q)) _ q, h3]
  · rintro ⟨eval, h⟩
    refine ⟨fun θ a => match a with | .skill i => eval θ i | .fact q => eval θ (q + skills.length), fun r hr t ht => ?_⟩
    obtain ⟨θ, h1, h2⟩ := h (r ++ t) (mem_append_worlds.mpr ⟨r, t, hr, ht, rfl⟩)
    rw [wrong_append, length_of_mem hr] at h2
    exact ⟨θ, h1, by show wrong (eval θ) r = 0; omega, by show wrong (fun q => eval θ (q + skills.length)) t = 0; omega⟩

/-- **With a tool** the weights carry the skills. The number of facts does not appear. -/
theorem open_iff {P : Nat} {skills : List Nat} : OpenBook P skills ↔ size skills ≤ P := by
  rw [← knows_iff]
  constructor
  · rintro ⟨act, h⟩
    refine ⟨fun θ i => act θ (fun q => ([] : List Nat).getD q 0) (.skill i), fun r hr => ?_⟩
    obtain ⟨θ, h1, h2⟩ := h r hr
    exact ⟨θ, h1, Nat.le_of_eq (h2 [] [] (by simp [worlds])).1⟩
  · rintro ⟨eval, h⟩
    refine ⟨fun θ look a => match a with | .skill i => eval θ i | .fact q => look q, fun r hr => ?_⟩
    obtain ⟨θ, h1, h2⟩ := h r hr
    exact ⟨θ, h1, fun _ t _ => ⟨Nat.le_zero.mp h2, wrong_self t⟩⟩

/-- In bits: `i` kinds of request, `2^k` tools, `n` facts of `h` bits. -/
theorem closed_bits {p i k n h : Nat} : ClosedBook (2 ^ p) (List.replicate i (2 ^ k)) (List.replicate n (2 ^ h)) ↔ i * k + n * h ≤ p := by
  rw [closed_iff, size_replicate, size_replicate, ← Nat.pow_mul, ← Nat.pow_mul, ← Nat.pow_add, Nat.mul_comm k, Nat.mul_comm h]
  exact Nat.pow_le_pow_iff_right (by omega)

theorem open_bits {p i k : Nat} : OpenBook (2 ^ p) (List.replicate i (2 ^ k)) ↔ i * k ≤ p := by
  rw [open_iff, size_replicate, ← Nat.pow_mul, Nat.mul_comm k]
  exact Nat.pow_le_pow_iff_right (by omega)

/-- **Separation.** Weights that are just large enough for the skills serve every world with the tool. Without it, no finite number of bits is
enough for all collections of facts: one-bit facts already defeat `p` bits as soon as there are more than `p` of them. -/
theorem separation (i k p : Nat) (h : i * k ≤ p) :
    OpenBook (2 ^ p) (List.replicate i (2 ^ k)) ∧ ∀ n, p < n → ¬ ClosedBook (2 ^ p) (List.replicate i (2 ^ k)) (List.replicate n (2 ^ 1)) :=
  ⟨open_bits.mpr h, fun n hn hc => by have := closed_bits.mp hc; omega⟩

/-! ## Plans -/

/-- Tools as the world implements them: any functions of texts. The agent does not know them. -/
abbrev Tools := Nat → List Nat → List Nat

/-- A plan is a list of kinds of request. For each of them the agent chooses a tool and hands it what the tool before has returned. -/
def execute (choice : Nat → Nat) (tools : Tools) : List Nat → List Nat → List Nat
  | [], x => x
  | i :: plan, x => execute choice tools plan (tools (choice i) x)

/-- `P` settings are enough to carry out every plan, of any length, on every text, whatever the tools do, for every assignment of `T` tools to
`I` kinds of request. -/
def Executes (P I T : Nat) : Prop :=
  ∃ choice : Nat → Nat → Nat, ∀ r, r ∈ worlds (List.replicate I T) → ∃ θ, θ < P ∧
    ∀ (tools : Tools) (plan x : List Nat), (∀ i, i ∈ plan → i < I) → execute (choice θ) tools plan x = execute (fun i => r.getD i 0) tools plan x

theorem eq_of_wrong {g : Nat → Nat} {t : List Nat} (h : wrong g t = 0) {i : Nat} (hi : i < t.length) : g i = t.getD i 0 := by
  induction t generalizing g i with
  | nil => simp at hi
  | cons x t ih =>
    simp only [wrong] at h
    cases i with
    | zero => by_cases h1 : g 0 = x <;> simp_all
    | succ i => simpa using ih (g := fun q => g (q + 1)) (by omega) (by simpa using hi)

theorem wrong_of_eq {g : Nat → Nat} {t : List Nat} (h : ∀ i, i < t.length → g i = t.getD i 0) : wrong g t = 0 := by
  rw [wrong_congr h]; exact wrong_self t

/-- **Depth is free.** The weights have to hold the assignment of tools and nothing else, however long the plans are. -/
theorem executes_iff {P I T : Nat} : Executes P I T ↔ T ^ I ≤ P := by
  rw [← size_replicate, ← knows_iff]
  constructor
  · rintro ⟨choice, h⟩
    refine ⟨choice, fun r hr => ?_⟩
    obtain ⟨θ, h1, h2⟩ := h r hr
    refine ⟨θ, h1, Nat.le_of_eq (wrong_of_eq fun i hi => ?_)⟩
    -- tools that return their own number reveal the choice
    have h3 := h2 (fun n _ => [n]) [i] [] (by intro j hj; rw [length_of_mem hr, List.length_replicate] at hi; simp at hj; omega)
    simpa [execute] using h3
  · rintro ⟨eval, h⟩
    refine ⟨eval, fun r hr => ?_⟩
    obtain ⟨θ, h1, h2⟩ := h r hr
    refine ⟨θ, h1, fun tools plan => ?_⟩
    induction plan with
    | nil => intro x _; rfl
    | cons i plan ih =>
      intro x hp
      have hi : i < r.length := by rw [length_of_mem hr, List.length_replicate]; exact hp i (by simp)
      simp only [execute]
      rw [eq_of_wrong (Nat.le_zero.mp h2) hi]
      exact ih _ fun j hj => hp j (by simp [hj])

/-! ## Between the two -/

/-- **Conservation.** Let `weights t` be the setting that the agent has in world `t` and `transcript t` everything that its tools ever return to it
there. If the two together answer all questions, their possible values multiply to at least the number of worlds: bits that are not in the weights
have to come in through the tool. -/
theorem conservation {as : List Nat} {P Q : Nat} (weights transcript : List Nat → Nat) (read : Nat → Nat → Nat → Nat)
    (h : ∀ t, t ∈ worlds as → weights t < P ∧ transcript t < Q ∧ wrong (read (weights t) (transcript t)) t = 0) : size as ≤ P * Q := by
  rw [← knows_iff]
  refine ⟨fun θ => read (θ / Q) (θ % Q), fun t ht => ?_⟩
  obtain ⟨h1, h2, h3⟩ := h t ht
  refine ⟨Q * weights t + transcript t, ?_, ?_⟩
  · have := Nat.mul_le_mul_left Q (Nat.succ_le_of_lt h1)
    rw [Nat.mul_succ] at this; rw [Nat.mul_comm P]; omega
  · show wrong (read ((Q * weights t + transcript t) / Q) ((Q * weights t + transcript t) % Q)) t ≤ 0
    rw [Nat.mul_add_div (by omega), Nat.mul_add_mod, Nat.div_eq_of_lt h2, Nat.mod_eq_of_lt h2, Nat.add_zero, h3]; exact Nat.le_refl _

/-- Every split is possible: the facts `as` in the weights, the facts `bs` through the tool. -/
theorem conservation_tight (as bs : List Nat) : ∃ (weights transcript : List Nat → Nat) (read : Nat → Nat → Nat → Nat),
    ∀ t, t ∈ worlds (as ++ bs) → weights t < size as ∧ transcript t < size bs ∧ wrong (read (weights t) (transcript t)) t = 0 := by
  obtain ⟨e1, h1⟩ := (knows_iff (P := size as) (as := as)).mpr (Nat.le_refl _)
  obtain ⟨e2, h2⟩ := (knows_iff (P := size bs) (as := bs)).mpr (Nat.le_refl _)
  have k1 : ∀ r, ∃ θ, r ∈ worlds as → θ < size as ∧ wrong (e1 θ) r ≤ 0 := fun r => by
    by_cases hr : r ∈ worlds as
    · obtain ⟨θ, h⟩ := h1 r hr; exact ⟨θ, fun _ => h⟩
    · exact ⟨0, fun h => absurd h hr⟩
  have k2 : ∀ r, ∃ θ, r ∈ worlds bs → θ < size bs ∧ wrong (e2 θ) r ≤ 0 := fun r => by
    by_cases hr : r ∈ worlds bs
    · obtain ⟨θ, h⟩ := h2 r hr; exact ⟨θ, fun _ => h⟩
    · exact ⟨0, fun h => absurd h hr⟩
  refine ⟨fun t => Classical.choose (k1 (t.take as.length)), fun t => Classical.choose (k2 (t.drop as.length)),
    fun θ s q => if q < as.length then e1 θ q else e2 s (q - as.length), fun t ht => ?_⟩
  obtain ⟨r, s, hr, hs, rfl⟩ := mem_append_worlds.mp ht
  have hl := length_of_mem hr
  have e3 : (r ++ s).take as.length = r := by rw [← hl, List.take_left]
  have e4 : (r ++ s).drop as.length = s := by rw [← hl, List.drop_left]
  simp only [e3, e4]
  obtain ⟨a1, a2⟩ := Classical.choose_spec (k1 r) hr
  obtain ⟨b1, b2⟩ := Classical.choose_spec (k2 s) hs
  refine ⟨a1, b1, ?_⟩
  have a3 : wrong (fun q => if q < as.length then e1 (Classical.choose (k1 r)) q else e2 (Classical.choose (k2 s)) (q - as.length)) r = 0 := by
    rw [wrong_congr (g' := e1 (Classical.choose (k1 r))) fun q hq => by rw [hl] at hq; exact ite_eq_left hq]; omega
  have b3 : wrong (fun q => if q + as.length < as.length then e1 (Classical.choose (k1 r)) (q + as.length)
      else e2 (Classical.choose (k2 s)) (q + as.length - as.length)) s = 0 := by
    rw [wrong_congr (g' := e2 (Classical.choose (k2 s))) fun q _ => if_shift _ _ _ q]; omega
  rw [wrong_append, hl]
  exact Nat.add_eq_zero_iff.mpr ⟨a3, b3⟩

/-- In bits: weights and retrieval together carry at least all `n` facts of `h` bits. -/
theorem conservation_bits {n h p s : Nat} (weights transcript : List Nat → Nat) (read : Nat → Nat → Nat → Nat)
    (H : ∀ t, t ∈ worlds (List.replicate n (2 ^ h)) → weights t < 2 ^ p ∧ transcript t < 2 ^ s ∧ wrong (read (weights t) (transcript t)) t = 0) : n * h ≤ p + s := by
  have h1 := conservation weights transcript read H
  rw [size_replicate, ← Nat.pow_mul, ← Nat.pow_add, Nat.mul_comm h] at h1
  exact (Nat.pow_le_pow_iff_right (by omega)).mp h1

/-! ## Knowing what one knows -/

/-- Memories that hold `m` of `n` facts with `a` possible answers and know which ones: `none` stands for a fact that has to be looked up. -/
def parts (a : Nat) : Nat → Nat → List (List (Option Nat))
  | 0, 0 => [[]]
  | 0, _ + 1 => []
  | n + 1, 0 => (parts a n 0).map (none :: ·)
  | n + 1, m + 1 => (parts a n (m + 1)).map (none :: ·) ++ (List.range a).flatMap fun x => (parts a n m).map (some x :: ·)

/-- The number of ways to choose `m` of `n` facts. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, m + 1 => binom n m + binom n (m + 1)

/-- The answers of a model, `none` meaning that it calls the tool, are the ones of this memory. -/
def agrees (g : Nat → Option Nat) : List (Option Nat) → Bool
  | [] => true
  | x :: t => decide (g 0 = x) && agrees (fun q => g (q + 1)) t

theorem countP_flatMap_map {β : Type} (p : β → Bool) (l : List Nat) (r : List β) (f : Nat → β → β) :
    (l.flatMap fun x => r.map (f x)).countP p = (l.map fun x => r.countP fun t => p (f x t)).sum := by
  induction l with
  | nil => simp
  | cons x l ih => rw [List.flatMap_cons, List.countP_append, ih, List.countP_map, List.map_cons, List.sum_cons]; rfl

theorem length_parts (a n m : Nat) : (parts a n m).length = binom n m * a ^ m := by
  induction n generalizing m with
  | zero => cases m <;> simp [parts, binom]
  | succ n ih =>
    cases m with
    | zero => simp [parts, binom, ih]
    | succ m =>
      have h : ∀ l : List Nat, (l.flatMap fun x => (parts a n m).map (some x :: ·)).length = l.length * (binom n m * a ^ m) := by
        intro l
        induction l with
        | nil => simp
        | cons x l ihl => rw [List.flatMap_cons, List.length_append, ihl, List.length_map, ih, List.length_cons, Nat.succ_mul, Nat.add_comm]
      simp only [parts, binom, List.length_append, List.length_map, ih, h, List.length_range]
      rw [Nat.pow_succ]; grind

/-- One model is right for one memory at most. -/
theorem count_agrees_le (a n m : Nat) (g : Nat → Option Nat) : (parts a n m).countP (agrees g) ≤ 1 := by
  induction n generalizing m g with
  | zero => cases m <;> simp [parts, agrees]
  | succ n ih =>
    have hnone : ∀ l : List (List (Option Nat)), (l.map (none :: ·)).countP (agrees g) = l.countP fun t => decide (g 0 = none) && agrees (fun q => g (q + 1)) t := by
      intro l; rw [List.countP_map]; rfl
    have hle : ∀ (b : Bool) (l : List (List (Option Nat))), (l.countP fun t => b && agrees (fun q => g (q + 1)) t) ≤ l.countP (agrees fun q => g (q + 1)) := by
      intro b l; exact List.countP_mono_left fun t _ h => (Bool.and_eq_true _ _ ▸ h).2
    cases m with
    | zero => show ((parts a n 0).map (none :: ·)).countP _ ≤ 1; rw [hnone]; exact Nat.le_trans (hle _ _) (ih _ _)
    | succ m =>
      show ((parts a n (m + 1)).map (none :: ·) ++ (List.range a).flatMap fun x => (parts a n m).map (some x :: ·)).countP _ ≤ 1
      rw [List.countP_append, hnone, countP_flatMap_map (agrees g) (List.range a) (parts a n m) fun x t => some x :: t]
      cases hg : g 0 with
      | none =>
        have h1 : ((List.range a).map fun x => (parts a n m).countP fun t => agrees g (some x :: t)).sum ≤ 0 + (a - 1) * 0 :=
          sum_special 0 0 0 (Nat.le_refl _) _ (by simp [agrees, hg]) (fun x _ => by simp [agrees, hg]) a
        have h2 := Nat.le_trans (hle true (parts a n (m + 1))) (ih _ _)
        simp only [decide_true] at h2 ⊢; omega
      | some c =>
        have h1 : ((List.range a).map fun x => (parts a n m).countP fun t => agrees g (some x :: t)).sum ≤ 1 + (a - 1) * 0 := by
          refine sum_special c 1 0 (by omega) _ ?_ (fun x hx => ?_) a
          · refine Nat.le_trans (List.countP_mono_left fun t _ h => ?_) (ih m fun q => g (q + 1))
            simp only [agrees, Bool.and_eq_true] at h; exact h.2
          · rw [Nat.le_zero, List.countP_eq_zero]; intro t _ h
            simp only [agrees, hg, Bool.and_eq_true, decide_eq_true_eq, Option.some.injEq] at h; exact hx h.1.symm
        have h2 : ((parts a n (m + 1)).countP fun t => decide (some c = none) && agrees (fun q => g (q + 1)) t) = 0 := by
          rw [List.countP_eq_zero]; intro t _; simp
        omega

/-- **Knowing what one knows.** An agent that has `m` of `n` facts in its weights, answers these and calls the tool for exactly the others
needs a setting for every choice of the `m` facts, times their answers. -/
theorem self_knowledge {P a n m : Nat} (eval : Nat → Nat → Option Nat) (h : ∀ t, t ∈ parts a n m → ∃ θ, θ < P ∧ agrees (eval θ) t = true) :
    binom n m * a ^ m ≤ P := by
  rw [← length_parts]
  have key : ∀ P, (parts a n m).countP (fun t => (List.range P).any fun θ => agrees (eval θ) t) ≤ P := by
    intro P
    induction P with
    | zero => simp
    | succ P ih =>
      have h1 := countP_or_le (fun t => (List.range P).any fun θ => agrees (eval θ) t) (agrees (eval P)) (parts a n m)
      have h2 := count_agrees_le a n m (eval P)
      refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_trans h1 (Nat.add_le_add ih h2))
      congr 1; funext t; rw [List.range_succ, List.any_append]; simp
  refine Nat.le_trans (Nat.le_of_eq (Eq.symm ?_)) (key P)
  rw [List.countP_eq_length]
  intro t ht
  obtain ⟨θ, h1, h2⟩ := h t ht
  exact List.any_eq_true.mpr ⟨θ, List.mem_range.mpr h1, h2⟩

theorem binom_mono (n m : Nat) : binom n m ≤ binom (n + 1) m := by
  cases m with
  | zero => simp [binom]
  | succ m => simp only [binom]; omega

theorem two_pow_le_binom (m : Nat) : 2 ^ m ≤ binom (2 * m) m := by
  induction m with
  | zero => simp [binom]
  | succ m ih =>
    have h1 : binom (2 * m) m ≤ binom (2 * m + 1) (m + 1) := by simp only [binom]; omega
    have h2 := binom_mono (2 * m) m
    show 2 ^ (m + 1) ≤ binom (2 * m + 1) m + binom (2 * m + 1) (m + 1)
    rw [Nat.pow_succ]; omega

/-- **A half-trimmed memory pays twice.** To keep half of `2 m` one-bit facts and to know which ones takes at least `2 m` bits, as many as
keeping all of them. Looking up everything takes none. -/
theorem half_costs_all {p m : Nat} (eval : Nat → Nat → Option Nat) (h : ∀ t, t ∈ parts 2 (2 * m) m → ∃ θ, θ < 2 ^ p ∧ agrees (eval θ) t = true) : 2 * m ≤ p := by
  have h1 := self_knowledge eval h
  have h2 := Nat.mul_le_mul_right (2 ^ m) (two_pow_le_binom m)
  rw [← Nat.pow_add] at h2
  have h3 := (Nat.pow_le_pow_iff_right (a := 2) (by omega)).mp (Nat.le_trans h2 h1)
  omega

end MsrTrim
