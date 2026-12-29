-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
-- Written by tools/make_audit.py: the axioms of all 178 theorems.
import CertEdit.Edit
import CertEdit.Field
import CertEdit.Greedy
import CertEdit.Norm
import CertEdit.Sum
import CertEdit.Top1
import MsrProbe.Choice
import MsrProbe.OlmoeOwn
import MsrProbe.OlmoeUse
import MsrProbe.Packed
import MsrProbe.Qwen35Use
import MsrProbe.Qwen4Agent
import MsrProbe.Qwen4Own
import MsrProbe.Qwen4Use
import MsrProbe.Rounded
import MsrProbe.Strip
import MsrProbe.Ties
import MsrTrim.Cert
import MsrTrim.Network
import MsrTrim.Route
import MsrTrim.Worlds

#print axioms CertEdit.tMulVec_span
#print axioms CertEdit.nullspace_invariance
#print axioms CertEdit.edited_eq_on_span
#print axioms CertEdit.orthogonal_of_invariance
#print axioms CertEdit.tMulVec_split
#print axioms CertEdit.coeff_bound
#print axioms CertEdit.perturbation_bound
#print axioms CertEdit.coeff_quantized
#print axioms CertEdit.ofInt_zero
#print axioms CertEdit.ofInt_one
#print axioms CertEdit.ofInt_add
#print axioms CertEdit.ofInt_sub
#print axioms CertEdit.ofInt_neg
#print axioms CertEdit.ofInt_mul
#print axioms CertEdit.ofInt_nonneg
#print axioms CertEdit.ofInt_pos
#print axioms CertEdit.ofInt_le
#print axioms CertEdit.ofInt_lt
#print axioms CertEdit.Near.nonneg
#print axioms CertEdit.Near.zero
#print axioms CertEdit.Near.mono
#print axioms CertEdit.Near.add
#print axioms CertEdit.Near.sub
#print axioms CertEdit.Near.neg
#print axioms CertEdit.Near.mul
#print axioms CertEdit.Near.ofInt_natAbs
#print axioms CertEdit.le_of_mul_le
#print axioms CertEdit.mul_self_nonneg
#print axioms CertEdit.Near.of_sq_le
#print axioms CertEdit.mul_self_le
#print axioms CertEdit.greedy_eq
#print axioms CertEdit.greedy_eq_of_top1
#print axioms CertEdit.cauchy_schwarz
#print axioms CertEdit.NormLe.nonneg
#print axioms CertEdit.NormLe.mono
#print axioms CertEdit.NormLe.congr
#print axioms CertEdit.NormLe.dot_near
#print axioms CertEdit.NormLe.add
#print axioms CertEdit.NormLe.mulVec
#print axioms CertEdit.NormLe.tMulVec
#print axioms CertEdit.NormLe.gram
#print axioms CertEdit.sumTo_congr
#print axioms CertEdit.sumTo_eq_zero
#print axioms CertEdit.sumTo_add
#print axioms CertEdit.sumTo_sub
#print axioms CertEdit.sumTo_mul_left
#print axioms CertEdit.sumTo_mul_right
#print axioms CertEdit.sumTo_comm
#print axioms CertEdit.dot_comm
#print axioms CertEdit.dot_add_right
#print axioms CertEdit.dot_sub_right
#print axioms CertEdit.dot_sub_left
#print axioms CertEdit.dot_smul_right
#print axioms CertEdit.lowRank_apply
#print axioms CertEdit.dot_mulVec
#print axioms CertEdit.sumTo_nonneg
#print axioms CertEdit.sumTo_le
#print axioms CertEdit.sumTo_near
#print axioms CertEdit.dot_self_nonneg
#print axioms CertEdit.frobSq_nonneg
#print axioms CertEdit.logit_eq
#print axioms CertEdit.top1_logit_iff
#print axioms CertEdit.score_drift
#print axioms CertEdit.top1_preserved
#print axioms CertEdit.top1_preserved_pairwise
#print axioms CertEdit.score_patched
#print axioms CertEdit.top1_reduced
#print axioms CertEdit.edited_top1
#print axioms MsrProbe.choice_bound
#print axioms MsrProbe.collateral
#print axioms MsrProbe.byRatio_attains
#print axioms MsrProbe.byRatio_best
#print axioms MsrProbe.taken_append
#print axioms MsrProbe.gain_append
#print axioms MsrProbe.gainOf_eq
#print axioms MsrProbe.gainRow_eq
#print axioms MsrProbe.gainAll_eq
#print axioms MsrProbe.floor_of_gain
#print axioms MsrProbe.OlmoeOwn.all_ok
#print axioms MsrProbe.OlmoeUse.floor_4
#print axioms MsrProbe.OlmoeUse.floor_2
#print axioms MsrProbe.OlmoeUse.total
#print axioms MsrProbe.pow_step
#print axioms MsrProbe.dig_lt
#print axioms MsrProbe.val_lt
#print axioms MsrProbe.dig_val
#print axioms MsrProbe.val_dig
#print axioms MsrProbe.val_congr
#print axioms MsrProbe.val_add
#print axioms MsrProbe.dig_shift
#print axioms MsrProbe.top_bit
#print axioms MsrProbe.clear_of_and
#print axioms MsrProbe.set_of_and
#print axioms MsrProbe.less_of_guard
#print axioms MsrProbe.below_of_add
#print axioms MsrProbe.Qwen35Use.floor_2
#print axioms MsrProbe.Qwen4Agent.all_ok
#print axioms MsrProbe.Qwen4Agent.in_range
#print axioms MsrProbe.Qwen4Own.all_ok
#print axioms MsrProbe.Qwen4Own.in_range
#print axioms MsrProbe.Qwen4Use.floor_4
#print axioms MsrProbe.Qwen4Use.floor_2
#print axioms MsrProbe.Qwen4Use.total
#print axioms MsrProbe.limits_eq
#print axioms MsrProbe.bars_eq
#print axioms MsrProbe.rangeOk_spec
#print axioms MsrProbe.Strip.range_spec
#print axioms MsrProbe.Nearest.mono
#print axioms MsrProbe.Nearest.limit
#print axioms MsrProbe.Strip.Keeps.rounded
#print axioms MsrProbe.nearest_multiple
#print axioms MsrProbe.Text.exact_rounded
#print axioms MsrProbe.tops_eq
#print axioms MsrProbe.ones_eq
#print axioms MsrProbe.pairs_eq
#print axioms MsrProbe.lasts_eq
#print axioms MsrProbe.val_mul
#print axioms MsrProbe.lt_of_shift
#print axioms MsrProbe.dig_high
#print axioms MsrProbe.blockOk_spec
#print axioms MsrProbe.Strip.ok_spec
#print axioms MsrProbe.Strip.excluded
#print axioms MsrProbe.Text.exact
#print axioms MsrProbe.Text.exact_deleted
#print axioms MsrProbe.route_eq_iff
#print axioms MsrProbe.route_renumbered
#print axioms MsrProbe.route_moved_up
#print axioms MsrProbe.differ
#print axioms MsrProbe.Best.unique
#print axioms MsrProbe.countP_set
#print axioms MsrProbe.Best.exchange
#print axioms MsrProbe.every_choice_iff
#print axioms MsrProbe.choice_after_edit
#print axioms MsrProbe.Net.exact
#print axioms MsrProbe.sumTo_div
#print axioms MsrProbe.renormalized
#print axioms MsrProbe.drift
#print axioms MsrTrim.length_fields
#print axioms MsrTrim.cellsOk_spec
#print axioms MsrTrim.le_of_increasing
#print axioms MsrTrim.length_le_countP
#print axioms MsrTrim.le_foldr_max
#print axioms MsrTrim.getD_mem
#print axioms MsrTrim.getD_take
#print axioms MsrTrim.getD_drop
#print axioms MsrTrim.Sheet.excluded
#print axioms MsrTrim.untouched_of_sheets
#print axioms MsrTrim.Moe.run_prefix
#print axioms MsrTrim.Moe.run_eq
#print axioms MsrTrim.Moe.run_deleted
#print axioms MsrTrim.Moe.generation_eq
#print axioms MsrTrim.touched_le
#print axioms MsrTrim.countP_lt
#print axioms MsrTrim.rank_whole
#print axioms MsrTrim.rank_le_whole
#print axioms MsrTrim.no_cut_before
#print axioms MsrTrim.rank_eq
#print axioms MsrTrim.route_eq
#print axioms MsrTrim.route_ne
#print axioms MsrTrim.not_cut_of_mem
#print axioms MsrTrim.le_rank_of_dominators
#print axioms MsrTrim.better_isOrder
#print axioms MsrTrim.ball_zero
#print axioms MsrTrim.ball_mono
#print axioms MsrTrim.countP_or_le
#print axioms MsrTrim.sum_special
#print axioms MsrTrim.length_worlds
#print axioms MsrTrim.count_ball_le
#print axioms MsrTrim.recall_count_le
#print axioms MsrTrim.Knows.lower
#print axioms MsrTrim.wrong_self
#print axioms MsrTrim.knows_iff
#print axioms MsrTrim.size_append
#print axioms MsrTrim.size_replicate
#print axioms MsrTrim.bits_iff
#print axioms MsrTrim.ball_le
#print axioms MsrTrim.errors_save_little
#print axioms MsrTrim.share_of_worlds
