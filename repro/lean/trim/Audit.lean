-- Copyright (c) 2026 Keven Crick
-- SPDX-License-Identifier: Apache-2.0
-- Written by tools/make_audit.py: the axioms of all 170 theorems.
import CertEdit.Edit
import CertEdit.Field
import CertEdit.Greedy
import CertEdit.Norm
import CertEdit.Sum
import CertEdit.Top1
import MsrTrim.Agent
import MsrTrim.Cert
import MsrTrim.Dense
import MsrTrim.Entangle
import MsrTrim.Margin
import MsrTrim.Mass
import MsrTrim.Network
import MsrTrim.Route
import MsrTrim.Sharp
import MsrTrim.Storage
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
#print axioms MsrTrim.length_of_mem
#print axioms MsrTrim.mem_append_worlds
#print axioms MsrTrim.wrong_congr
#print axioms MsrTrim.wrong_append
#print axioms MsrTrim.if_shift
#print axioms MsrTrim.closed_iff
#print axioms MsrTrim.open_iff
#print axioms MsrTrim.closed_bits
#print axioms MsrTrim.open_bits
#print axioms MsrTrim.separation
#print axioms MsrTrim.eq_of_wrong
#print axioms MsrTrim.wrong_of_eq
#print axioms MsrTrim.executes_iff
#print axioms MsrTrim.conservation
#print axioms MsrTrim.conservation_tight
#print axioms MsrTrim.conservation_bits
#print axioms MsrTrim.countP_flatMap_map
#print axioms MsrTrim.length_parts
#print axioms MsrTrim.count_agrees_le
#print axioms MsrTrim.self_knowledge
#print axioms MsrTrim.binom_mono
#print axioms MsrTrim.two_pow_le_binom
#print axioms MsrTrim.half_costs_all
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
#print axioms MsrTrim.cut_output
#print axioms MsrTrim.cut_score
#print axioms MsrTrim.slice_score
#print axioms MsrTrim.free_iff
#print axioms MsrTrim.signed_top1
#print axioms MsrTrim.signed_of_norm
#print axioms MsrTrim.mulVec_comb
#print axioms MsrTrim.span_obstruction
#print axioms MsrTrim.sumTo_single
#print axioms MsrTrim.span_rigid
#print axioms MsrTrim.entanglement_floor
#print axioms MsrTrim.drift_needed
#print axioms MsrTrim.ahead_in_ball
#print axioms MsrTrim.excluded_in_ball
#print axioms MsrTrim.route_eq_in_ball
#print axioms MsrTrim.NormLe.sum
#print axioms MsrTrim.NormLe.smul
#print axioms MsrTrim.mix_diff
#print axioms MsrTrim.drop_bound
#print axioms MsrTrim.reroute_bound
#print axioms MsrTrim.renormalized_le
#print axioms MsrTrim.small_mass_top1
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
#print axioms MsrTrim.Sharp.route_picks_the_best
#print axioms MsrTrim.Sharp.one_short
#print axioms MsrTrim.Sharp.margin_is_sharp
#print axioms MsrTrim.Sharp.softmax_without_the_cut_expert
#print axioms MsrTrim.Sharp.drop_tight
#print axioms MsrTrim.Sharp.reroute_tight
#print axioms MsrTrim.Sharp.signed_is_stronger
#print axioms MsrTrim.Sharp.floor_tight
#print axioms MsrTrim.Sharp.routing_escapes
#print axioms MsrTrim.Sharp.prefix_is_exact
#print axioms MsrTrim.Sharp.dense_is_rigid
#print axioms MsrTrim.e2m1_values
#print axioms MsrTrim.e4m3_values
#print axioms MsrTrim.block_bits
#print axioms MsrTrim.nvfp4_capacity
#print axioms MsrTrim.nvfp4_agent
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
