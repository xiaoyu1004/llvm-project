//===-- IntrinsicsKGPU.td - KGPU IR intrinsics ----------------*- TableGen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

let TargetPrefix = "kgpu" in {
  def int_kgpu_read_tid_x : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.tid.x">;
  def int_kgpu_read_tid_y : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.tid.y">;
  def int_kgpu_read_tid_z : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.tid.z">;
  def int_kgpu_read_ctaid_x : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.ctaid.x">;
  def int_kgpu_read_ctaid_y : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.ctaid.y">;
  def int_kgpu_read_ctaid_z : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.ctaid.z">;
  def int_kgpu_read_ntid_x : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.ntid.x">;
  def int_kgpu_read_ntid_y : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.ntid.y">;
  def int_kgpu_read_ntid_z : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.ntid.z">;
  def int_kgpu_read_nctaid_x : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.nctaid.x">;
  def int_kgpu_read_nctaid_y : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.nctaid.y">;
  def int_kgpu_read_nctaid_z : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.nctaid.z">;

  def int_kgpu_param_load_i32 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty], [IntrNoMem], "llvm.kgpu.param.load.i32">;

  def int_kgpu_dp4a_s8 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem], "llvm.kgpu.dp4a.s8">;
  def int_kgpu_dp4a_u8s8 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem], "llvm.kgpu.dp4a.u8s8">;
  def int_kgpu_prmt : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem], "llvm.kgpu.prmt">;
  def int_kgpu_barrier : Intrinsic<[], [], [IntrConvergent, IntrHasSideEffects], "llvm.kgpu.barrier">;
  def int_kgpu_syncwarp : Intrinsic<[], [llvm_i32_ty], [IntrConvergent, IntrHasSideEffects], "llvm.kgpu.syncwarp">;
  def int_kgpu_vote_ballot : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent], "llvm.kgpu.vote.ballot">;
  def int_kgpu_vote_any : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent], "llvm.kgpu.vote.any">;
  def int_kgpu_vote_all : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent], "llvm.kgpu.vote.all">;
  def int_kgpu_vote_eq : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent], "llvm.kgpu.vote.eq">;
  def int_kgpu_shfl_i32 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem, IntrConvergent], "llvm.kgpu.shfl.i32">;
  def int_kgpu_read_smid : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.smid">;
  def int_kgpu_read_warpid : Intrinsic<[llvm_i32_ty], [], [IntrNoMem], "llvm.kgpu.read.warpid">;
  def int_kgpu_membar_cta : Intrinsic<[], [], [IntrHasSideEffects], "llvm.kgpu.membar.cta">;
  def int_kgpu_membar_gpu : Intrinsic<[], [], [IntrHasSideEffects], "llvm.kgpu.membar.gpu">;
  def int_kgpu_mufu_f32 : Intrinsic<[llvm_float_ty], [llvm_float_ty, llvm_i32_ty], [IntrNoMem], "llvm.kgpu.mufu.f32">;
  def int_kgpu_f2i_f32 : Intrinsic<[llvm_i32_ty], [llvm_float_ty, llvm_i32_ty, llvm_i32_ty], [IntrNoMem], "llvm.kgpu.f2i.f32">;
  def int_kgpu_i2f_i32 : Intrinsic<[llvm_float_ty], [llvm_i32_ty, llvm_i32_ty], [IntrNoMem], "llvm.kgpu.i2f.i32">;
  def int_kgpu_f2bf16_f32 : Intrinsic<[llvm_i32_ty], [llvm_float_ty], [IntrNoMem], "llvm.kgpu.f2bf16.f32">;
  def int_kgpu_f2bf16x2_f32 : Intrinsic<[llvm_i32_ty], [llvm_float_ty, llvm_float_ty], [IntrNoMem], "llvm.kgpu.f2bf16x2.f32">;
  def int_kgpu_bf16_to_f32 : Intrinsic<[llvm_float_ty], [llvm_i32_ty, llvm_i32_ty], [IntrNoMem], "llvm.kgpu.bf16.to.f32">;
  def int_kgpu_smem_keep : Intrinsic<[], [llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.smem.keep">;
  def int_kgpu_mbar_init : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.mbar.init">;
  def int_kgpu_mbar_arrive : Intrinsic<[], [llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.mbar.arrive">;
  def int_kgpu_mbar_wait : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects, IntrConvergent], "llvm.kgpu.mbar.wait">;
  def int_kgpu_tma_load : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.tma.load">;
  def int_kgpu_tma_store : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.tma.store">;
  def int_kgpu_umma : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.umma">;
  def int_kgpu_setmaxreg : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.setmaxreg">;
  def int_kgpu_tmem_load32 : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.tmem.load32">;
  def int_kgpu_tmem_store32 : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.tmem.store32">;
  def int_kgpu_tmem_load128 : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.tmem.load128">;
  def int_kgpu_tmem_store128 : Intrinsic<[], [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty], [IntrHasSideEffects], "llvm.kgpu.tmem.store128">;
}
