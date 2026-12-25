//===-- BuiltinsKGPU.td - KGPU Builtin function defs ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the KGPU-specific builtin function database.
//
//===----------------------------------------------------------------------===//

include "clang/Basic/BuiltinsBase.td"

class KGPUBuiltin<string prototype> : TargetBuiltin {
  let Spellings = [NAME];
  let Prototype = prototype;
}

let Attributes = [NoThrow, Const] in {
  def __builtin_kgpu_read_tid_x : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_tid_y : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_tid_z : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_ctaid_x : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_ctaid_y : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_ctaid_z : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_ntid_x : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_ntid_y : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_ntid_z : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_nctaid_x : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_nctaid_y : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_nctaid_z : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_smid : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_read_warpid : KGPUBuiltin<"unsigned int()">;
  def __builtin_kgpu_prmt : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_dp4a_s8 : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_dp4a_u8s8 : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_fshl : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_fshr : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
}

let Attributes = [NoThrow] in {
  def __builtin_kgpu_sync_threads : KGPUBuiltin<"void()">;
  def __builtin_kgpu_syncwarp : KGPUBuiltin<"void(unsigned int)">;
  def __builtin_kgpu_vote_ballot : KGPUBuiltin<"unsigned int(unsigned int, int)">;
  def __builtin_kgpu_vote_any : KGPUBuiltin<"int(unsigned int, int)">;
  def __builtin_kgpu_vote_all : KGPUBuiltin<"int(unsigned int, int)">;
  def __builtin_kgpu_vote_eq : KGPUBuiltin<"int(unsigned int, int)">;
  def __builtin_kgpu_shfl_i32 : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, int, unsigned int, unsigned int)">;
  def __builtin_kgpu_shfl_i64 : KGPUBuiltin<"unsigned long long int(unsigned int, unsigned long long int, int, unsigned int, unsigned int)">;
  def __builtin_kgpu_atomic_i32 : KGPUBuiltin<"int(void *, unsigned int, _Constant int, _Constant int, _Constant int)">;
  def __builtin_kgpu_atomic_f32 : KGPUBuiltin<"float(void *, float, _Constant int, _Constant int, _Constant int)">;
  def __builtin_kgpu_membar_gpu : KGPUBuiltin<"void()">;
  def __builtin_kgpu_membar_cta : KGPUBuiltin<"void()">;
  def __builtin_kgpu_ldcg_u32 : KGPUBuiltin<"unsigned int(void const *)">;
  def __builtin_kgpu_stcg_u32 : KGPUBuiltin<"void(void *, unsigned int)">;
  def __builtin_kgpu_stwt_u32 : KGPUBuiltin<"void(void *, unsigned int)">;
  def __builtin_kgpu_mufu : KGPUBuiltin<"float(float, _Constant int)">;
  def __builtin_kgpu_f2i : KGPUBuiltin<"unsigned int(float, _Constant int, _Constant int)">;
  def __builtin_kgpu_i2f : KGPUBuiltin<"float(unsigned int, _Constant int)">;
  def __builtin_kgpu_f2bf16 : KGPUBuiltin<"unsigned int(float)">;
  def __builtin_kgpu_bf16_to_f32 : KGPUBuiltin<"float(unsigned int, _Constant int)">;
  def __builtin_kgpu_f2bf16_pair : KGPUBuiltin<"unsigned int(float, float)">;
  def __builtin_kgpu_smem_keep : KGPUBuiltin<"void(void const *)">;
  def __builtin_kgpu_mbar_init : KGPUBuiltin<"void(unsigned int, unsigned int)">;
  def __builtin_kgpu_mbar_arrive : KGPUBuiltin<"void(unsigned int)">;
  def __builtin_kgpu_mbar_wait : KGPUBuiltin<"void(unsigned int, unsigned int)">;
  def __builtin_kgpu_tma_load : KGPUBuiltin<"void(unsigned int, void const *, unsigned int, unsigned int)">;
  def __builtin_kgpu_tma_store : KGPUBuiltin<"void(unsigned int, void *, unsigned int, unsigned int)">;
  def __builtin_kgpu_umma : KGPUBuiltin<"void(unsigned int, unsigned int, unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_setmaxreg : KGPUBuiltin<"void(unsigned int, unsigned int)">;
  def __builtin_kgpu_tmem_load32 : KGPUBuiltin<"unsigned int(unsigned int, unsigned int)">;
  def __builtin_kgpu_tmem_store32 : KGPUBuiltin<"void(unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_tmem_load128 : KGPUBuiltin<"void(unsigned int *, unsigned int, unsigned int)">;
  def __builtin_kgpu_tmem_store128 : KGPUBuiltin<"void(unsigned int const *, unsigned int, unsigned int)">;
}
