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
  def __builtin_kgpu_prmt : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_dp4a_s8 : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_dp4a_u8s8 : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_fshl : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
  def __builtin_kgpu_fshr : KGPUBuiltin<"unsigned int(unsigned int, unsigned int, unsigned int)">;
}
