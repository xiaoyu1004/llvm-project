//===-- KGPUSchedV1Bindings.td - K-GPU v1 instruction bindings -*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

let SchedModel = KGPUV1Model in {
// Per-instruction bindings.  Everything not listed here uses WriteKFast.
  def : InstRW<[WriteKNOP], (instrs NOP, RAW)>;
  def : InstRW<[WriteKFast], (instrs COPY)>;
  def : InstRW<[WriteKExit], (instrs EXIT)>;
  def : InstRW<[WriteKBranch], (instrs BRA)>;
  def : InstRW<[WriteKMul], (instrs IMAD_RR, IMAD_UR, IMAD_RU, IMULI)>;
  def : InstRW<[WriteKFP], (instrs FADD_R, FADD_UR, FP_FADD, FP_FMUL,
                                  FP_FFMA, FP_FMNMX, FP_F2BF2, FP_F2I,
                                  FP_I2F)>;
  def : InstRW<[WriteKIP], (instrs ISETP_R, ISETP_UR, ISETPI,
                                  FP_FSETP, FP_FSETP_I)>;
  def : InstRW<[WriteKSFU], (instrs FP_MUFU)>;
  def : InstRW<[WriteKUDP], (instrs ULDC, S2UR, UMOVI, UMOVHI, UIADD3,
                                   UIADDI, ULOP3, ULOPI, UISETP, UISETPI,
                                   VOTEU, UMSK)>;
  def : InstRW<[WriteKUDP, WriteKUDPPred], (instrs VOTEU_R)>;
  def : InstRW<[WriteKUMul], (instrs UIMAD, UIMULI)>;
  def : InstRW<[WriteKR2UR], (instrs R2UR)>;
  def : InstRW<[WriteKLDG32], (instrs LDG, LDG_UR, LDG_SZ)>;
  def : InstRW<[WriteKLDG64], (instrs LDG_W2)>;
  def : InstRW<[WriteKLDG128], (instrs LDG_W4)>;
  def : InstRW<[WriteKSTG32], (instrs STG, STG_UR, STG_SZ)>;
  def : InstRW<[WriteKSTG64], (instrs STG_W2)>;
  def : InstRW<[WriteKSTG128], (instrs STG_W4)>;
  def : InstRW<[WriteKLDS32], (instrs LDS_SZ)>;
  def : InstRW<[WriteKLDS64], (instrs LDS_W2)>;
  def : InstRW<[WriteKLDS128], (instrs LDS_W4)>;
  def : InstRW<[WriteKSTS32], (instrs STS_SZ)>;
  def : InstRW<[WriteKSTS64], (instrs STS_W2)>;
  def : InstRW<[WriteKSTS128], (instrs STS_W4)>;
  def : InstRW<[WriteKSHFL], (instrs SHFL_IDX, SHFL_XOR, SHFL_UP, SHFL_DN)>;
  def : InstRW<[WriteKATOM], (instrs ATOM_RMW)>;
  def : InstRW<[WriteKMEMBAR], (instrs MEMBAR)>;
  def : InstRW<[WriteKBAR], (instrs BAR_SYNC)>;
}
