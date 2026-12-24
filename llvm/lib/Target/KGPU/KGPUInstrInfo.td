//===- KGPUInstrInfo.td - K-GPU Instruction Definitions ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Minimal C05 instruction set for K-ISA v1. Opcode numbers, formats and
// payload bit positions follow sw/compiler/isa_encoding.py and doc/01.
// Every instruction carries two trailing operands (guard predicate and guard
// inversion) that map to the common control header Pred field.
//
//===----------------------------------------------------------------------===//

include "KGPUInstrFormats.td"

// NOP (opcode 0x00), I24 format with Dst = RZ.
def NOP : KGPUI24Format<(outs), (ins PRED:$guard, i32imm:$guardinv), "nop", 0x00> {
  let Dst = 127;
  let SchedRW = [KGPUWriteNOP];
}

// EXIT (opcode 0x34), I24 format with zero payload.
def EXIT : KGPUI24Format<(outs), (ins PRED:$guard, i32imm:$guardinv), "exit", 0x34> {
  let Dst = 0;
  let isTerminator = 1;
  let isReturn = 1;
}

// ULDC (opcode 0x29), I16: URd <- const[URa + uimm10].
def ULDC : KGPUI16Format<(outs UR32:$dst), (ins UR32:$base, i32imm:$offset, PRED:$guard, i32imm:$guardinv), "uldc", 0x29>;

// S2R (opcode 0x21), I16: Rd <- SR[sr_id].
def S2R : KGPUI16Format<(outs GPR32:$dst), (ins i32imm:$sr, PRED:$guard, i32imm:$guardinv), "s2r", 0x21>;
// S2UR (opcode 0x2B), I16: URd <- SR[sr_id].
def S2UR : KGPUI16Format<(outs UR32:$dst), (ins i32imm:$sr, PRED:$guard, i32imm:$guardinv), "s2ur", 0x2B>;

// UR2R (opcode 0x20), I16: Rd <- URs broadcast.
def UR2R : KGPUI16Format<(outs GPR32:$dst), (ins UR32:$src, PRED:$guard, i32imm:$guardinv), "ur2r", 0x20>;
// R2UR (opcode 0x2C), I16: URd <- first active lane of Ra.
def R2UR : KGPUI16Format<(outs UR32:$dst), (ins GPR32:$src, PRED:$guard, i32imm:$guardinv), "r2ur", 0x2C>;

// MOV.I (opcode 0x1E), I24: Rd <- sign/zero extended imm24.
def MOVI : KGPUI24Format<(outs GPR32:$dst), (ins i32imm:$imm, PRED:$guard, i32imm:$guardinv), "mov.i", 0x1E>;
def MOVIU : KGPUI24Format<(outs GPR32:$dst), (ins i32imm:$imm, PRED:$guard, i32imm:$guardinv), "mov.i.u", 0x1E>;

// IADD3 (opcode 0x0E), R: Rd = Ra + Rb + Rc/URc.
def IADD3_R : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, GPR32:$rc, PRED:$guard, i32imm:$guardinv), "iadd3", 0x0E>;
def IADD3_UR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, UR32:$rc, PRED:$guard, i32imm:$guardinv), "iadd3", 0x0E>;
// UIADD3 (opcode 0x23), R: URd = URa + URb + URc.
def UIADD3 : KGPURFormat<(outs UR32:$dst), (ins UR32:$ra, UR32:$rb, UR32:$rc, PRED:$guard, i32imm:$guardinv), "uiadd3", 0x23>;

// UIMAD (opcode 0x25), R: URd = URa * URb + URc.
def UIMAD : KGPURFormat<(outs UR32:$dst), (ins UR32:$ra, UR32:$rb, UR32:$rc, PRED:$guard, i32imm:$guardinv), "uimad", 0x25>;

// SHF.I (opcode 0x15), I16: Rd = Ra shift mode by uimm5.
def SHFI : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$ra, i32imm:$shift, i32imm:$mode, PRED:$guard, i32imm:$guardinv), "shf.i", 0x15>;

// ISETP (opcode 0x1B), R: Pd = compare(Ra, Rb/URb) combined with Ps.
def ISETP_R : KGPURFormat<(outs PRED:$dst), (ins GPR32:$ra, GPR32:$rb, PRED:$psrc, i32imm:$cmp, i32imm:$uns, PRED:$guard, i32imm:$guardinv), "isetp", 0x1B>;
def ISETP_UR : KGPURFormat<(outs PRED:$dst), (ins GPR32:$ra, UR32:$rb, PRED:$psrc, i32imm:$cmp, i32imm:$uns, PRED:$guard, i32imm:$guardinv), "isetp", 0x1B>;

// FADD (opcode 0x02), R: Rd = Ra + Rb/URb.
def FADD_R : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, PRED:$guard, i32imm:$guardinv), "fadd", 0x02>;
def FADD_UR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, UR32:$rb, PRED:$guard, i32imm:$guardinv), "fadd", 0x02>;

// LDG (opcode 0x35), I16: Rd = global32[Ra + simm16].
def LDG : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$base, i32imm:$offset, PRED:$guard, i32imm:$guardinv), "ldg.32", 0x35>;
// LDG.UR (opcode 0x36), R: Rd = global32[URa + Rb + simm7*4].
def LDG_UR : KGPURFormat<(outs GPR32:$dst), (ins UR32:$base, GPR32:$index, i32imm:$offset, PRED:$guard, i32imm:$guardinv), "ldg.ur.32", 0x36>;
// STG (opcode 0x37), I16: global32[Ra + simm16] = SrcD.
def STG : KGPUI16Format<(outs), (ins GPR32:$data, GPR32:$base, i32imm:$offset, PRED:$guard, i32imm:$guardinv), "stg.32", 0x37>;
// STG.UR (opcode 0x38), R: global32[URa + Rb + simm7*4] = SrcD.
def STG_UR : KGPURFormat<(outs), (ins GPR32:$data, UR32:$base, GPR32:$index, i32imm:$offset, PRED:$guard, i32imm:$guardinv), "stg.ur.32", 0x38>;
