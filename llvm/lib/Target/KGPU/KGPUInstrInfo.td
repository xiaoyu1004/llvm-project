//===- KGPUInstrInfo.td - K-GPU Instruction Definitions ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// C07 instruction set for K-ISA v1. Opcode numbers, formats and payload bit
// positions follow sw/compiler/isa_encoding.py and doc/01. Every instruction
// carries two trailing operands (guard predicate and guard inversion) that map
// to the common control header Pred field.
//
//===----------------------------------------------------------------------===//

include "KGPUInstrFormats.td"

// NOP (opcode 0x00), I24 format with Dst = RZ.
def NOP : KGPUI24Format<(outs), (ins PRED:$guard, i32imm:$guardinv), "nop", 0x00> {
  let Dst = 127;
  let SchedRW = [WriteKNOP];
}

// EXIT (opcode 0x34), I24 format with zero payload.
def EXIT : KGPUI24Format<(outs), (ins PRED:$guard, i32imm:$guardinv), "exit", 0x34> {
  let Dst = 0;
  let isTerminator = 1;
  let isReturn = 1;
}

// ULDC (opcode 0x29), I16: URd <- const[URa + uimm10].
def ULDC : KGPUI16Format<(outs UR32:$dst), (ins UR32:$base, i32imm:$offset, UPRED:$guard, i32imm:$guardinv), "uldc", 0x29>;

// S2R (opcode 0x21), I16: Rd <- SR[sr_id].
def S2R : KGPUI16Format<(outs GPR32:$dst), (ins i32imm:$sr, PRED:$guard, i32imm:$guardinv), "s2r", 0x21>;
// S2UR (opcode 0x2B), I16: URd <- SR[sr_id].
def S2UR : KGPUI16Format<(outs UR32:$dst), (ins i32imm:$sr, UPRED:$guard, i32imm:$guardinv), "s2ur", 0x2B>;

// UR2R (opcode 0x20), I16: Rd <- URs broadcast.
def UR2R : KGPUI16Format<(outs GPR32:$dst), (ins UR32:$src, PRED:$guard, i32imm:$guardinv), "ur2r", 0x20>;
// R2UR (opcode 0x2C), I16: URd <- first active lane of Ra.
def R2UR : KGPUI16Format<(outs UR32:$dst), (ins GPR32:$src, UPRED:$guard, i32imm:$guardinv), "r2ur", 0x2C>;

// MOV.I (opcode 0x1E), I24: Rd <- sign/zero extended imm24.
def MOVI : KGPUI24Format<(outs GPR32:$dst), (ins i32imm:$imm, PRED:$guard, i32imm:$guardinv), "mov.i", 0x1E>;
def MOVIU : KGPUI24Format<(outs GPR32:$dst), (ins i32imm:$imm, PRED:$guard, i32imm:$guardinv), "mov.i.u", 0x1E>;

// UMOV.I (opcode 0x2A), I24: URd <- sign/zero extended imm24 or high half update.
def UMOVI : KGPUI24Format<(outs UR32:$dst), (ins i32imm:$imm, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "umov.i", 0x2A>;
def UMOVHI : KGPUI24Format<(outs UR32:$dst), (ins UR32:$old, i32imm:$imm, UPRED:$guard, i32imm:$guardinv), "umov.hi", 0x2A> {
  let Constraints = "$old = $dst";
}

// MOV.HI (opcode 0x1F), I16: Rd = {uimm16, Ra[15:0]}.
def MOVHI : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$ra, i32imm:$imm, PRED:$guard, i32imm:$guardinv), "mov.hi", 0x1F>;

// IADD3 (opcode 0x0E), R: Rd = +/-Ra + +/-(Rb << scale) + +/-Rc/URc.
def IADD3_R : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, GPR32:$rc, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "iadd3", 0x0E>;
def IADD3_UR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, UR32:$rc, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "iadd3", 0x0E>;
// IADD.I (opcode 0x0F), I16.
def IADDI : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$ra, i32imm:$imm, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "iadd.i", 0x0F>;

// IMAD / IDP4A (opcode 0x10), R.
def IMAD_RR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, GPR32:$rc, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "imad", 0x10>;
def IMAD_UR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, UR32:$rb, GPR32:$rc, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "imad", 0x10>;
def IMAD_RU : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, UR32:$rc, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "imad", 0x10>;
// IMUL.I (opcode 0x11), I16.
def IMULI : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$ra, i32imm:$imm, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "imul.i", 0x11>;

// IMNMX (opcode 0x12), R.
def IMNMX_R : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "imnmx", 0x12>;
def IMNMX_UR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, UR32:$rb, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "imnmx", 0x12>;
// IMNMX.I (opcode 0x13), I16.
def IMNMXI : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$ra, i32imm:$imm, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "imnmx.i", 0x13>;

// SHF (opcode 0x14), R.
def SHF_R : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rs, GPR32:$rh, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "shf", 0x14>;
def SHF_UR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, UR32:$rs, GPR32:$rh, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "shf", 0x14>;
// SHF.I (opcode 0x15), I16.
def SHFI : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$ra, i32imm:$shift, i32imm:$mode, PRED:$guard, i32imm:$guardinv), "shf.i", 0x15>;

// LOP3 (opcode 0x16), R: lut8 split between Reuse[1:0] and Sub[5:0].
def LOP3 : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, GPR32:$rc, i32imm:$lut, PRED:$guard, i32imm:$guardinv), "lop3", 0x16>;
// LOP.I (opcode 0x17), I16.
def LOPI : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$ra, i32imm:$imm, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "lop.i", 0x17>;

// PRMT (opcode 0x18), R.
def PRMT_R : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, GPR32:$rc, PRED:$guard, i32imm:$guardinv), "prmt", 0x18>;
def PRMT_UR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, UR32:$rc, PRED:$guard, i32imm:$guardinv), "prmt", 0x18>;
// PRMT.I (opcode 0x19), I16.
def PRMTI : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$ra, i32imm:$imm, PRED:$guard, i32imm:$guardinv), "prmt.i", 0x19>;
// BITOP (opcode 0x1A), I16.
def BITOP : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$ra, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "bitop", 0x1A>;

// ISETP (opcode 0x1B), R: Pd = compare(Ra, Rb/URb) combined with Ps.
def ISETP_R : KGPURFormat<(outs PRED:$dst), (ins GPR32:$ra, GPR32:$rb, PRED:$ps, i32imm:$psinv, i32imm:$comb, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "isetp", 0x1B>;
def ISETP_UR : KGPURFormat<(outs PRED:$dst), (ins GPR32:$ra, UR32:$rb, PRED:$ps, i32imm:$psinv, i32imm:$comb, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "isetp", 0x1B>;
// ISETP.I (opcode 0x1C), I16.
def ISETPI : KGPUI16Format<(outs PRED:$dst), (ins GPR32:$ra, i32imm:$imm, i32imm:$sub, PRED:$guard, i32imm:$guardinv), "isetp.i", 0x1C>;

// SEL (opcode 0x1D), R.
def SEL_R : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, PRED:$ps, i32imm:$psinv, i32imm:$comb, PRED:$guard, i32imm:$guardinv), "sel", 0x1D>;
def SEL_UR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, UR32:$rb, PRED:$ps, i32imm:$psinv, i32imm:$comb, PRED:$guard, i32imm:$guardinv), "sel", 0x1D>;

// UIADD3 (opcode 0x23), R: URd = +/-URa + +/-(URb << scale) + +/-URc.
def UIADD3 : KGPURFormat<(outs UR32:$dst), (ins UR32:$ra, UR32:$rb, UR32:$rc, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "uiadd3", 0x23>;
// UIADD.I (opcode 0x24), I16.
def UIADDI : KGPUI16Format<(outs UR32:$dst), (ins UR32:$ra, i32imm:$imm, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "uiadd.i", 0x24>;

// UIMAD (opcode 0x25), R.
def UIMAD : KGPURFormat<(outs UR32:$dst), (ins UR32:$ra, UR32:$rb, UR32:$rc, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "uimad", 0x25>;
// UIMUL.I (opcode 0x26), I16.
def UIMULI : KGPUI16Format<(outs UR32:$dst), (ins UR32:$ra, i32imm:$imm, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "uimul.i", 0x26>;

// ULOP3 (opcode 0x27), R.
def ULOP3 : KGPURFormat<(outs UR32:$dst), (ins UR32:$ra, UR32:$rb, UR32:$rc, i32imm:$lut, UPRED:$guard, i32imm:$guardinv), "ulop3", 0x27>;
// ULOP.I (opcode 0x28), I16.
def ULOPI : KGPUI16Format<(outs UR32:$dst), (ins UR32:$ra, i32imm:$imm, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "ulop.i", 0x28>;

// UISETP (opcode 0x2D), R.
def UISETP : KGPURFormat<(outs UPRED:$dst), (ins UR32:$ra, UR32:$rb, UPRED:$ps, i32imm:$psinv, i32imm:$comb, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "uisetp", 0x2D>;
// UISETP.I (opcode 0x2E), I16.
def UISETPI : KGPUI16Format<(outs UPRED:$dst), (ins UR32:$ra, i32imm:$imm, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "uisetp.i", 0x2E>;

// VOTEU (opcode 0x2F), I16.
def VOTEU : KGPUI16Format<(outs UR32:$dst), (ins i32imm:$packed, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "voteu", 0x2F>;
// UMSK (opcode 0x30), I16.
def UMSK : KGPUI16Format<(outs UR32:$dst), (ins UR32:$src, i32imm:$packed, i32imm:$sub, UPRED:$guard, i32imm:$guardinv), "umsk", 0x30>;

// Branch (machine-only; printed with symbolic KASM labels by KGPUAsmPrinter).
// Operands: target MBB number, sub (0 BRA, 1 EMP, 2 NEMP), uniform guard, inv.
def BRA : KGPUI24Format<(outs), (ins i32imm:$target, i32imm:$sub,
                                  UPRED:$guard, i32imm:$guardinv),
                        "bra", 0x31> {
  let isBranch = 1;
  let isTerminator = 1;
}

// VOTEU writing a virtual uniform predicate (same ISA opcode as VOTEU).
// Operands: UR dst, UP dst, vector predicate src, inv, mode, guard, guardinv.
class KGPUVOTEUFormat<dag outs, dag ins, string asmstr, bits<7> opcode>
    : KGPUInst<outs, ins, asmstr, []> {
  bits<7> Dst = 0;
  bits<7> Src0 = 0;
  bits<16> Imm16 = 0;
  bits<4> Sub = 0;
  let Opcode = opcode;
  let Inst{33-27} = Dst;
  let Inst{26-20} = Src0;
  let Inst{19-4} = Imm16;
  let Inst{3-0} = Sub;
}
def VOTEU_R : KGPUVOTEUFormat<(outs UR32:$dst, UPRED:$up),
                              (ins PRED:$ps, i32imm:$inv, i32imm:$sub,
                                   UPRED:$guard, i32imm:$guardinv),
                              "voteu", 0x2F>;

// FADD (opcode 0x02), R: Rd = Ra + Rb/URb.
def FADD_R : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, GPR32:$rb, PRED:$guard, i32imm:$guardinv), "fadd", 0x02>;
def FADD_UR : KGPURFormat<(outs GPR32:$dst), (ins GPR32:$ra, UR32:$rb, PRED:$guard, i32imm:$guardinv), "fadd", 0x02>;

// C11 raw-printed FP32, conversion and SFU instructions. Operand payloads
// follow sw/compiler/kasm_parser.py and doc/01; KGPUAsmPrinter emits the exact
// KASM spelling including modifiers.
def FP_FADD : KGPURFormat<(outs GPR32:$dst),
                          (ins GPR32:$ra, GPR32:$rb, i32imm:$sub,
                               PRED:$guard, i32imm:$guardinv),
                          "fp_fadd", 0x02>;
def FP_FMUL : KGPURFormat<(outs GPR32:$dst),
                          (ins GPR32:$ra, GPR32:$rb, i32imm:$sub,
                               PRED:$guard, i32imm:$guardinv),
                          "fp_fmul", 0x03>;
def FP_FFMA : KGPURFormat<(outs GPR32:$dst),
                          (ins GPR32:$ra, GPR32:$rb, GPR32:$rc, i32imm:$sub,
                               PRED:$guard, i32imm:$guardinv),
                          "fp_ffma", 0x01>;
def FP_FMNMX : KGPURFormat<(outs GPR32:$dst),
                           (ins GPR32:$ra, GPR32:$rb, i32imm:$sub,
                                PRED:$guard, i32imm:$guardinv),
                           "fp_fmnmx", 0x06>;
def FP_FSETP : KGPURFormat<(outs PRED:$dst),
                           (ins GPR32:$ra, GPR32:$rb, i32imm:$sub,
                                PRED:$guard, i32imm:$guardinv),
                           "fp_fsetp", 0x07>;
def FP_FSETP_I : KGPUI16Format<(outs PRED:$dst),
                               (ins GPR32:$ra, i32imm:$imm, i32imm:$sub,
                                    PRED:$guard, i32imm:$guardinv),
                               "fp_fsetp.i", 0x08>;
def FP_F2BF2 : KGPURFormat<(outs GPR32:$dst),
                           (ins GPR32:$ra, GPR32:$rb,
                                PRED:$guard, i32imm:$guardinv),
                           "fp_f2bf2", 0x09>;
def FP_BF2F : KGPURFormat<(outs GPR32:$dst),
                          (ins GPR32:$ra, i32imm:$sub,
                               PRED:$guard, i32imm:$guardinv),
                          "fp_bf2f", 0x0A>;
def FP_F2I : KGPURFormat<(outs GPR32:$dst),
                         (ins GPR32:$ra, i32imm:$sub,
                              PRED:$guard, i32imm:$guardinv),
                         "fp_f2i", 0x0B>;
def FP_I2F : KGPURFormat<(outs GPR32:$dst),
                         (ins GPR32:$ra, i32imm:$sub,
                              PRED:$guard, i32imm:$guardinv),
                         "fp_i2f", 0x0C>;
def FP_MUFU : KGPURFormat<(outs GPR32:$dst),
                          (ins GPR32:$ra, i32imm:$sub,
                               PRED:$guard, i32imm:$guardinv),
                          "fp_mufu", 0x0D>;

// LDG (opcode 0x35), I16: Rd = global[size][Ra + simm16].
def LDG : KGPUI16Format<(outs GPR32:$dst), (ins GPR32:$base, i32imm:$offset, i32imm:$size, PRED:$guard, i32imm:$guardinv), "ldg", 0x35> {
  let mayLoad = 1;
}
// LDG.UR (opcode 0x36), R: Rd = global[size][URa + Rb + simm7*4].
def LDG_UR : KGPURFormat<(outs GPR32:$dst), (ins UR32:$base, GPR32:$index, i32imm:$offset, i32imm:$size, PRED:$guard, i32imm:$guardinv), "ldg.ur", 0x36> {
  let mayLoad = 1;
}
// STG (opcode 0x37), I16: global[size][Ra + simm16] = SrcD.
def STG : KGPUI16Format<(outs), (ins GPR32:$data, GPR32:$base, i32imm:$offset, i32imm:$size, PRED:$guard, i32imm:$guardinv), "stg", 0x37> {
  let mayStore = 1;
}
// STG.UR (opcode 0x38), R: global[size][URa + Rb + simm7*4] = SrcD.
def STG_UR : KGPURFormat<(outs), (ins GPR32:$data, UR32:$base, GPR32:$index, i32imm:$offset, i32imm:$size, PRED:$guard, i32imm:$guardinv), "stg.ur", 0x38> {
  let mayStore = 1;
}

// C09 raw-printed memory and warp instructions. These carry explicit operands
// for the machine verifier and register allocator; KGPUAsmPrinter emits the
// exact KASM syntax (including width suffixes and aligned scratch tuples).
def LDG_SZ : KGPUI16Format<(outs GPR32:$dst),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "ldg.sz", 0x35> {
  let mayLoad = 1;
}
def STG_SZ : KGPUI16Format<(outs),
                           (ins GPR32:$data, GPR32:$base, i32imm:$offset,
                                i32imm:$size, PRED:$guard, i32imm:$guardinv),
                           "stg.sz", 0x37> {
  let mayStore = 1;
}
def LDG_W2 : KGPUI16Format<(outs),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "ldg.w2", 0x35> {
  let mayLoad = 1;
  let Defs = [R120, R121];
}
def LDG_W4 : KGPUI16Format<(outs),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "ldg.w4", 0x35> {
  let mayLoad = 1;
  let Defs = [R120, R121, R122, R123];
}
def STG_W2 : KGPUI16Format<(outs),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "stg.w2", 0x37> {
  let mayStore = 1;
  let Uses = [R120, R121];
}
def STG_W4 : KGPUI16Format<(outs),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "stg.w4", 0x37> {
  let mayStore = 1;
  let Uses = [R120, R121, R122, R123];
}
def LDS_SZ : KGPUI16Format<(outs GPR32:$dst),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "lds.sz", 0x3A> {
  let mayLoad = 1;
}
def STS_SZ : KGPUI16Format<(outs),
                           (ins GPR32:$data, GPR32:$base, i32imm:$offset,
                                i32imm:$size, PRED:$guard, i32imm:$guardinv),
                           "sts.sz", 0x3B> {
  let mayStore = 1;
}
def LDS_W2 : KGPUI16Format<(outs),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "lds.w2", 0x3A> {
  let mayLoad = 1;
  let Defs = [R120, R121];
}
def LDS_W4 : KGPUI16Format<(outs),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "lds.w4", 0x3A> {
  let mayLoad = 1;
  let Defs = [R120, R121, R122, R123];
}
def STS_W2 : KGPUI16Format<(outs),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "sts.w2", 0x3B> {
  let mayStore = 1;
  let Uses = [R120, R121];
}
def STS_W4 : KGPUI16Format<(outs),
                           (ins GPR32:$base, i32imm:$offset, i32imm:$size,
                                PRED:$guard, i32imm:$guardinv),
                           "sts.w4", 0x3B> {
  let mayStore = 1;
  let Uses = [R120, R121, R122, R123];
}

// SHFL (opcode 0x22), I16: operand order dst, src, lane/imm, useImm, guard.
class KGPUShflBase<bits<7> opcode> : KGPUI16Format<
    (outs GPR32:$dst),
    (ins GPR32:$src, GPR32:$lane,
         PRED:$guard, i32imm:$guardinv),
    "shfl", opcode> {
  let Sub = 0;
}
def SHFL_IDX : KGPUShflBase<0x22>;
def SHFL_XOR : KGPUShflBase<0x22>;
def SHFL_UP : KGPUShflBase<0x22>;
def SHFL_DN : KGPUShflBase<0x22>;

// SYS_CTRL_OP (opcode 0x3F), I16: BAR.SYNC with imm=(count<<7)|bar.
def BAR_SYNC : KGPUI16Format<(outs),
                             (ins i32imm:$imm, UPRED:$guard, i32imm:$guardinv),
                             "bar.sync", 0x3F> {
  let hasSideEffects = 1;
}

// ATOM (opcode 0x39), R: dst/old = atomic op([addr], val). Raw printer emits
// ATOM.<op> dst, addr, val, !URZ.
def ATOM_RMW : KGPURFormat<(outs GPR32:$dst),
                           (ins GPR32:$addr, GPR32:$val, i32imm:$op,
                                PRED:$guard, i32imm:$guardinv),
                           "atom.rmw", 0x39> {
  let mayLoad = 1;
  let mayStore = 1;
  let hasSideEffects = 1;
}

// Async/Tensor operations (raw text printer; KASM scheduler handles encoding).
def MBAR_INIT : KGPUI16Format<(outs),
                              (ins i32imm:$imm, UPRED:$guard, i32imm:$guardinv),
                              "mbar.init", 0x3F> {
  let hasSideEffects = 1;
}
def MBAR_ARRIVE : KGPUI16Format<(outs),
                                (ins i32imm:$imm, UPRED:$guard,
                                     i32imm:$guardinv),
                                "mbar.arrive", 0x3F> {
  let hasSideEffects = 1;
}
def MBAR_WAIT : KGPUI16Format<(outs),
                              (ins i32imm:$imm, UR32:$phase, UPRED:$guard,
                                   i32imm:$guardinv),
                              "mbar.wait", 0x3F> {
  let hasSideEffects = 1;
}
def UTMA_LD : KGPUI16Format<(outs),
                            (ins i32imm:$smem, UR32:$addr, UR32:$stride,
                                 UR32:$box, UPRED:$guard, i32imm:$guardinv),
                            "utma.ld", 0x3D> {
  let hasSideEffects = 1;
  let mayLoad = 1;
  let mayStore = 1;
}
def UTMA_ST : KGPUI16Format<(outs),
                            (ins i32imm:$smem, UR32:$addr, UR32:$stride,
                                 UR32:$box, UPRED:$guard, i32imm:$guardinv),
                            "utma.st", 0x3D> {
  let hasSideEffects = 1;
  let mayLoad = 1;
  let mayStore = 1;
}
def UMMA : KGPUI16Format<(outs),
                         (ins i32imm:$tmem, i32imm:$rowa, i32imm:$rowb,
                              i32imm:$mbar, i32imm:$flags, UPRED:$guard,
                              i32imm:$guardinv),
                         "umma", 0x3E> {
  let hasSideEffects = 1;
}
def SETMAXREG : KGPUI16Format<(outs),
                              (ins i32imm:$target, i32imm:$inc, UPRED:$guard,
                                   i32imm:$guardinv),
                              "setmaxreg", 0x3F> {
  let hasSideEffects = 1;
}
def LDTM32 : KGPUI16Format<(outs GPR32:$dst),
                           (ins GPR32:$base, i32imm:$imm16, PRED:$guard,
                                i32imm:$guardinv),
                           "ldtm.32", 0x3F> {
  let hasSideEffects = 1;
  let mayLoad = 1;
}
def STTM32 : KGPUI16Format<(outs),
                           (ins GPR32:$val, GPR32:$base, i32imm:$imm16,
                                PRED:$guard, i32imm:$guardinv),
                           "sttm.32", 0x3F> {
  let hasSideEffects = 1;
  let mayStore = 1;
}
def LDTM128 : KGPUI16Format<(outs),
                            (ins UR32:$coord, i32imm:$imm16, UPRED:$guard,
                                 i32imm:$guardinv),
                            "ldtm.128", 0x3F> {
  let hasSideEffects = 1;
  let mayLoad = 1;
  let Defs = [R120, R121, R122, R123];
}
def STTM128 : KGPUI16Format<(outs),
                            (ins UR32:$coord, i32imm:$imm16, UPRED:$guard,
                                 i32imm:$guardinv),
                            "sttm.128", 0x3F> {
  let hasSideEffects = 1;
  let mayStore = 1;
  let Uses = [R120, R121, R122, R123];
}

// MEMBAR (opcode 0x3C), I16: scope=0 CTA, scope=1 GPU.
def MEMBAR : KGPUI16Format<(outs),
                           (ins i32imm:$scope, UPRED:$guard, i32imm:$guardinv),
                           "membar", 0x3C> {
  let hasSideEffects = 1;
  let mayLoad = 1;
  let mayStore = 1;
}


// Pseudo instruction used by the native MC layer to transport a fully encoded
// 64-bit K-ISA word through MCInst/InstPrinter/MCCodeEmitter/Disassembler.
def RAW : KGPUI24Format<(outs), (ins i64imm:$word), "raw", 0x00> {
  let isPseudo = 1;
}
