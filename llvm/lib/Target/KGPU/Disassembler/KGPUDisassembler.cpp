//===-- KGPUDisassembler.cpp - Disassembler for KGPU ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUDisassembler.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "TargetInfo/KGPUTargetInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/MathExtras.h"
#include <cstdint>

using namespace llvm;

typedef MCDisassembler::DecodeStatus DecodeStatus;

static MCDisassembler *createKGPUDisassembler(const Target & /*T*/,
                                              const MCSubtargetInfo &STI,
                                              MCContext &Ctx) {
  return new KGPUDisassembler(STI, Ctx);
}

extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeKGPUDisassembler() {
  TargetRegistry::RegisterMCDisassembler(getTheKGPUTarget(),
                                         createKGPUDisassembler);
}

KGPUDisassembler::KGPUDisassembler(const MCSubtargetInfo &STI, MCContext &Ctx)
    : MCDisassembler(STI, Ctx) {}

namespace {

bool decGPR(uint64_t Enc, MCRegister &Reg) {
  if (Enc > 127)
    return false;
  Reg = (Enc == 127) ? KGPU::RZ
                     : static_cast<MCRegister>(KGPU::R0 + Enc);
  return true;
}

bool decUR(uint64_t Enc, MCRegister &Reg) {
  if (Enc > 31)
    return false;
  Reg = (Enc == 31) ? KGPU::URZ
                    : static_cast<MCRegister>(KGPU::UR0 + Enc);
  return true;
}

bool decPRED(uint64_t Enc, MCRegister &Reg) {
  if (Enc > 7)
    return false;
  Reg = (Enc == 7) ? KGPU::PT
                   : static_cast<MCRegister>(KGPU::P0 + Enc);
  return true;
}

bool decUPRED(uint64_t Enc, MCRegister &Reg) {
  if (Enc > 7)
    return false;
  Reg = (Enc == 7) ? KGPU::UPT
                   : static_cast<MCRegister>(KGPU::UP0 + Enc);
  return true;
}

bool decSR(uint64_t Sr) { return Sr <= 0x0C; }

uint64_t sext(uint64_t Val, unsigned Bits) {
  return static_cast<uint64_t>(SignExtend64(Val, Bits));
}

} // namespace

DecodeStatus KGPUDisassembler::getInstruction(MCInst &Instr, uint64_t &Size,
                                              ArrayRef<uint8_t> Bytes,
                                              uint64_t /*Address*/,
                                              raw_ostream & /*CStream*/) const {
  Size = 0;
  if (Bytes.size() < 8)
    return MCDisassembler::Fail;

  uint64_t Insn = 0;
  for (unsigned I = 0; I != 8; ++I)
    Insn |= uint64_t(Bytes[I]) << (8 * I);

  unsigned Opcode = (Insn >> 34) & 0x7f;
  uint64_t PredId = (Insn >> 41) & 0x7;
  uint64_t PredInv = (Insn >> 44) & 1;
  uint64_t ReuseBits = (Insn >> 45) & 0x3;

  uint64_t Dst = (Insn >> 27) & 0x7f;
  uint64_t S0 = (Insn >> 20) & 0x7f;
  uint64_t S1 = (Insn >> 13) & 0x7f;
  uint64_t S2 = (Insn >> 6) & 0x7f;
  uint64_t Sub6 = Insn & 0x3f;
  uint64_t Imm16 = (Insn >> 4) & 0xffff;
  uint64_t Sub4 = Insn & 0xf;
  uint64_t Imm24 = (Insn >> 3) & 0xffffff;
  uint64_t Sub3 = Insn & 0x7;

  Instr.clear();
  Instr.setOpcode(KGPU::NOP);
  auto AddReg = [&](MCRegister R) {
    Instr.addOperand(MCOperand::createReg(R));
  };
  auto AddImm = [&](int64_t V) {
    Instr.addOperand(MCOperand::createImm(V));
  };

  auto AddGuard = [&](bool Uniform) -> bool {
    MCRegister Guard;
    if (Uniform ? !decUPRED(PredId, Guard) : !decPRED(PredId, Guard))
      return false;
    AddReg(Guard);
    AddImm(static_cast<int64_t>(PredInv));
    return true;
  };

  MCRegister R, R2, R3, R4;

  switch (Opcode) {
  case 0x00: { // NOP
    if (Dst != 127 || Imm24 != 0 || Sub3 != 0)
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::NOP);
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x34: { // EXIT
    if (Dst != 0 || Imm24 != 0 || Sub3 != 0)
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::EXIT);
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x29: { // ULDC
    if (Sub4 != 0 || !decUR(Dst, R) || !decUR(S0, R2) || Imm16 > 0x3ff)
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::ULDC);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x21: { // S2R
    if (Sub4 != 0 || S0 != 0 || Dst > 127 || !decGPR(Dst, R) ||
        !decSR(Imm16))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::S2R);
    AddReg(R);
    AddImm(static_cast<int64_t>(Imm16));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x2B: { // S2UR
    if (Sub4 != 0 || S0 != 0 || Dst > 31 || !decUR(Dst, R) ||
        !decSR(Imm16))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::S2UR);
    AddReg(R);
    AddImm(static_cast<int64_t>(Imm16));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x20: { // UR2R
    if (Sub4 != 0 || Imm16 != 0 || !decGPR(Dst, R) || !decUR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UR2R);
    AddReg(R);
    AddReg(R2);
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x2C: { // R2UR
    if (Sub4 != 0 || Imm16 != 0 || !decUR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::R2UR);
    AddReg(R);
    AddReg(R2);
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x1E: { // MOV.I / MOV.I.U
    if ((Sub3 & ~1ULL) != 0 || !decGPR(Dst, R) || Imm24 > 0xffffff)
      return MCDisassembler::Fail;
    Instr.setOpcode((Sub3 & 1) ? KGPU::MOVIU : KGPU::MOVI);
    AddReg(R);
    AddImm(static_cast<int64_t>(Imm24));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x2A: { // UMOV.I / UMOV.HI
    if (Sub3 > 1 || !decUR(Dst, R))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UMOVI);
    AddReg(R);
    AddImm(static_cast<int64_t>(Imm24));
    AddImm(static_cast<int64_t>(Sub3));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x1F: { // MOV.HI
    if (Sub4 != 1 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::MOVHI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x0E: { // IADD3
    if (Dst > 127 || S0 > 127 || S1 > 127 || !decGPR(Dst, R) ||
        !decGPR(S0, R2) || !decGPR(S1, R3))
      return MCDisassembler::Fail;
    MCRegister Src2;
    if (Sub6 & 1) {
      if (!decUR(S2, Src2))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::IADD3_UR);
    } else {
      if (!decGPR(S2, Src2))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::IADD3_R);
    }
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddReg(Src2);
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x0F: { // IADD.I
    if (Sub4 > 7 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::IADDI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x10: { // IMAD / IDP4A
    bool Src1UR = (Sub6 >> 5) & 1;
    bool Src2UR = Sub6 & 1;
    bool IsIdp = (Sub6 >> 3) & 1;
    bool U8S8 = (Sub6 >> 4) & 1;
    if (Src1UR && Src2UR)
      return MCDisassembler::Fail;
    if (U8S8 && !IsIdp)
      return MCDisassembler::Fail;
    if (!decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    MCRegister RB, RC;
    if (Src1UR ? !decUR(S1, RB) : !decGPR(S1, RB))
      return MCDisassembler::Fail;
    if (Src2UR ? !decUR(S2, RC) : !decGPR(S2, RC))
      return MCDisassembler::Fail;
    Instr.setOpcode(Src1UR ? KGPU::IMAD_UR
                           : (Src2UR ? KGPU::IMAD_RU : KGPU::IMAD_RR));
    AddReg(R);
    AddReg(R2);
    AddReg(RB);
    AddReg(RC);
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x11: { // IMUL.I
    if (Sub4 > 3 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::IMULI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x12: { // IMNMX
    if (Sub6 > 7 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    MCRegister RB;
    if (S2 != 0)
      return MCDisassembler::Fail;
    if (Sub6 & 1) {
      if (!decUR(S1, RB))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::IMNMX_UR);
    } else {
      if (!decGPR(S1, RB))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::IMNMX_R);
    }
    AddReg(R);
    AddReg(R2);
    AddReg(RB);
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x13: { // IMNMX.I
    if (Sub4 > 3 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::IMNMXI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x14: { // SHF
    unsigned Mode = (Sub6 >> 1) & 3;
    bool Funnel = (Sub6 >> 3) & 1;
    if ((Sub6 & ~0xfULL) != 0 || Mode > 2 || (Funnel && Mode == 2))
      return MCDisassembler::Fail;
    if (!decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    MCRegister Shape;
    if (Sub6 & 1) {
      if (!decUR(S1, Shape))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::SHF_UR);
    } else {
      if (!decGPR(S1, Shape))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::SHF_R);
    }
    if (Funnel) {
      if (!decGPR(S2, R4))
        return MCDisassembler::Fail;
    } else {
      if (S2 != 0)
        return MCDisassembler::Fail;
      R4 = KGPU::R0;
    }
    AddReg(R);
    AddReg(R2);
    AddReg(Shape);
    AddReg(R4);
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x15: { // SHF.I
    if (Sub4 > 2 || Imm16 > 31 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::SHFI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x16: { // LOP3
    if (!decGPR(Dst, R) || !decGPR(S0, R2) || !decGPR(S1, R3) ||
        !decGPR(S2, R4))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::LOP3);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddReg(R4);
    AddImm(static_cast<int64_t>((ReuseBits << 6) | Sub6));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x27: { // ULOP3
    if (!decUR(Dst, R) || !decUR(S0, R2) || !decUR(S1, R3) ||
        !decUR(S2, R4))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::ULOP3);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddReg(R4);
    AddImm(static_cast<int64_t>((ReuseBits << 6) | Sub6));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x17: { // LOP.I
    if (Sub4 > 3 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::LOPI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x18: { // PRMT
    if (Sub6 > 1 || !decGPR(Dst, R) || !decGPR(S0, R2) || !decGPR(S1, R3))
      return MCDisassembler::Fail;
    MCRegister Sel;
    if (Sub6 & 1) {
      if (!decUR(S2, Sel))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::PRMT_UR);
    } else {
      if (!decGPR(S2, Sel))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::PRMT_R);
    }
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddReg(Sel);
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x19: { // PRMT.I
    if (Sub4 != 0 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::PRMTI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x1A: { // BITOP
    if (Sub4 > 4 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::BITOP);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x1B: { // ISETP
    uint64_t Comb = (S2 >> 4) & 3;
    uint64_t PsInv = (S2 >> 3) & 1;
    if ((Sub6 & ~0x1fULL) != 0 || (S2 & 0x40) != 0 || Comb > 2 ||
        !decPRED(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    MCRegister Src1, Ps;
    if (Sub6 & 1) {
      if (!decUR(S1, Src1))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::ISETP_UR);
    } else {
      if (!decGPR(S1, Src1))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::ISETP_R);
    }
    if (!decPRED(S2 & 7, Ps))
      return MCDisassembler::Fail;
    AddReg(R);
    AddReg(R2);
    AddReg(Src1);
    AddReg(Ps);
    AddImm(static_cast<int64_t>(PsInv));
    AddImm(static_cast<int64_t>(Comb));
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x1C: { // ISETP.I
    if ((Sub4 & ~0xfULL) != 0 || !decPRED(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::ISETPI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x1D: { // SEL
    if (Sub6 > 1 || (S2 & 0x70) != 0 || !decGPR(Dst, R) ||
        !decGPR(S0, R2))
      return MCDisassembler::Fail;
    MCRegister Alt, Ps;
    if (Sub6 & 1) {
      if (!decUR(S1, Alt))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::SEL_UR);
    } else {
      if (!decGPR(S1, Alt))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::SEL_R);
    }
    if (!decPRED(S2 & 7, Ps))
      return MCDisassembler::Fail;
    AddReg(R);
    AddReg(R2);
    AddReg(Alt);
    AddReg(Ps);
    AddImm(static_cast<int64_t>((S2 >> 3) & 1));
    AddImm(0);
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x23: { // UIADD3
    if (!decUR(Dst, R) || !decUR(S0, R2) || !decUR(S1, R3) ||
        !decUR(S2, R4))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UIADD3);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddReg(R4);
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x24: { // UIADD.I
    if (Sub4 > 7 || !decUR(Dst, R) || !decUR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UIADDI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x25: { // UIMAD
    if ((Sub6 & ~6ULL) != 0 || !decUR(Dst, R) || !decUR(S0, R2) ||
        !decUR(S1, R3) || !decUR(S2, R4))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UIMAD);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddReg(R4);
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x26: { // UIMUL.I
    if (Sub4 > 3 || !decUR(Dst, R) || !decUR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UIMULI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x28: { // ULOP.I
    if (!(Sub4 <= 5 || (Sub4 >= 8 && Sub4 <= 11)) || !decUR(Dst, R) ||
        !decUR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::ULOPI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x2D: { // UISETP
    uint64_t Comb = (S2 >> 4) & 3;
    uint64_t PsInv = (S2 >> 3) & 1;
    if ((Sub6 & ~0xfULL) != 0 || (S2 & 0x40) != 0 || Comb > 2 ||
        !decUPRED(Dst, R) || !decUR(S0, R2) || !decUR(S1, R3))
      return MCDisassembler::Fail;
    MCRegister Ps;
    if (!decUPRED(S2 & 7, Ps))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UISETP);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddReg(Ps);
    AddImm(static_cast<int64_t>(PsInv));
    AddImm(static_cast<int64_t>(Comb));
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x2E: { // UISETP.I
    if ((Sub4 & ~0xfULL) != 0 || !decUPRED(Dst, R) || !decUR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UISETPI);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x2F: { // VOTEU
    if (Sub4 > 2 || S0 != 0 || !decUR(Dst, R))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::VOTEU);
    AddReg(R);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x30: { // UMSK
    if (Sub4 > 2 || !decUR(Dst, R) || !decUR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UMSK);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(Imm16));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(true))
      return MCDisassembler::Fail;
    break;
  }
  case 0x02: { // FADD
    if ((Sub6 & ~1ULL) != 0 || S1 != 127 || !decGPR(Dst, R) ||
        !decGPR(S0, R2))
      return MCDisassembler::Fail;
    MCRegister Addend;
    if (Sub6 & 1) {
      if (!decUR(S2, Addend))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::FADD_UR);
    } else {
      if (!decGPR(S2, Addend))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::FADD_R);
    }
    AddReg(R);
    AddReg(R2);
    AddReg(Addend);
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x35: { // LDG
    if ((Sub4 & 7) > 6 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::LDG);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(static_cast<int16_t>(Imm16)));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x36: { // LDG.UR
    if ((Sub6 & ~0xfULL) != 0 || (Sub6 & 7) > 6 || !decGPR(Dst, R) ||
        !decUR(S0, R2) || !decGPR(S1, R3))
      return MCDisassembler::Fail;
    int64_t Off = static_cast<int64_t>(sext(S2, 7)) * 4;
    Instr.setOpcode(KGPU::LDG_UR);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddImm(Off);
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x37: { // STG
    if ((Sub4 & 7) > 6 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::STG);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(static_cast<int16_t>(Imm16)));
    AddImm(static_cast<int64_t>(Sub4));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  case 0x38: { // STG.UR
    if ((Sub6 & ~0xfULL) != 0 || (Sub6 & 7) > 6 || !decGPR(Dst, R) ||
        !decUR(S0, R2) || !decGPR(S1, R3))
      return MCDisassembler::Fail;
    int64_t Off = static_cast<int64_t>(sext(S2, 7)) * 4;
    Instr.setOpcode(KGPU::STG_UR);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddImm(Off);
    AddImm(static_cast<int64_t>(Sub6));
    if (!AddGuard(false))
      return MCDisassembler::Fail;
    break;
  }
  default:
    return MCDisassembler::Fail;
  }

  Size = 8;
  return MCDisassembler::Success;
}
