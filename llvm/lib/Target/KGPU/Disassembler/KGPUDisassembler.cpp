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
  if (Enc == 127)
    Reg = KGPU::RZ;
  else
    Reg = static_cast<MCRegister>(KGPU::R0 + Enc);
  return true;
}

bool decUR(uint64_t Enc, MCRegister &Reg) {
  if (Enc > 31)
    return false;
  if (Enc == 31)
    Reg = KGPU::URZ;
  else
    Reg = static_cast<MCRegister>(KGPU::UR0 + Enc);
  return true;
}

bool decPRED(uint64_t Enc, MCRegister &Reg) {
  if (Enc > 7)
    return false;
  if (Enc == 7)
    Reg = KGPU::PT;
  else
    Reg = static_cast<MCRegister>(KGPU::P0 + Enc);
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

  auto AddGuard = [&]() -> bool {
    MCRegister Guard;
    if (!decPRED(PredId, Guard))
      return false;
    AddReg(Guard);
    AddImm(static_cast<int64_t>(PredInv));
    return true;
  };

  MCRegister R, R2, R3;

  switch (Opcode) {
  case 0x00: { // NOP
    if (Dst != 127 || Imm24 != 0 || Sub3 != 0 || S0 != 0 || S1 != 0 || S2 != 0)
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::NOP);
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x34: { // EXIT
    if (Dst != 0 || Imm24 != 0 || Sub3 != 0 || S0 != 0 || S1 != 0 || S2 != 0)
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::EXIT);
    if (!AddGuard())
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
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x21: { // S2R
    if (Sub4 != 0 || S0 != 0 || !decGPR(Dst, R) || !decSR(Imm16))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::S2R);
    AddReg(R);
    AddImm(static_cast<int64_t>(Imm16));
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x2B: { // S2UR
    if (Sub4 != 0 || S0 != 0 || !decUR(Dst, R) || !decSR(Imm16))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::S2UR);
    AddReg(R);
    AddImm(static_cast<int64_t>(Imm16));
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x20: { // UR2R
    if (Sub4 != 0 || Imm16 != 0 || !decGPR(Dst, R) || !decUR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UR2R);
    AddReg(R);
    AddReg(R2);
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x2C: { // R2UR
    if (Sub4 != 0 || Imm16 != 0 || !decUR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::R2UR);
    AddReg(R);
    AddReg(R2);
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x1E: { // MOV.I / MOV.I.U
    if ((Sub3 & ~1ULL) != 0 || !decGPR(Dst, R))
      return MCDisassembler::Fail;
    Instr.setOpcode((Sub3 & 1) ? KGPU::MOVIU : KGPU::MOVI);
    AddReg(R);
    AddImm(static_cast<int64_t>(Imm24));
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x0E: { // IADD3
    if ((Sub6 & ~1ULL) != 0 || !decGPR(Dst, R) || !decGPR(S0, R2) ||
        !decGPR(S1, R3))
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
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x23: { // UIADD3
    if (Sub6 != 0 || !decUR(Dst, R) || !decUR(S0, R2) || !decUR(S1, R3))
      return MCDisassembler::Fail;
    MCRegister Src2;
    if (!decUR(S2, Src2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UIADD3);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddReg(Src2);
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x25: { // UIMAD
    if (Sub6 != 0 || !decUR(Dst, R) || !decUR(S0, R2) || !decUR(S1, R3))
      return MCDisassembler::Fail;
    MCRegister Src2;
    if (!decUR(S2, Src2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::UIMAD);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddReg(Src2);
    if (!AddGuard())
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
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x1B: { // ISETP
    if (!decPRED(Dst, R) || !decGPR(S0, R2) || !decPRED(S2, R3))
      return MCDisassembler::Fail;
    MCRegister Src1;
    unsigned Cmp = (Sub6 >> 1) & 7;
    unsigned Uns = (Sub6 >> 4) & 1;
    if ((Sub6 & 0x20) != 0)
      return MCDisassembler::Fail;
    if (Sub6 & 1) {
      if (!decUR(S1, Src1))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::ISETP_UR);
    } else {
      if (!decGPR(S1, Src1))
        return MCDisassembler::Fail;
      Instr.setOpcode(KGPU::ISETP_R);
    }
    AddReg(R);
    AddReg(R2);
    AddReg(Src1);
    AddReg(R3);
    AddImm(static_cast<int64_t>(Cmp));
    AddImm(static_cast<int64_t>(Uns));
    if (!AddGuard())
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
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x35: { // LDG
    if (Sub4 != 4 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::LDG);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(static_cast<int16_t>(Imm16)));
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x36: { // LDG.UR
    if (Sub6 != 4 || !decGPR(Dst, R) || !decUR(S0, R2) || !decGPR(S1, R3))
      return MCDisassembler::Fail;
    int64_t Off = static_cast<int64_t>(sext(S2, 7)) * 4;
    Instr.setOpcode(KGPU::LDG_UR);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddImm(Off);
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x37: { // STG
    if (Sub4 != 4 || !decGPR(Dst, R) || !decGPR(S0, R2))
      return MCDisassembler::Fail;
    Instr.setOpcode(KGPU::STG);
    AddReg(R);
    AddReg(R2);
    AddImm(static_cast<int64_t>(static_cast<int16_t>(Imm16)));
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  case 0x38: { // STG.UR
    if (Sub6 != 4 || !decGPR(Dst, R) || !decUR(S0, R2) || !decGPR(S1, R3))
      return MCDisassembler::Fail;
    int64_t Off = static_cast<int64_t>(sext(S2, 7)) * 4;
    Instr.setOpcode(KGPU::STG_UR);
    AddReg(R);
    AddReg(R2);
    AddReg(R3);
    AddImm(Off);
    if (!AddGuard())
      return MCDisassembler::Fail;
    break;
  }
  default:
    return MCDisassembler::Fail;
  }

  Size = 8;
  return MCDisassembler::Success;
}
