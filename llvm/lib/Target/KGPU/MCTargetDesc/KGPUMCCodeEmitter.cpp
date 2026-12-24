//===-- KGPUMCCodeEmitter.cpp - Convert KGPU code to machine code ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Hand-written K-ISA encoder matching sw/compiler/isa_encoding.py:
//   word[63:60] Stall, [59] Yield, [58:56] WrSB, [55:53] RdSB,
//   [52:47] WaitMask, [46:45] Reuse/LUT, [44] PredInv, [43:41] Pred,
//   [40:34] Opcode, [33:0] payload (Fmt-R / Fmt-I16 / Fmt-I24).
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/ErrorHandling.h"
#include <cstdint>

using namespace llvm;

namespace {

class KGPUMCCodeEmitter : public MCCodeEmitter {
  const MCRegisterInfo &MRI;

public:
  KGPUMCCodeEmitter(const MCRegisterInfo &MRI) : MRI(MRI) {}
  KGPUMCCodeEmitter(const KGPUMCCodeEmitter &) = delete;
  void operator=(const KGPUMCCodeEmitter &) = delete;
  ~KGPUMCCodeEmitter() override = default;

  void encodeInstruction(const MCInst &MI, SmallVectorImpl<char> &CB,
                         SmallVectorImpl<MCFixup> &Fixups,
                         const MCSubtargetInfo &STI) const override;
};

} // namespace

static uint64_t regEnc(const MCRegisterInfo &MRI, const MCInst &MI,
                       unsigned Idx) {
  const MCOperand &MO = MI.getOperand(Idx);
  if (!MO.isReg() || MO.getReg() == 0)
    report_fatal_error("KGPU: invalid register operand in code emitter", false);
  return MRI.getEncodingValue(MO.getReg());
}

static uint64_t immVal(const MCInst &MI, unsigned Idx) {
  const MCOperand &MO = MI.getOperand(Idx);
  if (!MO.isImm())
    report_fatal_error("KGPU: invalid immediate operand in code emitter", false);
  return static_cast<uint64_t>(MO.getImm());
}

void KGPUMCCodeEmitter::encodeInstruction(const MCInst &MI,
                                          SmallVectorImpl<char> &CB,
                                          SmallVectorImpl<MCFixup> &Fixups,
                                          const MCSubtargetInfo &STI) const {
  unsigned N = MI.getNumOperands();
  if (N < 2)
    report_fatal_error(
        "KGPU: instruction is missing predicate guard operands", false);
  uint64_t Pred = regEnc(MRI, MI, N - 2);
  uint64_t PredInv = immVal(MI, N - 1) & 1;
  if (Pred > 7)
    report_fatal_error("KGPU: predicate register out of range", false);

  uint64_t Payload = 0;
  unsigned Opcode = 0;

  auto PayloadR = [](uint64_t Dst, uint64_t S0, uint64_t S1, uint64_t S2,
                     uint64_t Sub) {
    return ((Dst & 0x7f) << 27) | ((S0 & 0x7f) << 20) |
           ((S1 & 0x7f) << 13) | ((S2 & 0x7f) << 6) | (Sub & 0x3f);
  };
  auto PayloadI16 = [](uint64_t Dst, uint64_t S0, uint64_t Imm, uint64_t Sub) {
    return ((Dst & 0x7f) << 27) | ((S0 & 0x7f) << 20) |
           ((Imm & 0xffff) << 4) | (Sub & 0xf);
  };
  auto PayloadI24 = [](uint64_t Dst, uint64_t Imm, uint64_t Sub) {
    return ((Dst & 0x7f) << 27) | ((Imm & 0xffffff) << 3) | (Sub & 0x7);
  };

  switch (MI.getOpcode()) {
  case KGPU::NOP:
    Opcode = 0x00;
    Payload = PayloadI24(127, 0, 0);
    break;
  case KGPU::EXIT:
    Opcode = 0x34;
    Payload = PayloadI24(0, 0, 0);
    break;
  case KGPU::ULDC:
    Opcode = 0x29;
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2), 0);
    break;
  case KGPU::S2R:
    Opcode = 0x21;
    Payload = PayloadI16(regEnc(MRI, MI, 0), 0, immVal(MI, 1), 0);
    break;
  case KGPU::S2UR:
    Opcode = 0x2B;
    Payload = PayloadI16(regEnc(MRI, MI, 0), 0, immVal(MI, 1), 0);
    break;
  case KGPU::UR2R:
    Opcode = 0x20;
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1), 0, 0);
    break;
  case KGPU::R2UR:
    Opcode = 0x2C;
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1), 0, 0);
    break;
  case KGPU::MOVI:
    Opcode = 0x1E;
    Payload = PayloadI24(regEnc(MRI, MI, 0), immVal(MI, 1), 0);
    break;
  case KGPU::MOVIU:
    Opcode = 0x1E;
    Payload = PayloadI24(regEnc(MRI, MI, 0), immVal(MI, 1), 1);
    break;
  case KGPU::IADD3_R:
    Opcode = 0x0E;
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), 0);
    break;
  case KGPU::IADD3_UR:
    Opcode = 0x0E;
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), 1);
    break;
  case KGPU::UIADD3:
    Opcode = 0x23;
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), 0);
    break;
  case KGPU::UIMAD:
    Opcode = 0x25;
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), 0);
    break;
  case KGPU::SHFI:
    Opcode = 0x15;
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0x1f, immVal(MI, 3) & 3);
    break;
  case KGPU::ISETP_R:
  case KGPU::ISETP_UR: {
    Opcode = 0x1B;
    uint64_t Src1 = regEnc(MRI, MI, 2);
    uint64_t Sub = ((immVal(MI, 4) & 7) << 1) |
                   ((immVal(MI, 5) & 1) << 4) |
                   (MI.getOpcode() == KGPU::ISETP_UR ? 1 : 0);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1), Src1,
                       regEnc(MRI, MI, 3), Sub);
    break;
  }
  case KGPU::FADD_R:
  case KGPU::FADD_UR: {
    Opcode = 0x02;
    uint64_t Sub = (MI.getOpcode() == KGPU::FADD_UR ? 1 : 0);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1), 127,
                       regEnc(MRI, MI, 2), Sub);
    break;
  }
  case KGPU::LDG:
    Opcode = 0x35;
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2), 4);
    break;
  case KGPU::LDG_UR: {
    Opcode = 0x36;
    int64_t Off = static_cast<int64_t>(immVal(MI, 3));
    if (Off % 4 != 0 || Off < -256 || Off > 252)
      report_fatal_error("KGPU: LDG.UR offset out of range", false);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), (Off / 4) & 0x7f, 4);
    break;
  }
  case KGPU::STG:
    Opcode = 0x37;
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2), 4);
    break;
  case KGPU::STG_UR: {
    Opcode = 0x38;
    int64_t Off = static_cast<int64_t>(immVal(MI, 3));
    if (Off % 4 != 0 || Off < -256 || Off > 252)
      report_fatal_error("KGPU: STG.UR offset out of range", false);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), (Off / 4) & 0x7f, 4);
    break;
  }
  default:
    report_fatal_error("KGPU: cannot encode instruction opcode " +
                           Twine(MI.getOpcode()),
                       false);
  }

  uint64_t Inst = Payload & ((uint64_t(1) << 34) - 1);
  Inst |= (uint64_t(Opcode) & 0x7f) << 34;
  Inst |= (Pred & 7) << 41;
  Inst |= (PredInv & 1) << 44;
  // Reuse/LUT [46:45] = 0, WaitMask [52:47] = 0.
  Inst |= uint64_t(7) << 53; // RdSB none
  Inst |= uint64_t(7) << 56; // WrSB none
  Inst |= uint64_t(1) << 60; // Stall

  for (unsigned I = 0; I != 8; ++I)
    CB.push_back(static_cast<char>((Inst >> (8 * I)) & 0xff));
}

MCCodeEmitter *llvm::createKGPUMCCodeEmitter(const MCInstrInfo &MCII,
                                             MCContext &Ctx) {
  return new KGPUMCCodeEmitter(*Ctx.getRegisterInfo());
}
