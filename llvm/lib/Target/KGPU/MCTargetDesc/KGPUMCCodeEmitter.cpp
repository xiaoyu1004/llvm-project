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
#include "MCTargetDesc/KGPUFixupKinds.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCExpr.h"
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

static void checkSub6(uint64_t Sub) {
  if (Sub > 0x3f)
    report_fatal_error("KGPU: sub-opcode field out of range", false);
}

static void checkImm(uint64_t Val, uint64_t Lo, uint64_t Hi,
                     const char *What) {
  if (Val < Lo || Val > Hi)
    report_fatal_error(Twine("KGPU: ") + What + " out of range", false);
}

void KGPUMCCodeEmitter::encodeInstruction(const MCInst &MI,
                                          SmallVectorImpl<char> &CB,
                                          SmallVectorImpl<MCFixup> &Fixups,
                                          const MCSubtargetInfo &STI) const {
  if (MI.getOpcode() == KGPU::RAW) {
    if (MI.getNumOperands() < 1 || !MI.getOperand(0).isImm())
      report_fatal_error("KGPU: RAW instruction is missing its word", false);
    uint64_t Word = static_cast<uint64_t>(MI.getOperand(0).getImm());
    if (MI.getNumOperands() > 1 && MI.getOperand(1).isExpr())
      Fixups.push_back(MCFixup::create(
          0, MI.getOperand(1).getExpr(),
          MCFixupKind(KGPU::FIXUP_KGPU_PCREL24)));
    for (unsigned I = 0; I != 8; ++I)
      CB.push_back(static_cast<char>((Word >> (8 * I)) & 0xff));
    return;
  }
  unsigned N = MI.getNumOperands();
  if (N < 2)
    report_fatal_error(
        "KGPU: instruction is missing predicate guard operands", false);
  uint64_t Pred = regEnc(MRI, MI, N - 2);
  uint64_t PredInv = immVal(MI, N - 1) & 1;
  if (Pred > 7)
    report_fatal_error("KGPU: predicate register out of range", false);

  uint64_t Payload = 0;
  uint64_t Opcode = 0;
  uint64_t Reuse = 0;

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
    checkImm(immVal(MI, 2), 0, 0x3ff, "ULDC offset");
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
  case KGPU::UMOVI: {
    Opcode = 0x2A;
    uint64_t Sub = immVal(MI, 2) & 0x7;
    if (Sub > 1)
      report_fatal_error("KGPU: UMOVI sub-opcode out of range", false);
    Payload = PayloadI24(regEnc(MRI, MI, 0), immVal(MI, 1), Sub);
    break;
  }
  case KGPU::UMOVHI:
    Opcode = 0x2A;
    Payload = PayloadI24(regEnc(MRI, MI, 0), immVal(MI, 2) & 0xffffff, 1);
    break;
  case KGPU::MOVHI:
    Opcode = 0x1F;
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, 1);
    break;
  case KGPU::IADD3_R:
  case KGPU::IADD3_UR: {
    Opcode = 0x0E;
    uint64_t Src2UR = MI.getOpcode() == KGPU::IADD3_UR ? 1 : 0;
    uint64_t Sub = immVal(MI, 4);
    checkSub6(Sub);
    if ((Sub & 1) != Src2UR)
      report_fatal_error("KGPU: IADD3 src2 UR bit mismatch", false);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), Sub);
    break;
  }
  case KGPU::IADDI: {
    Opcode = 0x0F;
    uint64_t Sub = immVal(MI, 3);
    if ((Sub & ~0x7ULL) != 0)
      report_fatal_error("KGPU: IADDI sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
    break;
  }
  case KGPU::IMAD_RR:
  case KGPU::IMAD_UR:
  case KGPU::IMAD_RU: {
    Opcode = 0x10;
    uint64_t Sub = immVal(MI, 4);
    checkSub6(Sub);
    uint64_t Src1UR = MI.getOpcode() == KGPU::IMAD_UR ? 1 : 0;
    uint64_t Src2UR = MI.getOpcode() == KGPU::IMAD_RU ? 1 : 0;
    if (((Sub >> 5) & 1) != Src1UR || (Sub & 1) != Src2UR)
      report_fatal_error("KGPU: IMAD UR bits mismatch", false);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), Sub);
    break;
  }
  case KGPU::IMULI: {
    Opcode = 0x11;
    uint64_t Sub = immVal(MI, 3);
    if ((Sub & ~0x3ULL) != 0)
      report_fatal_error("KGPU: IMULI sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
    break;
  }
  case KGPU::IMNMX_R:
  case KGPU::IMNMX_UR: {
    Opcode = 0x12;
    uint64_t Sub = immVal(MI, 3);
    if ((Sub & ~0x7ULL) != 0)
      report_fatal_error("KGPU: IMNMX sub-opcode out of range", false);
    uint64_t Src1UR = MI.getOpcode() == KGPU::IMNMX_UR ? 1 : 0;
    if ((Sub & 1) != Src1UR)
      report_fatal_error("KGPU: IMNMX src1 UR bit mismatch", false);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), 0, Sub);
    break;
  }
  case KGPU::IMNMXI: {
    Opcode = 0x13;
    uint64_t Sub = immVal(MI, 3);
    if ((Sub & ~0x3ULL) != 0)
      report_fatal_error("KGPU: IMNMXI sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
    break;
  }
  case KGPU::SHF_R:
  case KGPU::SHF_UR: {
    Opcode = 0x14;
    uint64_t Sub = immVal(MI, 4);
    if ((Sub & ~0xfULL) != 0)
      report_fatal_error("KGPU: SHF sub-opcode out of range", false);
    uint64_t Src1UR = MI.getOpcode() == KGPU::SHF_UR ? 1 : 0;
    if ((Sub & 1) != Src1UR)
      report_fatal_error("KGPU: SHF src1 UR bit mismatch", false);
    if (((Sub >> 1) & 3) == 3)
      report_fatal_error("KGPU: SHF shift mode 3 is invalid", false);
    if (((Sub >> 3) & 1) && (((Sub >> 1) & 3) == 2))
      report_fatal_error("KGPU: SHF funnel SHR.S32 is invalid", false);
    uint64_t Rh = (Sub & 8) ? regEnc(MRI, MI, 3) : 0;
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), Rh, Sub);
    break;
  }
  case KGPU::SHFI: {
    Opcode = 0x15;
    uint64_t Mode = immVal(MI, 3) & 3;
    if (Mode > 2)
      report_fatal_error("KGPU: SHFI shift mode out of range", false);
    checkImm(immVal(MI, 2) & 0xffff, 0, 31, "SHF.I shift");
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0x1f, Mode);
    break;
  }
  case KGPU::LOP3:
  case KGPU::ULOP3: {
    Opcode = MI.getOpcode() == KGPU::LOP3 ? 0x16 : 0x27;
    uint64_t Lut = immVal(MI, 4) & 0xff;
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), Lut & 0x3f);
    Reuse = (Lut >> 6) & 3;
    break;
  }
  case KGPU::LOPI: {
    Opcode = 0x17;
    uint64_t Sub = immVal(MI, 3);
    if (Sub > 3)
      report_fatal_error("KGPU: LOPI sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
    break;
  }
  case KGPU::PRMT_R:
  case KGPU::PRMT_UR: {
    Opcode = 0x18;
    uint64_t Sub = MI.getOpcode() == KGPU::PRMT_UR ? 1 : 0;
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), Sub);
    break;
  }
  case KGPU::PRMTI:
    Opcode = 0x19;
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, 0);
    break;
  case KGPU::BITOP: {
    Opcode = 0x1A;
    uint64_t Sub = immVal(MI, 2);
    if (Sub > 4)
      report_fatal_error("KGPU: BITOP sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1), 0, Sub);
    break;
  }
  case KGPU::ISETP_R:
  case KGPU::ISETP_UR: {
    Opcode = 0x1B;
    uint64_t Sub = immVal(MI, 6);
    if ((Sub & ~0x1fULL) != 0)
      report_fatal_error("KGPU: ISETP sub-opcode out of range", false);
    uint64_t Src1UR = MI.getOpcode() == KGPU::ISETP_UR ? 1 : 0;
    if ((Sub & 1) != Src1UR)
      report_fatal_error("KGPU: ISETP src1 UR bit mismatch", false);
    uint64_t CombCode = immVal(MI, 5);
    uint64_t PsInv = immVal(MI, 4);
    if (CombCode > 2 || PsInv > 1)
      report_fatal_error("KGPU: ISETP predicate combiner field out of range",
                         false);
    uint64_t S2 = (CombCode << 4) | ((PsInv & 1) << 3) |
                  (regEnc(MRI, MI, 3) & 7);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), S2, Sub);
    break;
  }
  case KGPU::ISETPI: {
    Opcode = 0x1C;
    uint64_t Sub = immVal(MI, 3);
    if ((Sub & ~0xfULL) != 0)
      report_fatal_error("KGPU: ISETPI sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
    break;
  }
  case KGPU::SEL_R:
  case KGPU::SEL_UR: {
    Opcode = 0x1D;
    uint64_t Sub = MI.getOpcode() == KGPU::SEL_UR ? 1 : 0;
    uint64_t CombCode = immVal(MI, 5);
    uint64_t PsInv = immVal(MI, 4);
    if (CombCode > 2 || PsInv > 1)
      report_fatal_error("KGPU: SEL predicate field out of range", false);
    uint64_t S2 = (CombCode << 4) | ((PsInv & 1) << 3) |
                  (regEnc(MRI, MI, 3) & 7);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), S2, Sub);
    break;
  }
  case KGPU::UIADD3: {
    Opcode = 0x23;
    uint64_t Sub = immVal(MI, 4);
    checkSub6(Sub);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), Sub);
    break;
  }
  case KGPU::UIADDI: {
    Opcode = 0x24;
    uint64_t Sub = immVal(MI, 3);
    if ((Sub & ~0x7ULL) != 0)
      report_fatal_error("KGPU: UIADDI sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
    break;
  }
  case KGPU::UIMAD: {
    Opcode = 0x25;
    uint64_t Sub = immVal(MI, 4);
    if ((Sub & ~0x6ULL) != 0)
      report_fatal_error("KGPU: UIMAD sub-opcode out of range", false);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), regEnc(MRI, MI, 3), Sub);
    break;
  }
  case KGPU::UIMULI: {
    Opcode = 0x26;
    uint64_t Sub = immVal(MI, 3);
    if ((Sub & ~0x3ULL) != 0)
      report_fatal_error("KGPU: UIMULI sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
    break;
  }
  case KGPU::ULOPI: {
    Opcode = 0x28;
    uint64_t Sub = immVal(MI, 3);
    if (!(Sub <= 5 || (Sub >= 8 && Sub <= 11)))
      report_fatal_error("KGPU: ULOPI sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
    break;
  }
  case KGPU::UISETP: {
    Opcode = 0x2D;
    uint64_t Sub = immVal(MI, 6);
    if ((Sub & ~0xfULL) != 0)
      report_fatal_error("KGPU: UISETP sub-opcode out of range", false);
    uint64_t CombCode = immVal(MI, 5);
    uint64_t PsInv = immVal(MI, 4);
    if (CombCode > 2 || PsInv > 1)
      report_fatal_error("KGPU: UISETP predicate combiner field out of range",
                         false);
    uint64_t S2 = (CombCode << 4) | ((PsInv & 1) << 3) |
                  (regEnc(MRI, MI, 3) & 7);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), S2, Sub);
    break;
  }
  case KGPU::UISETPI: {
    Opcode = 0x2E;
    uint64_t Sub = immVal(MI, 3);
    if ((Sub & ~0xfULL) != 0)
      report_fatal_error("KGPU: UISETPI sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
    break;
  }
  case KGPU::VOTEU: {
    Opcode = 0x2F;
    uint64_t Sub = immVal(MI, 2);
    if (Sub > 2)
      report_fatal_error("KGPU: VOTEU sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), 0, immVal(MI, 1) & 0xffff, Sub);
    break;
  }
  case KGPU::UMSK: {
    Opcode = 0x30;
    uint64_t Sub = immVal(MI, 3);
    if (Sub > 2)
      report_fatal_error("KGPU: UMSK sub-opcode out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2) & 0xffff, Sub);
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
  case KGPU::LDG: {
    Opcode = 0x35;
    uint64_t Size = immVal(MI, 3);
    if ((Size & ~0xfULL) != 0 || (Size & 7) > 6)
      report_fatal_error("KGPU: LDG size field out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2), Size);
    break;
  }
  case KGPU::LDG_UR: {
    Opcode = 0x36;
    int64_t Off = static_cast<int64_t>(immVal(MI, 3));
    uint64_t Size = immVal(MI, 4);
    if (Off % 4 != 0 || Off < -256 || Off > 252)
      report_fatal_error("KGPU: LDG.UR offset out of range", false);
    if ((Size & ~0xfULL) != 0 || (Size & 7) > 6)
      report_fatal_error("KGPU: LDG.UR size field out of range", false);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), (Off / 4) & 0x7f, Size);
    break;
  }
  case KGPU::STG: {
    Opcode = 0x37;
    uint64_t Size = immVal(MI, 3);
    if ((Size & ~0xfULL) != 0 || (Size & 7) > 6)
      report_fatal_error("KGPU: STG size field out of range", false);
    Payload = PayloadI16(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                         immVal(MI, 2), Size);
    break;
  }
  case KGPU::STG_UR: {
    Opcode = 0x38;
    int64_t Off = static_cast<int64_t>(immVal(MI, 3));
    uint64_t Size = immVal(MI, 4);
    if (Off % 4 != 0 || Off < -256 || Off > 252)
      report_fatal_error("KGPU: STG.UR offset out of range", false);
    if ((Size & ~0xfULL) != 0 || (Size & 7) > 6)
      report_fatal_error("KGPU: STG.UR size field out of range", false);
    Payload = PayloadR(regEnc(MRI, MI, 0), regEnc(MRI, MI, 1),
                       regEnc(MRI, MI, 2), (Off / 4) & 0x7f, Size);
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
  Inst |= (Reuse & 3) << 45;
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
