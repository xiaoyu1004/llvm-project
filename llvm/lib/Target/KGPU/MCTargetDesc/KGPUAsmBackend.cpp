//===-- KGPUAsmBackend.cpp - KGPU Assembler Backend -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUFixupKinds.h"
#include "MCTargetDesc/KGPUInstCodec.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAssembler.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCFixupKindInfo.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCValue.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

namespace {

class KGPUAsmBackend : public MCAsmBackend {
public:
  KGPUAsmBackend() : MCAsmBackend(llvm::endianness::little) {}

  std::unique_ptr<MCObjectTargetWriter>
  createObjectTargetWriter() const override {
    return createKGPUELFObjectWriter(ELF::ELFOSABI_NONE);
  }

  void applyFixup(const MCAssembler &Asm, const MCFixup &Fixup,
                  const MCValue &Target, MutableArrayRef<char> Data,
                  uint64_t Value, bool IsResolved,
                  const MCSubtargetInfo *STI) const override;

  const MCFixupKindInfo &getFixupKindInfo(MCFixupKind Kind) const override;

  unsigned getNumFixupKinds() const override {
    return KGPU::NumTargetFixupKinds;
  }

  bool writeNopData(raw_ostream &OS, uint64_t Count,
                    const MCSubtargetInfo *STI) const override;
};

} // end anonymous namespace

const MCFixupKindInfo &
KGPUAsmBackend::getFixupKindInfo(MCFixupKind Kind) const {
  static const MCFixupKindInfo Infos[KGPU::NumTargetFixupKinds] = {
      // FIXUP_KGPU_PCREL24: 24-bit signed instruction offset, bits 26:3.
      {"FIXUP_KGPU_PCREL24", 3, 24, MCFixupKindInfo::FKF_IsPCRel},
  };
  if (Kind < FirstTargetFixupKind)
    return MCAsmBackend::getFixupKindInfo(Kind);
  assert(unsigned(Kind - FirstTargetFixupKind) < getNumFixupKinds() &&
         "Invalid kind!");
  return Infos[Kind - FirstTargetFixupKind];
}

void KGPUAsmBackend::applyFixup(const MCAssembler &Asm, const MCFixup &Fixup,
                                const MCValue &Target,
                                MutableArrayRef<char> Data, uint64_t Value,
                                bool /*IsResolved*/,
                                const MCSubtargetInfo * /*STI*/) const {
  MCFixupKind Kind = Fixup.getKind();
  unsigned Offset = Fixup.getOffset();
  unsigned Width = 0;
  switch (Kind) {
  case FK_Data_1:
    Width = 1;
    break;
  case FK_Data_2:
    Width = 2;
    break;
  case FK_Data_4:
    Width = 4;
    break;
  case FK_Data_8:
    Width = 8;
    break;
  case KGPU::FIXUP_KGPU_PCREL24: {
    // MCAssembler has already computed Value = target_pc - fixup_pc in bytes,
    // so do not subtract the PC again.  Convert to 8-byte instruction slots.
    uint64_t Cur = 0;
    for (unsigned I = 0; I != 8; ++I)
      Cur |= uint64_t(static_cast<uint8_t>(Data[Offset + I])) << (8 * I);
    std::string Err;
    if (!KGPU::applyPCRel24(Cur, static_cast<int64_t>(Value), Err)) {
      Asm.getContext().reportError(Fixup.getLoc(), Err);
      return;
    }
    for (unsigned I = 0; I != 8; ++I)
      Data[Offset + I] = static_cast<char>((Cur >> (8 * I)) & 0xff);
    return;
  }
  default:
    // Other relocation kinds are not emitted yet.
    return;
  }
  for (unsigned I = 0; I != Width; ++I)
    Data[Offset + I] = static_cast<char>((Value >> (8 * I)) & 0xff);
}

bool KGPUAsmBackend::writeNopData(raw_ostream &OS, uint64_t Count,
                                  const MCSubtargetInfo * /*STI*/) const {
  // K-ISA NOP: 0x17e00e03f8000000, little-endian.
  static constexpr char NOP[8] = {0x00, 0x00, 0x00, (char)0xf8,
                                  (char)0x03, 0x0e, (char)0xe0, 0x17};
  if ((Count % 8) != 0)
    return false;
  for (uint64_t I = 0; I != Count; I += 8)
    OS.write(NOP, 8);
  return true;
}

MCAsmBackend *llvm::createKGPUAsmBackend(const Target & /*T*/,
                                         const MCSubtargetInfo & /*STI*/,
                                         const MCRegisterInfo & /*MRI*/,
                                         const MCTargetOptions & /*Options*/) {
  return new KGPUAsmBackend();
}
