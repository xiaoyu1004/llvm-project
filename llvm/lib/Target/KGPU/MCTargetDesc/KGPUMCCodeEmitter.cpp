//===-- KGPUMCCodeEmitter.cpp - Convert KGPU code to machine code ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUFixupKinds.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/ErrorHandling.h"
#include <cassert>
#include <cstdint>

#define DEBUG_TYPE "kgpu-mccodeemitter"

using namespace llvm;

namespace llvm {

namespace {

class KGPUMCCodeEmitter : public MCCodeEmitter {
  const MCInstrInfo &MCII;
  const MCRegisterInfo &MRI;

public:
  KGPUMCCodeEmitter(const MCInstrInfo &MCII, MCContext &Ctx)
      : MCII(MCII), MRI(*Ctx.getRegisterInfo()) {}
  KGPUMCCodeEmitter(const KGPUMCCodeEmitter &) = delete;
  void operator=(const KGPUMCCodeEmitter &) = delete;
  ~KGPUMCCodeEmitter() override = default;

  uint64_t getBinaryCodeForInstr(const MCInst &MI,
                                 SmallVectorImpl<MCFixup> &Fixups,
                                 const MCSubtargetInfo &STI) const;

  uint64_t getMachineOpValue(const MCInst &MI, const MCOperand &MO,
                             SmallVectorImpl<MCFixup> &Fixups,
                             const MCSubtargetInfo &STI) const;

  void encodeInstruction(const MCInst &MI, SmallVectorImpl<char> &CB,
                         SmallVectorImpl<MCFixup> &Fixups,
                         const MCSubtargetInfo &STI) const override;
};

} // end anonymous namespace

uint64_t KGPUMCCodeEmitter::getMachineOpValue(
    const MCInst &MI, const MCOperand &MO, SmallVectorImpl<MCFixup> &Fixups,
    const MCSubtargetInfo &STI) const {
  if (MO.isReg()) {
    if (MO.getReg() == 0)
      report_fatal_error("KGPU: invalid register operand", false);
    return MRI.getEncodingValue(MO.getReg());
  }
  if (MO.isImm())
    return static_cast<uint64_t>(MO.getImm());
  if (MO.isExpr()) {
    // Symbol references are resolved by a later relocation pass; record a
    // placeholder fixup and encode zero in the immediate field.
    Fixups.push_back(MCFixup::create(
        0, MO.getExpr(), MCFixupKind(KGPU::FIXUP_KGPU_PCREL24)));
    return 0;
  }
  llvm_unreachable("KGPU: unsupported operand kind in code emitter");
}

void KGPUMCCodeEmitter::encodeInstruction(const MCInst &MI,
                                          SmallVectorImpl<char> &CB,
                                          SmallVectorImpl<MCFixup> &Fixups,
                                          const MCSubtargetInfo &STI) const {
  // Reject unknown or pseudo opcodes before asking TableGen for their bits.
  if (MI.getOpcode() >= KGPU::INSTRUCTION_LIST_END)
    report_fatal_error("KGPU: invalid instruction opcode", false);

  uint64_t Inst = getBinaryCodeForInstr(MI, Fixups, STI);

  // Opcode field is bits [40:34] and the K-ISA only defines 64 opcodes.
  unsigned Opcode = (Inst >> 34) & 0x7f;
  if (Opcode >= 64)
    report_fatal_error("KGPU: illegal opcode field in instruction encoding",
                       false);

  // All K-ISA instructions are 8 bytes, stored little-endian.
  for (unsigned I = 0; I != 8; ++I)
    CB.push_back(static_cast<char>((Inst >> (8 * I)) & 0xff));
}

#include "KGPUGenMCCodeEmitter.inc"

} // end namespace llvm

MCCodeEmitter *llvm::createKGPUMCCodeEmitter(const MCInstrInfo &MCII,
                                             MCContext &Ctx) {
  return new KGPUMCCodeEmitter(MCII, Ctx);
}
