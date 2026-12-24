//===- KGPUDisassembler.cpp - Disassembler for KGPU -----------------------===//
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
#include "llvm/MC/MCDecoderOps.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/MathExtras.h"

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

#include "KGPUGenDisassemblerTables.inc"

DecodeStatus KGPUDisassembler::getInstruction(MCInst &Instr, uint64_t &Size,
                                              ArrayRef<uint8_t> Bytes,
                                              uint64_t Address,
                                              raw_ostream & /*CStream*/) const {
  Size = 0;
  // K-ISA instructions are always exactly 8 bytes.
  if (Bytes.size() < 8)
    return MCDisassembler::Fail;

  uint64_t Insn = 0;
  for (unsigned I = 0; I != 8; ++I)
    Insn |= uint64_t(Bytes[I]) << (8 * I);

  // Opcode field is bits [40:34]; only 64 opcodes are defined.
  unsigned Opcode = (Insn >> 34) & 0x7f;
  if (Opcode >= 64)
    return MCDisassembler::Fail;

  DecodeStatus Result = decodeInstruction(DecoderTableKGPU64, Instr, Insn,
                                          Address, this, STI);
  if (Result == MCDisassembler::Fail)
    return MCDisassembler::Fail;

  Size = 8;
  return Result;
}
