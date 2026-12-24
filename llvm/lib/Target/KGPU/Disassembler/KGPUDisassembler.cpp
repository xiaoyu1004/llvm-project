//===-- KGPUDisassembler.cpp - Disassembler for KGPU ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUDisassembler.h"
#include "MCTargetDesc/KGPUInstCodec.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "TargetInfo/KGPUTargetInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include <cstdint>
#include <string>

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

DecodeStatus KGPUDisassembler::getInstruction(MCInst &Instr, uint64_t &Size,
                                              ArrayRef<uint8_t> Bytes,
                                              uint64_t /*Address*/,
                                              raw_ostream & /*CStream*/) const {
  Size = 0;
  if (Bytes.size() < 8)
    return MCDisassembler::Fail;
  uint64_t Word = 0;
  for (unsigned I = 0; I != 8; ++I)
    Word |= uint64_t(Bytes[I]) << (8 * I);
  KGPU::DecodedInst DI;
  std::string Err;
  if (!KGPU::decodeWord(Word, DI, Err))
    return MCDisassembler::Fail;
  Instr.clear();
  Instr.setOpcode(KGPU::RAW);
  Instr.addOperand(MCOperand::createImm(static_cast<int64_t>(Word)));
  Size = 8;
  return MCDisassembler::Success;
}
