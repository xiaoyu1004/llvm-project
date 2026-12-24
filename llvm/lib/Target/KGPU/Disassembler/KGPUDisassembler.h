//===- KGPUDisassembler.h - Disassembler for KGPU ---------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_DISASSEMBLER_KGPUDISASSEMBLER_H
#define LLVM_LIB_TARGET_KGPU_DISASSEMBLER_KGPUDISASSEMBLER_H

#include "llvm/MC/MCDisassembler/MCDisassembler.h"

#define DEBUG_TYPE "kgpu-disassembler"

namespace llvm {

class KGPUDisassembler : public MCDisassembler {
public:
  KGPUDisassembler(const MCSubtargetInfo &STI, MCContext &Ctx);

  ~KGPUDisassembler() override = default;

  MCDisassembler::DecodeStatus
  getInstruction(MCInst &Instr, uint64_t &Size, ArrayRef<uint8_t> Bytes,
                 uint64_t Address, raw_ostream &CStream) const override;
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_KGPU_DISASSEMBLER_KGPUDISASSEMBLER_H
