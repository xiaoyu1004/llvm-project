//===-- KGPUMCInstLower.h - Lower KGPU MachineInstr to MCInst ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUMCINSTLOWER_H
#define LLVM_LIB_TARGET_KGPU_KGPUMCINSTLOWER_H

#include "llvm/CodeGen/AsmPrinter.h"
#include "llvm/MC/MCInst.h"

namespace llvm {

class KGPUMCInstLower {
  AsmPrinter &AP;

public:
  explicit KGPUMCInstLower(AsmPrinter &AP) : AP(AP) {}
  void lower(const MachineInstr *MI, MCInst &OutMI) const;
};

} // namespace llvm

#endif
