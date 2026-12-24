//===-- KGPUMCInstLower.cpp - Lower KGPU MachineInstr to MCInst -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUMCInstLower.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

void KGPUMCInstLower::lower(const MachineInstr *MI, MCInst &OutMI) const {
  OutMI.clear();
  OutMI.setOpcode(MI->getOpcode());
  for (const MachineOperand &MO : MI->operands()) {
    if (MO.isReg()) {
      if (MO.isImplicit())
        continue;
      Register R = MO.getReg();
      if (!R)
        continue;
      if (R.isVirtual())
        report_fatal_error("KGPU: virtual register remains in final code",
                           false);
      OutMI.addOperand(MCOperand::createReg(R));
    } else if (MO.isImm()) {
      OutMI.addOperand(MCOperand::createImm(MO.getImm()));
    } else if (MO.isFI()) {
      report_fatal_error(
          "KGPU: frame index remains in final code; stack frames are not "
          "supported in C05",
          false);
    } else if (MO.isRegMask()) {
      continue;
    } else {
      report_fatal_error("KGPU: unsupported MachineOperand in C05 MC lowering",
                         false);
    }
  }
}
