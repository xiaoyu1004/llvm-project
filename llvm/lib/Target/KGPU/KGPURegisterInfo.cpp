//===-- KGPURegisterInfo.cpp - KGPU Register Information ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPURegisterInfo.h"
#include "KGPUFrameLowering.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/Support/ErrorHandling.h"

#define GET_REGINFO_TARGET_DESC
#include "KGPUGenRegisterInfo.inc"

using namespace llvm;

KGPURegisterInfo::KGPURegisterInfo() : KGPUGenRegisterInfo(0) {}

BitVector KGPURegisterInfo::getReservedRegs(const MachineFunction &MF) const {
  BitVector Reserved(getNumRegs());
  Reserved.set(KGPU::RZ);
  Reserved.set(KGPU::URZ);
  Reserved.set(KGPU::PT);
  Reserved.set(KGPU::UPT);
  // C09 wide memory tuples use a fixed 4-aligned scratch tuple (R120..R123)
  // only when the kernel contains a .64/.128 operation.
  // Scratch base (R119), spill/reload temporaries (R116..R118) and the C09
  // wide-memory tuple (R120..R123) are reserved so the register allocator
  // never reuses them behind the spill lowering's back.
  Reserved.set(KGPU::R116);
  Reserved.set(KGPU::R117);
  Reserved.set(KGPU::R118);
  Reserved.set(KGPU::R119);
  Reserved.set(KGPU::R120);
  Reserved.set(KGPU::R121);
  Reserved.set(KGPU::R122);
  Reserved.set(KGPU::R123);
  return Reserved;
}

bool KGPURegisterInfo::eliminateFrameIndex(MachineBasicBlock::iterator MI,
                                           int SPAdj, unsigned FIOperandNum,
                                           RegScavenger *RS) const {
  MachineInstr &Inst = *MI;
  if (Inst.getOpcode() != KGPU::STG_SZ &&
      Inst.getOpcode() != KGPU::LDG_SZ)
    report_fatal_error(
        "KGPU: unexpected frame index outside scratch spill lowering", false);
  const MachineFunction &MF = *Inst.getParent()->getParent();
  const int FrameIndex = Inst.getOperand(FIOperandNum).getIndex();
  if (FrameIndex < 0 || FrameIndex > 255)
    report_fatal_error(
        "KGPU: scratch spill slot index exceeds the 16-bit addressable range",
        false);
  Inst.getOperand(FIOperandNum).ChangeToRegister(Register(KGPU::R119), false);
  Inst.getOperand(FIOperandNum + 1).setImm(FrameIndex * 128);
  (void)SPAdj;
  (void)RS;
  (void)MF;
  return false;
}
