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
  Reserved.set(KGPU::R120);
  Reserved.set(KGPU::R121);
  Reserved.set(KGPU::R122);
  Reserved.set(KGPU::R123);
  return Reserved;
}

bool KGPURegisterInfo::eliminateFrameIndex(MachineBasicBlock::iterator MI,
                                           int SPAdj, unsigned FIOperandNum,
                                           RegScavenger *RS) const {
  report_fatal_error(
      "KGPU: stack frame indices are not supported in C05 code generation",
      false);
  return false;
}
