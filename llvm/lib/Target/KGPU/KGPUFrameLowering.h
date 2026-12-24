//===-- KGPUFrameLowering.h - KGPU Frame Information -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUFRAMELOWERING_H
#define LLVM_LIB_TARGET_KGPU_KGPUFRAMELOWERING_H

#include "llvm/CodeGen/TargetFrameLowering.h"

namespace llvm {

class KGPUFrameLowering : public TargetFrameLowering {
public:
  KGPUFrameLowering()
      : TargetFrameLowering(StackGrowsDown, Align(4), 0) {}

  void emitPrologue(MachineFunction &MF,
                    MachineBasicBlock &MBB) const override {}
  void emitEpilogue(MachineFunction &MF,
                    MachineBasicBlock &MBB) const override {}
  bool hasReservedCallFrame(const MachineFunction &MF) const override {
    return true;
  }
  bool hasFPImpl(const MachineFunction &MF) const override { return false; }
};

} // namespace llvm

#endif
