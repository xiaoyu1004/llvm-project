//===-- KGPURegisterInfo.h - KGPU Register Information ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUREGISTERINFO_H
#define LLVM_LIB_TARGET_KGPU_KGPUREGISTERINFO_H

#include "llvm/CodeGen/TargetRegisterInfo.h"

#define GET_REGINFO_HEADER
#include "KGPUGenRegisterInfo.inc"

namespace llvm {

class KGPURegisterInfo : public KGPUGenRegisterInfo {
public:
  KGPURegisterInfo();

  const uint16_t *getCalleeSavedRegs(const MachineFunction *MF) const override {
    static const uint16_t Empty[] = {0};
    return Empty;
  }
  const uint32_t *getCallPreservedMask(const MachineFunction &MF,
                                       CallingConv::ID CC) const override {
    static const uint32_t EmptyMask[8] = {0};
    return EmptyMask;
  }
  BitVector getReservedRegs(const MachineFunction &MF) const override;
  bool eliminateFrameIndex(MachineBasicBlock::iterator MI, int SPAdj,
                           unsigned FIOperandNum,
                           RegScavenger *RS = nullptr) const override;
  Register getFrameRegister(const MachineFunction &MF) const override {
    return 0;
  }
};

} // namespace llvm

#endif
