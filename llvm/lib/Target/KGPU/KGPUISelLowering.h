//===-- KGPUISelLowering.h - KGPU DAG Lowering Interface -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUISELLOWING_H
#define LLVM_LIB_TARGET_KGPU_KGPUISELLOWING_H

#include "llvm/CodeGen/TargetLowering.h"

namespace llvm {

class KGPUSubtarget;

class KGPUTargetLowering : public TargetLowering {
public:
  KGPUTargetLowering(const TargetMachine &TM, const KGPUSubtarget &STI);

  bool isCheapToSpeculateCttz(Type *Ty) const override {
    return Ty->isIntegerTy(32);
  }
  bool isCheapToSpeculateCtlz(Type *Ty) const override {
    return Ty->isIntegerTy(32);
  }
  bool shouldFormOverflowOp(unsigned Opcode, EVT VT,
                            bool CmpUses) const override {
    (void)Opcode;
    (void)VT;
    (void)CmpUses;
    return false;
  }
};

} // namespace llvm

#endif
