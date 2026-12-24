//===-- KGPUSubtarget.h - Define Subtarget for KGPU ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUSUBTARGET_H
#define LLVM_LIB_TARGET_KGPU_KGPUSUBTARGET_H

#include "KGPUFrameLowering.h"
#include "KGPUISelLowering.h"
#include "KGPUInstrInfo.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"

#define GET_SUBTARGETINFO_HEADER
#include "KGPUGenSubtargetInfo.inc"

namespace llvm {

class KGPUSubtarget : public KGPUGenSubtargetInfo {
public:
  KGPUSubtarget(const Triple &TT, StringRef CPU, StringRef TuneCPU, StringRef FS,
                const TargetMachine &TM);

  const KGPUInstrInfo *getInstrInfo() const override { return &InstrInfo; }
  const TargetFrameLowering *getFrameLowering() const override {
    return &FrameLowering;
  }
  const KGPUTargetLowering *getTargetLowering() const override {
    return &TLInfo;
  }
  const KGPURegisterInfo *getRegisterInfo() const override {
    return &InstrInfo.getRegisterInfo();
  }
  bool enableMachineScheduler() const override { return true; }

  void ParseSubtargetFeatures(StringRef CPU, StringRef TuneCPU, StringRef FS);

private:
  KGPUInstrInfo InstrInfo;
  KGPUFrameLowering FrameLowering;
  KGPUTargetLowering TLInfo;
};

} // namespace llvm

#endif
