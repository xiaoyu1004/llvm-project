//===-- KGPUSubtarget.cpp - KGPU Subtarget Information --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUSubtarget.h"
#include "KGPUTargetMachine.h"

#define DEBUG_TYPE "kgpu-subtarget"
#define GET_SUBTARGETINFO_TARGET_DESC
#define GET_SUBTARGETINFO_CTOR
#include "KGPUGenSubtargetInfo.inc"

namespace llvm {

KGPUSubtarget::KGPUSubtarget(const Triple &TT, StringRef CPU, StringRef TuneCPU,
                             StringRef FS, const TargetMachine &TM)
    : KGPUGenSubtargetInfo(TT, CPU, TuneCPU, FS), InstrInfo(*this),
      FrameLowering(), TLInfo(TM, *this) {
  ParseSubtargetFeatures(CPU, TuneCPU, FS);
}

} // namespace llvm
