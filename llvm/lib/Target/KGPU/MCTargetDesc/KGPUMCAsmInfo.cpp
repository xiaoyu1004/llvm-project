//===-- KGPUMCAsmInfo.cpp - KGPU asm properties ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUMCAsmInfo.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;

void KGPUMCAsmInfo::anchor() {}

KGPUMCAsmInfo::KGPUMCAsmInfo(const Triple & /*TheTriple*/,
                             const MCTargetOptions & /*Options*/) {
  IsLittleEndian = true;
  CodePointerSize = 4;
  CalleeSaveStackSlotSize = 4;
  MinInstAlignment = 8;
  PrivateGlobalPrefix = ".L";
  SupportsDebugInformation = false;
  ExceptionsType = ExceptionHandling::None;
  HasDotTypeDotSizeDirective = false;
  HasSingleParameterDotFile = false;
}
