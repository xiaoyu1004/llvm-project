//===-- KGPUTargetMachine.cpp - Define TargetMachine for KGPU -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUTargetMachine.h"
#include "TargetInfo/KGPUTargetInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;

static std::string computeKGPUDataLayout() {
  // K-ISA: little-endian ILP32 with explicit address spaces.
  return "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-"
         "v64:64-v128:128-n32-S64";
}

static Reloc::Model getEffectiveRelocModel(std::optional<Reloc::Model> RM) {
  return RM.value_or(Reloc::Static);
}

extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeKGPUTarget() {
  RegisterTargetMachine<KGPUTargetMachine> X(getTheKGPUTarget());
}

KGPUTargetMachine::KGPUTargetMachine(const Target &T, const Triple &TT,
                                     StringRef CPU, StringRef FS,
                                     const TargetOptions &Options,
                                     std::optional<Reloc::Model> RM,
                                     std::optional<CodeModel::Model> CM,
                                     CodeGenOptLevel OL, bool /*JIT*/)
    : CodeGenTargetMachineImpl(
          T, computeKGPUDataLayout(), TT, CPU, FS, Options,
          getEffectiveRelocModel(RM),
          getEffectiveCodeModel(CM, CodeModel::Small), OL) {
  if (!CPU.empty() && CPU != "kgpu-v1")
    report_fatal_error("KGPU: unsupported CPU '" + CPU +
                           "', expected 'kgpu-v1'",
                       false);
  initAsmInfo();
}

TargetTransformInfo
KGPUTargetMachine::getTargetTransformInfo(const Function &F) const {
  return TargetTransformInfo(F.getDataLayout());
}
