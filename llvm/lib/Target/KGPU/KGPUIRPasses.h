//===-- KGPUIRPasses.h - KGPU device IR passes -----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUIRPASSES_H
#define LLVM_LIB_TARGET_KGPU_KGPUIRPASSES_H

#include "llvm/IR/PassManager.h"
#include "llvm/Pass.h"

namespace llvm {

struct KGPUVerifyInputPass : PassInfoMixin<KGPUVerifyInputPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPUPrepareDeviceLibPass : PassInfoMixin<KGPUPrepareDeviceLibPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPUProtectFPPass : PassInfoMixin<KGPUProtectFPPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPUInferAddressSpacesPass
    : PassInfoMixin<KGPUInferAddressSpacesPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPULowerAtomicsAndFencesPass
    : PassInfoMixin<KGPULowerAtomicsAndFencesPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPULowerKernelArgsPass : PassInfoMixin<KGPULowerKernelArgsPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPULowerModuleGlobalsPass
    : PassInfoMixin<KGPULowerModuleGlobalsPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPUVerifyIRPass : PassInfoMixin<KGPUVerifyIRPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPUUniformityAnalysisPass
    : PassInfoMixin<KGPUUniformityAnalysisPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPUPrepareSIMTPass : PassInfoMixin<KGPUPrepareSIMTPass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

struct KGPULowerDivergencePass : PassInfoMixin<KGPULowerDivergencePass> {
  static bool isRequired() { return true; }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

ModulePass *createKGPUVerifyInputLegacyPass();
ModulePass *createKGPUPrepareDeviceLibLegacyPass();
ModulePass *createKGPUProtectFPLegacyPass();
ModulePass *createKGPUInferAddressSpacesLegacyPass();
ModulePass *createKGPULowerAtomicsAndFencesLegacyPass();
ModulePass *createKGPULowerKernelArgsLegacyPass();
ModulePass *createKGPULowerModuleGlobalsLegacyPass();
ModulePass *createKGPUVerifyIRLegacyPass();
ModulePass *createKGPUUniformityAnalysisLegacyPass();
ModulePass *createKGPUPrepareSIMTLegacyPass();
ModulePass *createKGPULowerDivergenceLegacyPass();

// Add the mandatory KGPU device IR pipeline. When EnableOpt is true, append
// a restricted set of safe generic scalar optimizations.
void addKGPUDevicePipeline(ModulePassManager &MPM, bool EnableOpt);

} // namespace llvm

#endif // LLVM_LIB_TARGET_KGPU_KGPUIRPASSES_H
