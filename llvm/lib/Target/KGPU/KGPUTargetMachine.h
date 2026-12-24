//===-- KGPUTargetMachine.h - Define TargetMachine for KGPU -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUTARGETMACHINE_H
#define LLVM_LIB_TARGET_KGPU_KGPUTARGETMACHINE_H

#include "llvm/CodeGen/CodeGenTargetMachineImpl.h"
#include "llvm/Target/TargetMachine.h"
#include <optional>

namespace llvm {

class PassBuilder;

class KGPUTargetMachine : public CodeGenTargetMachineImpl {
public:
  KGPUTargetMachine(const Target &T, const Triple &TT, StringRef CPU,
                    StringRef FS, const TargetOptions &Options,
                    std::optional<Reloc::Model> RM,
                    std::optional<CodeModel::Model> CM, CodeGenOptLevel OL,
                    bool JIT);

  TargetTransformInfo getTargetTransformInfo(const Function &F) const override;

  TargetPassConfig *createPassConfig(PassManagerBase &PM) override;
  void registerPassBuilderCallbacks(PassBuilder &PB) override;

  // Minimal C02 stub: no SelectionDAG lowering is implemented yet.
  const TargetSubtargetInfo *getSubtargetImpl(const Function &) const override {
    return nullptr;
  }
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_KGPU_KGPUTARGETMACHINE_H
