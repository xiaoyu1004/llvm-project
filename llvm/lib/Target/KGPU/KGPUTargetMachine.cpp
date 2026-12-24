//===-- KGPUTargetMachine.cpp - Define TargetMachine for KGPU -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUTargetMachine.h"
#include "KGPUISel.h"
#include "KGPUIRPasses.h"
#include "KGPUSchedulePasses.h"
#include "KGPUTargetTransformInfo.h"
#include "TargetInfo/KGPUTargetInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/CodeGen/TargetLoweringObjectFileImpl.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/PassRegistry.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils.h"

using namespace llvm;

namespace {

class KGPUPassConfig : public TargetPassConfig {
public:
  KGPUPassConfig(TargetMachine &TM, PassManagerBase &PM)
      : TargetPassConfig(TM, PM) {}

  void addIRPasses() override {
    addPass(createKGPUVerifyInputLegacyPass());
    TargetPassConfig::addIRPasses();
    addPass(createKGPUPrepareDeviceLibLegacyPass());
    addPass(createKGPUProtectFPLegacyPass());
    addPass(createKGPUInferAddressSpacesLegacyPass());
    addPass(createKGPULowerAtomicsAndFencesLegacyPass());
    addPass(createKGPULowerKernelArgsLegacyPass());
    addPass(createKGPULowerModuleGlobalsLegacyPass());
    addPass(createLowerSwitchPass());
    addPass(createKGPUUniformityAnalysisLegacyPass());
    addPass(createKGPUPrepareSIMTLegacyPass());
    addPass(createKGPULowerDivergenceLegacyPass());
    addPass(createKGPUVerifyIRLegacyPass());
    addPass(createPromoteMemoryToRegisterPass());
  }

  bool addInstSelector() override {
    addPass(createKGPUISelPass());
    return false;
  }

  void addMachineSSAOptimization() override {}
  void addMachineLateOptimization() override {}
  void addPostRegAlloc() override { addPass(createKGPUBankRepairPass()); }
  void addPreSched2() override {
    if (getOptLevel() != CodeGenOptLevel::None)
      addPass(createKGPUPostRASchedulerPass());
  }
  void addPreEmitPass2() override {
    addPass(createKGPUAnnotateHintsPass());
    addPass(createKGPUVerifyMachinePass());
  }
  void addBlockPlacement() override {}
  ScheduleDAGInstrs *
  createMachineScheduler(MachineSchedContext *C) const override {
    return createKGPUScheduleStrategy(C);
  }
};

} // end anonymous namespace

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
  initializeKGPUISelPass(*PassRegistry::getPassRegistry());
  initializeKGPUSchedulePasses(*PassRegistry::getPassRegistry());
  this->TLOF = std::make_unique<TargetLoweringObjectFileELF>();
  std::string CPUName = CPU.empty() ? std::string("kgpu-v1") : CPU.str();
  Subtarget = std::make_unique<KGPUSubtarget>(TT, CPUName, CPUName, FS, *this);
  initAsmInfo();
}

const TargetSubtargetInfo *
KGPUTargetMachine::getSubtargetImpl(const Function &) const {
  return Subtarget.get();
}

bool KGPUTargetMachine::addPassesToEmitFile(
    PassManagerBase &PM, raw_pwrite_stream &Out, raw_pwrite_stream *DwoOut,
    CodeGenFileType FileType, bool DisableVerify,
    MachineModuleInfoWrapperPass *MMIWP) {
  // KASM text must not include MC verbose assembly comments.
  Options.MCOptions.AsmVerbose = false;
  return CodeGenTargetMachineImpl::addPassesToEmitFile(
      PM, Out, DwoOut, FileType, DisableVerify, MMIWP);
}

TargetTransformInfo
KGPUTargetMachine::getTargetTransformInfo(const Function &F) const {
  return TargetTransformInfo(KGPUTTIImpl(this, F));
}

TargetPassConfig *KGPUTargetMachine::createPassConfig(PassManagerBase &PM) {
  return new KGPUPassConfig(*this, PM);
}

void KGPUTargetMachine::registerPassBuilderCallbacks(PassBuilder &PB) {
  PB.registerPipelineParsingCallback(
      [](StringRef Name, ModulePassManager &MPM,
         ArrayRef<PassBuilder::PipelineElement>) {
        if (Name == "kgpu-verify-input") {
          MPM.addPass(KGPUVerifyInputPass());
          return true;
        }
        if (Name == "kgpu-prepare-device-lib") {
          MPM.addPass(KGPUPrepareDeviceLibPass());
          return true;
        }
        if (Name == "kgpu-protect-fp") {
          MPM.addPass(KGPUProtectFPPass());
          return true;
        }
        if (Name == "kgpu-infer-address-spaces") {
          MPM.addPass(KGPUInferAddressSpacesPass());
          return true;
        }
        if (Name == "kgpu-lower-atomics-and-fences") {
          MPM.addPass(KGPULowerAtomicsAndFencesPass());
          return true;
        }
        if (Name == "kgpu-lower-kernel-args") {
          MPM.addPass(KGPULowerKernelArgsPass());
          return true;
        }
        if (Name == "kgpu-lower-module-globals") {
          MPM.addPass(KGPULowerModuleGlobalsPass());
          return true;
        }
        if (Name == "kgpu-verify-ir") {
          MPM.addPass(KGPUVerifyIRPass());
          return true;
        }
        if (Name == "kgpu-uniformity-analysis") {
          MPM.addPass(KGPUUniformityAnalysisPass());
          return true;
        }
        if (Name == "kgpu-prepare-simt") {
          MPM.addPass(KGPUPrepareSIMTPass());
          return true;
        }
        if (Name == "kgpu-lower-divergence") {
          MPM.addPass(KGPULowerDivergencePass());
          return true;
        }
        if (Name == "kgpu-device-pipeline" ||
            Name == "kgpu-device-pipeline-o0") {
          addKGPUDevicePipeline(MPM, /*EnableOpt=*/false);
          return true;
        }
        if (Name == "kgpu-device-pipeline-o2" ||
            Name == "kgpu-device-pipeline-o3") {
          addKGPUDevicePipeline(MPM, /*EnableOpt=*/true);
          return true;
        }
        return false;
      });
}
