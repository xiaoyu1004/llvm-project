//===-- KGPUSchedulePasses.h - K-GPU scheduling passes ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUSCHEDULEPASSES_H
#define LLVM_LIB_TARGET_KGPU_KGPUSCHEDULEPASSES_H

#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineScheduler.h"
#include "llvm/PassRegistry.h"

namespace llvm {
namespace KGPU {

bool schedPreRAEnabled();
bool schedPostRAEnabled();
bool bankRepairEnabled();
bool hintsEnabled();
bool schedReportEnabled();

} // namespace KGPU

ScheduleDAGInstrs *createKGPUScheduleStrategy(MachineSchedContext *C);
MachineFunctionPass *createKGPUBankRepairPass();
MachineFunctionPass *createKGPUPostRASchedulerPass();
MachineFunctionPass *createKGPUAnnotateHintsPass();
MachineFunctionPass *createKGPUVerifyMachinePass();
void initializeKGPUBankRepairPass(PassRegistry &Registry);
void initializeKGPUPostRASchedulerPass(PassRegistry &Registry);
void initializeKGPUAnnotateHintsPass(PassRegistry &Registry);
void initializeKGPUVerifyMachinePass(PassRegistry &Registry);
void initializeKGPUSchedulePasses(PassRegistry &Registry);

} // namespace llvm

#endif // LLVM_LIB_TARGET_KGPU_KGPUSCHEDULEPASSES_H
