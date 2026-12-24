//===-- KGPUInstrInfo.cpp - KGPU Instruction Information ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUInstrInfo.h"
#include "KGPUSubtarget.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/Support/ErrorHandling.h"

#define GET_INSTRINFO_CTOR_DTOR
#include "KGPUGenInstrInfo.inc"

using namespace llvm;

KGPUInstrInfo::KGPUInstrInfo(KGPUSubtarget &STI)
    : KGPUGenInstrInfo(~0u, ~0u, ~0u, KGPU::EXIT), RI() {}

void KGPUInstrInfo::copyPhysReg(MachineBasicBlock &MBB,
                                MachineBasicBlock::iterator MI,
                                const DebugLoc &DL, MCRegister DestReg,
                                MCRegister SrcReg, bool KillSrc,
                                bool RenamableDest, bool RenamableSrc) const {
  bool DstGPR = KGPU::GPR32RegClass.contains(DestReg);
  bool SrcGPR = KGPU::GPR32RegClass.contains(SrcReg);
  bool DstUR = KGPU::UR32RegClass.contains(DestReg);
  bool SrcUR = KGPU::UR32RegClass.contains(SrcReg);

  if (DstGPR && SrcGPR) {
    BuildMI(MBB, MI, DL, get(KGPU::IADD3_R), DestReg)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addReg(KGPU::RZ)
        .addReg(KGPU::RZ)
        .addImm(0)
        .addReg(KGPU::PT)
        .addImm(0);
    return;
  }
  if (DstUR && SrcUR) {
    BuildMI(MBB, MI, DL, get(KGPU::UIADD3), DestReg)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addReg(KGPU::URZ)
        .addReg(KGPU::URZ)
        .addImm(0)
        .addReg(KGPU::UPT)
        .addImm(0);
    return;
  }
  if (KGPU::PREDRegClass.contains(DestReg) &&
      KGPU::PREDRegClass.contains(SrcReg)) {
    BuildMI(MBB, MI, DL, get(KGPU::ISETP_R), DestReg)
        .addReg(KGPU::RZ)
        .addReg(KGPU::RZ)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addImm(0)
        .addImm(0)
        .addImm(4) // EQ
        .addReg(KGPU::PT)
        .addImm(0);
    return;
  }
  if (KGPU::UPREDRegClass.contains(DestReg) &&
      KGPU::UPREDRegClass.contains(SrcReg)) {
    BuildMI(MBB, MI, DL, get(KGPU::UISETP), DestReg)
        .addReg(KGPU::URZ)
        .addReg(KGPU::URZ)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addImm(0)
        .addImm(0)
        .addImm(2) // EQ
        .addReg(KGPU::UPT)
        .addImm(0);
    return;
  }
  if (DstGPR && SrcUR) {
    BuildMI(MBB, MI, DL, get(KGPU::UR2R), DestReg)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addReg(KGPU::PT)
        .addImm(0);
    return;
  }
  if (DstUR && SrcGPR) {
    BuildMI(MBB, MI, DL, get(KGPU::R2UR), DestReg)
        .addReg(SrcReg, getKillRegState(KillSrc))
        .addReg(KGPU::UPT)
        .addImm(0);
    return;
  }
  report_fatal_error("KGPU: unsupported register copy in C05 code generation",
                     false);
}

void KGPUInstrInfo::storeRegToStackSlot(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MI, Register SrcReg,
    bool isKill, int FrameIndex, const TargetRegisterClass *RC,
    const TargetRegisterInfo *TRI, Register VReg,
    MachineInstr::MIFlag Flags) const {
  report_fatal_error(
      "KGPU: register spilling is not supported in C05 code generation", false);
}

void KGPUInstrInfo::loadRegFromStackSlot(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator MI, Register DestReg,
    int FrameIndex, const TargetRegisterClass *RC,
    const TargetRegisterInfo *TRI, Register VReg,
    MachineInstr::MIFlag Flags) const {
  report_fatal_error(
      "KGPU: register spilling is not supported in C05 code generation", false);
}
