//===-- KGPUInstrInfo.h - KGPU Instruction Information ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUINSTRINFO_H
#define LLVM_LIB_TARGET_KGPU_KGPUINSTRINFO_H

#include "KGPURegisterInfo.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/CodeGen/TargetInstrInfo.h"

#define GET_INSTRINFO_HEADER
#include "KGPUGenInstrInfo.inc"

namespace llvm {

class KGPUSubtarget;

class KGPUInstrInfo : public KGPUGenInstrInfo {
public:
  explicit KGPUInstrInfo(KGPUSubtarget &STI);

  const KGPURegisterInfo &getRegisterInfo() const { return RI; }

  void copyPhysReg(MachineBasicBlock &MBB, MachineBasicBlock::iterator MI,
                   const DebugLoc &DL, MCRegister DestReg, MCRegister SrcReg,
                   bool KillSrc, bool RenamableDest = false,
                   bool RenamableSrc = false) const override;

  void storeRegToStackSlot(
      MachineBasicBlock &MBB, MachineBasicBlock::iterator MI, Register SrcReg,
      bool isKill, int FrameIndex, const TargetRegisterClass *RC,
      const TargetRegisterInfo *TRI, Register VReg,
      MachineInstr::MIFlag Flags = MachineInstr::NoFlags) const override;

  void loadRegFromStackSlot(
      MachineBasicBlock &MBB, MachineBasicBlock::iterator MI, Register DestReg,
      int FrameIndex, const TargetRegisterClass *RC,
      const TargetRegisterInfo *TRI, Register VReg,
      MachineInstr::MIFlag Flags = MachineInstr::NoFlags) const override;

  Register isLoadFromStackSlot(const MachineInstr &MI,
                               int &FrameIndex) const override {
    return 0;
  }
  Register isStoreToStackSlot(const MachineInstr &MI,
                              int &FrameIndex) const override {
    return 0;
  }

  unsigned getInstSizeInBytes(const MachineInstr &MI) const override {
    return 8;
  }

  bool analyzeBranch(MachineBasicBlock &MBB, MachineBasicBlock *&TBB,
                     MachineBasicBlock *&FBB,
                     SmallVectorImpl<MachineOperand> &Cond,
                     bool AllowModify = false) const override {
    if (MBB.empty() || !MBB.back().isTerminator() ||
        MBB.back().getOpcode() != KGPU::EXIT)
      return true;
    return false;
  }

private:
  KGPURegisterInfo RI;
};

} // namespace llvm

#endif
