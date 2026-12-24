//===-- KGPUFrameLowering.cpp - KGPU Frame Information ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUFrameLowering.h"
#include "KGPUInstrInfo.h"
#include "KGPUSubtarget.h"
#include "KGPUUtils.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

void KGPUFrameLowering::emitPrologue(MachineFunction &MF,
                                     MachineBasicBlock &MBB) const {
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const unsigned Slots = MFI.getObjectIndexEnd();
  if (Slots == 0)
    return;
  if (Slots > 255)
    report_fatal_error(
        "KGPU: kernel '" + MF.getFunction().getName() +
            "' requires more than 255 scratch spill slots",
        false);
  const Function &F = MF.getFunction();
  const unsigned Warps = getKGPUWarps(F);
  const unsigned Stride = Warps * Slots * 128u;
  if (Stride > 0x7FFFFFu || Slots * 128u > 0x7FFFFFu)
    report_fatal_error("KGPU: scratch address stride exceeds 24-bit immediate",
                       false);
  unsigned ParamWords = 0;
  Attribute PW = F.getFnAttribute("kgpu.param.words");
  if (PW.isValid() && PW.isStringAttribute()) {
    StringRef S = PW.getValueAsString().trim();
    unsigned Val = 0;
    if (!S.empty() && !S.getAsInteger(10, Val)) {
      ParamWords = Val;
    } else if (!S.empty()) {
      report_fatal_error("KGPU: invalid kgpu.param.words attribute", false);
    }
  }
  if (ParamWords + 1 >= 1020)
    report_fatal_error(
        "KGPU: too many visible parameter words for a hidden scratch base",
        false);
  const unsigned HiddenWord = ParamWords + 1;
  const unsigned CIdx = HiddenWord < 8 ? HiddenWord : HiddenWord + 4;
  if (CIdx > 1023)
    report_fatal_error("KGPU: hidden scratch constant window index overflow",
                       false);

  const TargetInstrInfo *TII = MF.getSubtarget().getInstrInfo();
  MachineBasicBlock::iterator Pt = MBB.begin();
  auto ULDC = [&](Register Dst, unsigned Idx) {
    BuildMI(MBB, Pt, DebugLoc(), TII->get(KGPU::ULDC), Dst)
        .addReg(KGPU::URZ)
        .addImm(Idx)
        .addReg(KGPU::UPT)
        .addImm(0);
  };
  auto S2UR = [&](Register Dst, unsigned Sr) {
    BuildMI(MBB, Pt, DebugLoc(), TII->get(KGPU::S2UR), Dst)
        .addImm(Sr)
        .addReg(KGPU::UPT)
        .addImm(0);
  };
  auto S2R = [&](Register Dst, unsigned Sr) {
    BuildMI(MBB, Pt, DebugLoc(), TII->get(KGPU::S2R), Dst)
        .addImm(Sr)
        .addReg(KGPU::PT)
        .addImm(0);
  };
  auto MOVI = [&](Register Dst, int64_t Imm) {
    BuildMI(MBB, Pt, DebugLoc(), TII->get(KGPU::MOVI), Dst)
        .addImm(Imm)
        .addReg(KGPU::PT)
        .addImm(0);
  };
  auto UMOVI = [&](Register Dst, int64_t Imm) {
    BuildMI(MBB, Pt, DebugLoc(), TII->get(KGPU::UMOVI), Dst)
        .addImm(Imm)
        .addImm(0)
        .addReg(KGPU::UPT)
        .addImm(0);
  };
  auto UIMAD = [&](Register Dst, Register A, Register B, Register C) {
    BuildMI(MBB, Pt, DebugLoc(), TII->get(KGPU::UIMAD), Dst)
        .addReg(A)
        .addReg(B)
        .addReg(C)
        .addImm(4) // unsigned low 32 bits
        .addReg(KGPU::UPT)
        .addImm(0);
  };
  auto UR2R = [&](Register Dst, Register Src) {
    BuildMI(MBB, Pt, DebugLoc(), TII->get(KGPU::UR2R), Dst)
        .addReg(Src)
        .addReg(KGPU::PT)
        .addImm(0);
  };
  auto IMAD = [&](Register Dst, Register A, Register B, Register C) {
    BuildMI(MBB, Pt, DebugLoc(), TII->get(KGPU::IMAD_RR), Dst)
        .addReg(A)
        .addReg(B)
        .addReg(C)
        .addImm(4) // unsigned low 32 bits
        .addReg(KGPU::PT)
        .addImm(0);
  };
  auto IADD = [&](Register Dst, Register A, Register B) {
    BuildMI(MBB, Pt, DebugLoc(), TII->get(KGPU::IADD3_R), Dst)
        .addReg(A)
        .addReg(B)
        .addReg(KGPU::RZ)
        .addImm(0)
        .addReg(KGPU::PT)
        .addImm(0);
  };
  ULDC(KGPU::UR0, 8);
  ULDC(KGPU::UR1, 9);
  ULDC(KGPU::UR2, CIdx);
  S2UR(KGPU::UR3, 4);
  S2UR(KGPU::UR4, 3);
  S2UR(KGPU::UR5, 2);
  UIMAD(KGPU::UR6, KGPU::UR3, KGPU::UR1, KGPU::UR4);
  UIMAD(KGPU::UR6, KGPU::UR6, KGPU::UR0, KGPU::UR5);
  UMOVI(KGPU::UR7, Stride);
  UIMAD(KGPU::UR6, KGPU::UR6, KGPU::UR7, KGPU::UR2);
  UR2R(KGPU::R118, KGPU::UR6);
  S2R(KGPU::R117, 1);
  MOVI(KGPU::R119, Slots * 128u);
  IMAD(KGPU::R117, KGPU::R117, KGPU::R119, KGPU::RZ);
  IADD(KGPU::R119, KGPU::R118, KGPU::R117);
  S2R(KGPU::R117, 0);
  MOVI(KGPU::R118, 4);
  IMAD(KGPU::R117, KGPU::R117, KGPU::R118, KGPU::RZ);
  IADD(KGPU::R119, KGPU::R119, KGPU::R117);
}
