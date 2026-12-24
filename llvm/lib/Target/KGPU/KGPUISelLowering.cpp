//===-- KGPUISelLowering.cpp - KGPU DAG Lowering Interface ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUISelLowering.h"
#include "KGPUSubtarget.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"

using namespace llvm;

KGPUTargetLowering::KGPUTargetLowering(const TargetMachine &TM,
                                       const KGPUSubtarget &STI)
    : TargetLowering(TM) {
  addRegisterClass(MVT::i32, &KGPU::GPR32RegClass);
  addRegisterClass(MVT::f32, &KGPU::GPR32RegClass);
  computeRegisterProperties(STI.getRegisterInfo());

  setOperationAction(ISD::ADD, MVT::i32, Legal);
  setOperationAction(ISD::MUL, MVT::i32, Legal);
  setOperationAction(ISD::SHL, MVT::i32, Legal);
  setOperationAction(ISD::FADD, MVT::f32, Legal);
  setOperationAction(ISD::BR, MVT::Other, Expand);
  setOperationAction(ISD::BRCOND, MVT::Other, Expand);
  setOperationAction(ISD::SETCC, MVT::i32, Expand);
  setOperationAction(ISD::LOAD, MVT::i32, Legal);
  setOperationAction(ISD::STORE, MVT::i32, Legal);
  setBooleanContents(ZeroOrOneBooleanContent);
}
