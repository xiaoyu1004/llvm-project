//===-- KGPUTargetTransformInfo.cpp - KGPU TTI ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUTargetTransformInfo.h"
#include "KGPUSubtarget.h"
#include "KGPUTargetMachine.h"

using namespace llvm;

KGPUTTIImpl::KGPUTTIImpl(const KGPUTargetMachine *TM, const Function &F)
    : BaseT(TM, F.getDataLayout()), ST(static_cast<const KGPUSubtarget *>(TM->getSubtargetImpl(F))),
      TLI(ST->getTargetLowering()) {}

TypeSize KGPUTTIImpl::getRegisterBitWidth(
    TargetTransformInfo::RegisterKind K) const {
  if (K == TargetTransformInfo::RGK_Scalar)
    return TypeSize::getFixed(32);
  return TypeSize::getFixed(0);
}

InstructionCost KGPUTTIImpl::getArithmeticInstrCost(
    unsigned Opcode, Type *Ty, TargetTransformInfo::TargetCostKind CostKind,
    TargetTransformInfo::OperandValueInfo Opd1Info, TargetTransformInfo::OperandValueInfo Opd2Info,
    ArrayRef<const Value *> Args, const Instruction *CxtI) {
  if (!Ty->isIntegerTy())
    return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Opd1Info,
                                         Opd2Info, Args, CxtI);
  unsigned Width = Ty->getIntegerBitWidth();
  if (Width != 32 && Width != 64)
    return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Opd1Info,
                                         Opd2Info, Args, CxtI);
  InstructionCost Words = Width == 64 ? 2 : 1;
  switch (Opcode) {
  case Instruction::Add:
  case Instruction::Sub:
  case Instruction::And:
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr:
    return Words;
  case Instruction::Mul:
    return Words * 2;
  case Instruction::UDiv:
  case Instruction::SDiv:
  case Instruction::URem:
  case Instruction::SRem:
    return Words * 32;
  case Instruction::FAdd:
  case Instruction::FSub:
  case Instruction::FMul:
  case Instruction::FDiv:
    return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Opd1Info,
                                         Opd2Info, Args, CxtI);
  default:
    return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Opd1Info,
                                         Opd2Info, Args, CxtI);
  }
}

InstructionCost KGPUTTIImpl::getCmpSelInstrCost(
    unsigned Opcode, Type *ValTy, Type *CondTy, CmpInst::Predicate VecPred,
    TargetTransformInfo::TargetCostKind CostKind, TargetTransformInfo::OperandValueInfo Op1Info,
    TargetTransformInfo::OperandValueInfo Op2Info, const Instruction *I) {
  if (ValTy->isIntegerTy(32) || ValTy->isIntegerTy(64) ||
      ValTy->isPointerTy()) {
    InstructionCost Cost = ValTy->isIntegerTy(64) ? 2 : 1;
    if (Opcode == Instruction::ICmp || Opcode == Instruction::Select)
      return Cost;
  }
  return BaseT::getCmpSelInstrCost(Opcode, ValTy, CondTy, VecPred, CostKind,
                                   Op1Info, Op2Info, I);
}

InstructionCost KGPUTTIImpl::getMemoryOpCost(
    unsigned Opcode, Type *Src, MaybeAlign Alignment, unsigned AddressSpace,
    TargetTransformInfo::TargetCostKind CostKind, TargetTransformInfo::OperandValueInfo OpInfo,
    const Instruction *I) {
  unsigned Width = Src->getPrimitiveSizeInBits().getFixedValue();
  if (Width == 32 || Width == 64)
    return Width == 64 ? 2 : 1;
  return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace, CostKind,
                                OpInfo, I);
}
