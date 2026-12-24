//===-- KGPUTargetTransformInfo.h - KGPU TTI --------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUTARGETTRANSFORMINFO_H
#define LLVM_LIB_TARGET_KGPU_KGPUTARGETTRANSFORMINFO_H

#include "llvm/CodeGen/BasicTTIImpl.h"

namespace llvm {

class KGPUSubtarget;
class KGPUTargetMachine;
class KGPUTargetLowering;

class KGPUTTIImpl : public BasicTTIImplBase<KGPUTTIImpl> {
  using BaseT = BasicTTIImplBase<KGPUTTIImpl>;

public:
  explicit KGPUTTIImpl(const KGPUTargetMachine *TM, const Function &F);
  const KGPUTargetLowering *getTLI() const { return TLI; }
  const KGPUSubtarget *getST() const { return ST; }

  TypeSize getRegisterBitWidth(TargetTransformInfo::RegisterKind K) const;
  InstructionCost getArithmeticInstrCost(
      unsigned Opcode, Type *Ty, TargetTransformInfo::TargetCostKind CostKind,
      TargetTransformInfo::OperandValueInfo Opd1Info = {TargetTransformInfo::OK_AnyValue, TargetTransformInfo::OP_None},
      TargetTransformInfo::OperandValueInfo Opd2Info = {TargetTransformInfo::OK_AnyValue, TargetTransformInfo::OP_None},
      ArrayRef<const Value *> Args = {}, const Instruction *CxtI = nullptr);
  InstructionCost getCmpSelInstrCost(
      unsigned Opcode, Type *ValTy, Type *CondTy, CmpInst::Predicate VecPred,
      TargetTransformInfo::TargetCostKind CostKind,
      TargetTransformInfo::OperandValueInfo Op1Info = {TargetTransformInfo::OK_AnyValue, TargetTransformInfo::OP_None},
      TargetTransformInfo::OperandValueInfo Op2Info = {TargetTransformInfo::OK_AnyValue, TargetTransformInfo::OP_None},
      const Instruction *I = nullptr);
  InstructionCost getMemoryOpCost(
      unsigned Opcode, Type *Src, MaybeAlign Alignment, unsigned AddressSpace,
      TargetTransformInfo::TargetCostKind CostKind,
      TargetTransformInfo::OperandValueInfo OpInfo = {
          TargetTransformInfo::OK_AnyValue, TargetTransformInfo::OP_None},
      const Instruction *I = nullptr);

private:
  const KGPUSubtarget *ST;
  const KGPUTargetLowering *TLI;
};

} // namespace llvm

#endif
