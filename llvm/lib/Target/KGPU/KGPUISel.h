//===-- KGPUISel.h - KGPU Instruction Selection -----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUISEL_H
#define LLVM_LIB_TARGET_KGPU_KGPUISEL_H

#include "KGPUInstrInfo.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/Compiler.h"
#include <cstdint>
#include <vector>

namespace llvm {

class PassRegistry;
void initializeKGPUISelPass(PassRegistry &);

class KGPUISel : public MachineFunctionPass {
public:
  static char ID;
  KGPUISel();

  bool runOnMachineFunction(MachineFunction &MF) override;
  StringRef getPassName() const override {
    return "KGPU instruction selection";
  }

private:
  struct ValueRef {
    Register Reg;
    bool Uniform = false;
    Register Hi;
    bool Is64 = false;
    unsigned Bits = 32;
  };

  struct PredRef {
    Register Reg = 0;
    bool Neg = false;
    bool Uniform = false;
  };

  struct AddrRef {
    Register Base;
    bool Uniform = false;
    Register Index = 0;
    int64_t Offset = 0;
    bool Valid = false;
  };

  enum CFGKind { CFGSimple = 0, CFGUniform = 1, CFGState = 2 };

  MachineFunction *MF = nullptr;
  MachineBasicBlock *MBB = nullptr;
  CFGKind CFGMode = CFGSimple;
  DenseMap<const BasicBlock *, MachineBasicBlock *> BBM;
  std::vector<MachineBasicBlock *> LayoutOrder;
  Register StateReg;
  const KGPUInstrInfo *TII = nullptr;
  MachineRegisterInfo *MRI = nullptr;
  DenseMap<const Value *, ValueRef> Values;
  DenseMap<const Value *, PredRef> Preds;
  DenseMap<const Value *, AddrRef> Addrs;
  DenseMap<const GlobalVariable *, uint64_t> SharedOffsets;
  DenseMap<const Value *, SmallVector<Register, 4>> VecComponents;
  uint64_t StaticSharedBytes = 0;

  Register GuardReg = 0;
  int64_t GuardInv = 0;
  bool ForceNoDefer = false;
  bool StrictFP = false;
  DebugLoc CurrentDebugLoc;

  [[noreturn]] void fail(const Twine &Msg) const;
  bool isGuarded() const;
  Register newGPR();
  Register newUR();
  Register newPred(bool Uniform);
  MachineInstrBuilder startMI(unsigned Opcode);
  void addGuard(MachineInstrBuilder &MIB);
  void addUniformGuard(MachineInstrBuilder &MIB);
  void emitExit();
  void emitMOVImm(Register Dst, uint32_t Val, bool ZExt);
  Register materializeConst(uint32_t Val);
  Register materializeURConst(uint32_t Val);
  void materializeConst64(uint64_t Val, Register &Hi, Register &Lo);
  Register truncate32(Register V, unsigned Bits);
  Register extend32(Register V, unsigned FromBits, bool Signed);
  Register signExtend32(Register V, unsigned Bits);
  Register predicateToGPR(const PredRef &P);
  Register asGPR(const Value *V);
  Register asUR(const Value *V);
  Register asGPRVal(const ValueRef &V);
  Register asURVal(const ValueRef &V);
  ValueRef getVal(const Value *V);
  ValueRef getVal32(const Value *V, bool Signed);
  PredRef getPred(const Value *V);
  AddrRef resolvePointer(Value *Ptr);
  void selectGEP(GetElementPtrInst *GEP);
  void selectParamLoad(const CallInst *CI, Register Dst);
  void selectIntrinsic(CallInst *CI);
  void selectBinary(BinaryOperator *BO);
  void selectICmp(ICmpInst *Cmp);
  void selectSelect(SelectInst *SI);
  void selectCast(CastInst *CI);
  void selectLoad(LoadInst *LI);
  void selectStore(StoreInst *SI);
  void selectAtomicRMW(AtomicRMWInst *RMW);
  void computeSharedLayout(Module &M);
  bool resolveConstPtr(Value *V, Register &Base, int64_t &Off);
  void selectExtractElement(ExtractElementInst *EE);
  void selectInsertElement(InsertElementInst *IE);
  bool getVectorComponents(Value *V, SmallVectorImpl<Register> &Out);
  void emitCopyPhysToVirt(Register Dst, Register Src);
  void emitCopyVirtToPhys(Register DstPhys, Register Src);
  Register emitShflInsn(unsigned Mode, Register Src, Register Lane);
  ValueRef emitShflGeneric(Value *ValIR, Value *SrcIR, uint32_t Width,
                           uint32_t Mode);
  Register emitVoteBallot(const PredRef &P, unsigned Sub);
  void emitVoteResult(CallInst *CI, unsigned Sub, unsigned Kind);
  void emitMemOp(Value *Ptr, unsigned AS, unsigned Bytes,
                 const SmallVectorImpl<Register> &InWords,
                 SmallVectorImpl<Register> &OutWords, bool IsStore,
                 bool SignedNarrow, unsigned Alignment,
                 unsigned CacheBits = 0);
  void selectInstruction(Instruction &I);
  void selectBlock(BasicBlock &BB);
  void emitComparePredicate(ICmpInst *Cmp, bool Uniform);
  PredRef emitCompare(Value *LHS, Value *RHS, CmpInst::Predicate P);
  PredRef emitSetp(Register A, Register B, bool BUR, unsigned Cmp,
                   bool Unsigned);
  PredRef emitSetpComb(Register A, Register B, bool BUR, unsigned Cmp,
                       bool Unsigned, const PredRef &Ps, unsigned Comb);
  PredRef emitSetpImm(Register A, int64_t Imm, unsigned Cmp, bool Unsigned);
  PredRef combinePreds(const PredRef &A, const PredRef &B, unsigned Comb);
  void requireNativeFP(const char *What) const;
  Register emitLOP3Reg(Register A, Register B, Register C, unsigned Lut);
  Register emitFPAndMask(Register A, uint32_t Mask);
  Register emitFPXorMask(Register A, uint32_t Mask);
  Register emitFAddReg(Register A, Register B, bool NegB);
  Register emitFMulReg(Register A, Register B);
  Register emitFFmaReg(Register A, Register B, Register C, unsigned Sub = 0);
  Register emitFMnmxReg(Register A, Register B, bool IsMax);
  Register emitMUFUReg(Register A, unsigned Op);
  Register emitF2IReg(Register A, bool IsUnsigned, bool IsRTZ);
  Register emitI2FReg(Register A, bool IsUnsigned);
  Register emitF2BF16Reg(Register A);
  Register emitBF16ToF32Reg(Register A, bool High);
  Register emitSqrtFReg(Register A);
  Register emitFDivReg(Register A, Register B);
  PredRef emitFPCompareReg(Register A, Register B, unsigned Cmp);
  PredRef emitFPCompareImm(Register A, uint16_t High16, unsigned Cmp);
  PredRef emitFCmp(Value *LHS, Value *RHS, CmpInst::Predicate P);
  PredRef emitFPClass(Value *X, unsigned Mask);
  Register emitLOPIReg(Register A, uint32_t Mask, unsigned Sub);
  Register emitShfImm(Register A, unsigned Amt, unsigned Kind);
  Register emitSel(Register A, Register B, bool BUR, const PredRef &P,
                   unsigned Comb = 0);
  ValueRef emitAdd32(ValueRef A, ValueRef B);
  ValueRef emitSub32(ValueRef A, ValueRef B);
  ValueRef emitMul32(ValueRef A, ValueRef B, bool High, bool Signed);
  ValueRef emitBitwise32(ValueRef A, ValueRef B, unsigned OpKind);
  ValueRef emitShift32(ValueRef A, ValueRef B, bool ShiftUniform,
                       uint32_t Cmp, unsigned Kind, bool HaveConst);
  ValueRef emitMinMax32(ValueRef A, ValueRef B, bool IsMax, bool Signed);
  ValueRef emitUDivRem32(ValueRef A, ValueRef B, bool Rem, bool Signed);
  ValueRef emitAdd(Value *L, Value *R, unsigned Bits);
  ValueRef emitSub(Value *L, Value *R, unsigned Bits);
  ValueRef emitMul(Value *L, Value *R, unsigned Bits, bool High, bool Signed);
  ValueRef emitUDivRem(Value *L, Value *R, unsigned Bits, bool Rem,
                       bool Signed);
  ValueRef emitShift(BinaryOperator *BO);
  ValueRef emitLogical(BinaryOperator *BO);
  ValueRef emitMinMax(Value *L, Value *R, bool IsMax, bool Signed,
                      unsigned Bits);
  ValueRef emitI64Add(ValueRef A, ValueRef B, bool Sub);
  ValueRef emitI64ShiftConst(ValueRef A, unsigned Amt, unsigned Kind);
  ValueRef emitI64Shift(ValueRef A, ValueRef Amt, bool AmtUniform,
                        uint32_t ConstAmt, bool HaveConst, unsigned Kind);
  ValueRef emitI64Mul(ValueRef A, ValueRef B);
  PredRef emitI64Compare(ValueRef A, ValueRef B, CmpInst::Predicate P);
  ValueRef emitI64Select(ValueRef T, ValueRef F, const PredRef &P);
  ValueRef emitI64Logical(ValueRef A, ValueRef B, unsigned OpKind);
  ValueRef emitI64UDivRem(ValueRef A, ValueRef B, bool Rem, bool Signed);
  Register addConstantOffset(Register Base, int64_t Off);
  unsigned cmpCode(CmpInst::Predicate P, bool &Unsigned) const;
  bool isBodyBlock(BasicBlock *B, BasicBlock *Join);
  bool isVoidReturn(BasicBlock &BB);
  bool isUniformCFGValue(const Value *V, SmallPtrSetImpl<const Value *> &Vis);
  bool canUseSimpleCFG(Function &F);
  bool isUniformCFG(Function &F);
  void selectComplexKernel(Function &F);
  void selectUniformCFG(Function &F);
  void selectStateMachine(Function &F);
  MachineBasicBlock *createMBB();
  void startMBB(MachineBasicBlock *B);
  void finishLayout();
  void emitUncondBRA(MachineBasicBlock *Target);
  void emitCondBRA(Register Guard, bool Invert, MachineBasicBlock *Target,
                   MachineBasicBlock *Fallthrough);
  Register emitVoteU(const PredRef &P, unsigned Sub);
  void emitStateConst(Register State, uint32_t Id);
  void selectKernel(Function &F);
};

FunctionPass *createKGPUISelPass();

} // namespace llvm

#endif // LLVM_LIB_TARGET_KGPU_KGPUISEL_H
