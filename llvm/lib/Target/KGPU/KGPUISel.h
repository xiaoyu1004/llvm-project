//===-- KGPUISel.h - Minimal KGPU Instruction Selection ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUISEL_H
#define LLVM_LIB_TARGET_KGPU_KGPUISEL_H

#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/IR/User.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class BasicBlock;
class CallInst;
class GetElementPtrInst;
class ICmpInst;
class Instruction;
class LoadInst;
class MachineInstrBuilder;
class MachineRegisterInfo;
class StoreInst;
class Value;
class KGPUInstrInfo;

class PassRegistry;
void initializeKGPUISelPass(PassRegistry &);

class KGPUISel : public MachineFunctionPass {
public:
  static char ID;
  KGPUISel();

  bool runOnMachineFunction(MachineFunction &MF) override;

private:
  struct ValueRef {
    Register Reg;
    bool Uniform = false;
  };
  struct AddrRef {
    Register Base;
    bool Uniform = false;
    Register Index;
    int64_t Offset = 0;
    bool Valid = false;
  };

  MachineFunction *MF = nullptr;
  MachineBasicBlock *MBB = nullptr;
  MachineRegisterInfo *MRI = nullptr;
  const KGPUInstrInfo *TII = nullptr;
  Register GuardReg;
  int GuardInv = 0;
  DenseMap<const Value *, ValueRef> Values;
  DenseMap<const Value *, AddrRef> Addrs;

  void fail(const Twine &Msg) const;
  Register newGPR();
  Register newUR();
  MachineInstrBuilder startMI(unsigned Opcode);
  void addGuard(MachineInstrBuilder &MIB);
  void emitExit();
  void emitMOVImm(Register Dst, uint32_t Val, bool ZExt);
  Register materializeConst(uint32_t Val);
  ValueRef getVal(const Value *V);
  Register asGPR(const Value *V);
  Register asUR(const Value *V);
  void selectGEP(GetElementPtrInst *GEP);
  AddrRef resolvePointer(Value *Ptr);
  void selectParamLoad(const CallInst *CI, Register Dst);
  void selectIntrinsic(CallInst *CI);
  ValueRef selectAdd(const Value *L, const Value *R);
  ValueRef selectMul(const Value *L, const Value *R);
  Register addConstantOffset(Register Base, int64_t Off);
  void selectLoad(LoadInst *LI);
  void selectStore(StoreInst *SI);
  void emitComparePredicate(ICmpInst *Cmp);
  void selectInstruction(Instruction &I);
  void selectBlock(BasicBlock &BB);
  bool isVoidReturn(BasicBlock &BB);
  bool isBodyBlock(BasicBlock *B, BasicBlock *Join);
  void selectKernel(Function &F);
};

FunctionPass *createKGPUISelPass();

} // namespace llvm

#endif
