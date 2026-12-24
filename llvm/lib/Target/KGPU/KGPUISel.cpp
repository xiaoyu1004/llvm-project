//===-- KGPUISel.cpp - Minimal KGPU Instruction Selection -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// C05 minimal IR-to-machine instruction selection for KGPU kernels.
// Supports straight-line integer/float kernels and a single if-then diamond
// lowered to straight-line predication. Values are kept in virtual GPR32/UR32
// registers so the standard Greedy/Fast register allocator assigns physical
// registers. Predicate values use fixed P0 for the single predicated region.
//
//===----------------------------------------------------------------------===//

#include "KGPUInstrInfo.h"
#include "KGPUISel.h"
#include "KGPUSubtarget.h"
#include "KGPUUtils.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

namespace llvm {

FunctionPass *createKGPUISelPass() { return new KGPUISel(); }

KGPUISel::KGPUISel() : MachineFunctionPass(ID) {}

void KGPUISel::fail(const Twine &Msg) const {
  report_fatal_error("KGPU: " + Msg, false);
}

Register KGPUISel::newGPR() {
  return MRI->createVirtualRegister(&KGPU::GPR32RegClass);
}

Register KGPUISel::newUR() {
  return MRI->createVirtualRegister(&KGPU::UR32RegClass);
}

MachineInstrBuilder KGPUISel::startMI(unsigned Opcode) {
  return BuildMI(*MBB, MBB->end(), DebugLoc(), TII->get(Opcode));
}

void KGPUISel::addGuard(MachineInstrBuilder &MIB) {
  MIB.addReg(GuardReg);
  MIB.addImm(GuardInv);
}

void KGPUISel::emitExit() {
  // EXIT is unconditional; it never uses P0 as a guard.
  MachineInstrBuilder MIB = startMI(KGPU::EXIT);
  MIB.addReg(KGPU::PT);
  MIB.addImm(0);
}

void KGPUISel::emitMOVImm(Register Dst, uint32_t Val, bool ZExt) {
  MachineInstrBuilder MIB = startMI(ZExt ? KGPU::MOVIU : KGPU::MOVI);
  MIB.addReg(Dst, RegState::Define);
  MIB.addImm(static_cast<int64_t>(Val & 0xFFFFFF));
  addGuard(MIB);
}

Register KGPUISel::materializeConst(uint32_t Val) {
  Register Dst = newGPR();
  if (Val <= 0x7FFFFF) {
    emitMOVImm(Dst, Val, /*ZExt=*/false);
    return Dst;
  }
  if (Val <= 0xFFFFFF) {
    emitMOVImm(Dst, Val, /*ZExt=*/true);
    return Dst;
  }
  uint32_t Lo = Val & 0xFFFFFF;
  uint32_t Hi = Val >> 24;
  Register RLo = newGPR();
  emitMOVImm(RLo, Lo, /*ZExt=*/true);
  Register RHi = newGPR();
  emitMOVImm(RHi, Hi, /*ZExt=*/false);
  MachineInstrBuilder SH = startMI(KGPU::SHFI);
  SH.addReg(RHi, RegState::Define);
  SH.addReg(RHi);
  SH.addImm(24);
  SH.addImm(0); // SHL
  addGuard(SH);
  MachineInstrBuilder ADD = startMI(KGPU::IADD3_R);
  ADD.addReg(Dst, RegState::Define);
  ADD.addReg(RLo);
  ADD.addReg(KGPU::RZ);
  ADD.addReg(RHi);
  addGuard(ADD);
  return Dst;
}

KGPUISel::ValueRef KGPUISel::getVal(const Value *V) {
  auto It = Values.find(V);
  if (It != Values.end())
    return It->second;

  if (auto *CI = dyn_cast<ConstantInt>(V)) {
    if (CI->getBitWidth() != 32)
      fail("unsupported integer constant width " +
           Twine(CI->getBitWidth()) + " in kernel '" +
           MF->getFunction().getName() + "'");
    uint32_t Bits = static_cast<uint32_t>(CI->getZExtValue());
    ValueRef R{materializeConst(Bits), false};
    Values[V] = R;
    return R;
  }
  if (auto *CF = dyn_cast<ConstantFP>(V)) {
    if (!CF->getType()->isFloatTy())
      fail("unsupported floating-point constant width in kernel '" +
           MF->getFunction().getName() + "'");
    uint32_t Bits = static_cast<uint32_t>(
        CF->getValueAPF().bitcastToAPInt().getZExtValue());
    ValueRef R{materializeConst(Bits), false};
    Values[V] = R;
    return R;
  }
  if (isa<ConstantPointerNull>(V)) {
    ValueRef R{materializeConst(0), false};
    Values[V] = R;
    return R;
  }
  if (isa<UndefValue>(V) || isa<PoisonValue>(V)) {
    ValueRef R{materializeConst(0), false};
    Values[V] = R;
    return R;
  }
  if (auto *GEP = dyn_cast<GetElementPtrInst>(V)) {
    auto AIt = Addrs.find(GEP);
    if (AIt == Addrs.end()) {
      selectGEP(const_cast<GetElementPtrInst *>(GEP));
      AIt = Addrs.find(GEP);
    }
    if (AIt != Addrs.end()) {
      const AddrRef &A = AIt->second;
      if (A.Uniform && !A.Index && A.Offset == 0) {
        ValueRef R{A.Base, true};
        Values[V] = R;
        return R;
      }
      if (A.Uniform) {
        Register BaseR = newGPR();
        MachineInstrBuilder U = startMI(KGPU::UR2R);
        U.addReg(BaseR, RegState::Define);
        U.addReg(A.Base);
        addGuard(U);
        Register Cur = BaseR;
        if (A.Index) {
          Register Sum = newGPR();
          MachineInstrBuilder B = startMI(KGPU::IADD3_R);
          B.addReg(Sum, RegState::Define);
          B.addReg(Cur);
          B.addReg(A.Index);
          B.addReg(KGPU::RZ);
          addGuard(B);
          Cur = Sum;
        }
        if (A.Offset != 0) {
          Register C = materializeConst(static_cast<uint32_t>(A.Offset));
          Register Sum = newGPR();
          MachineInstrBuilder B = startMI(KGPU::IADD3_R);
          B.addReg(Sum, RegState::Define);
          B.addReg(Cur);
          B.addReg(C);
          B.addReg(KGPU::RZ);
          addGuard(B);
          Cur = Sum;
        }
        ValueRef R{Cur, false};
        Values[V] = R;
        return R;
      }
      Register Cur = A.Base;
      if (A.Index) {
        Register Sum = newGPR();
        MachineInstrBuilder B = startMI(KGPU::IADD3_R);
        B.addReg(Sum, RegState::Define);
        B.addReg(Cur);
        B.addReg(A.Index);
        B.addReg(KGPU::RZ);
        addGuard(B);
        Cur = Sum;
      }
      if (A.Offset != 0) {
        Register C = materializeConst(static_cast<uint32_t>(A.Offset));
        Register Sum = newGPR();
        MachineInstrBuilder B = startMI(KGPU::IADD3_R);
        B.addReg(Sum, RegState::Define);
        B.addReg(Cur);
        B.addReg(C);
        B.addReg(KGPU::RZ);
        addGuard(B);
        Cur = Sum;
      }
      ValueRef R{Cur, false};
      Values[V] = R;
      return R;
    }
  }

  fail("value has no selected KGPU register in kernel '" +
       MF->getFunction().getName() + "'");
  return ValueRef{};
}

Register KGPUISel::asGPR(const Value *V) {
  ValueRef R = getVal(V);
  if (!R.Uniform)
    return R.Reg;
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::UR2R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(R.Reg);
  addGuard(MIB);
  return D;
}

Register KGPUISel::asUR(const Value *V) {
  ValueRef R = getVal(V);
  if (R.Uniform)
    return R.Reg;
  Register D = newUR();
  MachineInstrBuilder MIB = startMI(KGPU::R2UR);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(R.Reg);
  addGuard(MIB);
  return D;
}

void KGPUISel::selectGEP(GetElementPtrInst *GEP) {
  if (GEP->getNumIndices() != 1)
    fail("GEP with multiple indices is not supported in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  Type *SrcTy = GEP->getSourceElementType();
  uint64_t ElemSize = MF->getDataLayout().getTypeAllocSize(SrcTy).getFixedValue();
  unsigned Shift = 0;
  if (ElemSize == 1) {
    Shift = 0;
  } else if (ElemSize == 2) {
    Shift = 1;
  } else if (ElemSize == 4) {
    Shift = 2;
  } else if (ElemSize == 8) {
    Shift = 3;
  } else if (ElemSize == 16) {
    Shift = 4;
  } else {
    fail("unsupported GEP element size " + Twine(ElemSize) +
         " in C05 (kernel '" + MF->getFunction().getName() + "')");
  }

  Value *BasePtr = GEP->getPointerOperand();
  Value *IdxV = GEP->getOperand(1);
  AddrRef Base;
  if (auto *BaseGEP = dyn_cast<GetElementPtrInst>(BasePtr)) {
    auto It = Addrs.find(BaseGEP);
    if (It == Addrs.end())
      selectGEP(BaseGEP);
    It = Addrs.find(BaseGEP);
    if (It == Addrs.end())
      fail("failed to resolve base GEP in kernel '" +
           MF->getFunction().getName() + "'");
    Base = It->second;
  } else {
    ValueRef B = getVal(BasePtr);
    Base = AddrRef{B.Reg, B.Uniform, 0, 0, true};
  }

  if (auto *CI = dyn_cast<ConstantInt>(IdxV)) {
    int64_t Off = CI->getSExtValue() * static_cast<int64_t>(ElemSize);
    Base.Offset += Off;
    Addrs[GEP] = Base;
    return;
  }

  // A non-constant index is always materialized as a vector byte offset.
  ValueRef IV = getVal(IdxV);
  Register IdxR = IV.Uniform ? asGPR(IdxV) : IV.Reg;
  if (Shift != 0) {
    Register Scaled = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::SHFI);
    MIB.addReg(Scaled, RegState::Define);
    MIB.addReg(IdxR);
    MIB.addImm(Shift);
    MIB.addImm(0); // SHL
    addGuard(MIB);
    IdxR = Scaled;
  }

  if (Base.Uniform) {
    if (Base.Index) {
      // Chained GEP with two varying indices: materialize base first.
      Register BaseR = newGPR();
      MachineInstrBuilder U = startMI(KGPU::UR2R);
      U.addReg(BaseR, RegState::Define);
      U.addReg(Base.Base);
      addGuard(U);
      Register Sum = newGPR();
      MachineInstrBuilder B = startMI(KGPU::IADD3_R);
      B.addReg(Sum, RegState::Define);
      B.addReg(BaseR);
      B.addReg(Base.Index);
      B.addReg(KGPU::RZ);
      addGuard(B);
      AddrRef NewBase{Sum, false, 0, Base.Offset, true};
      Base = NewBase;
    } else {
      Base.Index = IdxR;
      Addrs[GEP] = Base;
      return;
    }
  }

  Register Cur = Base.Base;
  if (Base.Index) {
    Register Sum = newGPR();
    MachineInstrBuilder B = startMI(KGPU::IADD3_R);
    B.addReg(Sum, RegState::Define);
    B.addReg(Cur);
    B.addReg(Base.Index);
    B.addReg(KGPU::RZ);
    addGuard(B);
    Cur = Sum;
  }
  Register Sum = newGPR();
  MachineInstrBuilder B = startMI(KGPU::IADD3_R);
  B.addReg(Sum, RegState::Define);
  B.addReg(Cur);
  B.addReg(IdxR);
  B.addReg(KGPU::RZ);
  addGuard(B);
  Addrs[GEP] = AddrRef{Sum, false, 0, Base.Offset, true};
}

KGPUISel::AddrRef KGPUISel::resolvePointer(Value *Ptr) {
  if (auto *GEP = dyn_cast<GetElementPtrInst>(Ptr)) {
    auto It = Addrs.find(GEP);
    if (It == Addrs.end()) {
      selectGEP(GEP);
      It = Addrs.find(GEP);
    }
    if (It != Addrs.end())
      return It->second;
  }
  ValueRef V = getVal(Ptr);
  return AddrRef{V.Reg, V.Uniform, 0, 0, true};
}

void KGPUISel::selectParamLoad(const CallInst *CI, Register Dst) {
  auto *CIdx = dyn_cast<ConstantInt>(CI->getArgOperand(0));
  if (!CIdx)
    fail("llvm.kgpu.param.load.i32 requires a constant index in kernel '" +
         MF->getFunction().getName() + "'");
  uint64_t C = CIdx->getZExtValue();
  if (C >= 1024 || (C >= 8 && C <= 11))
    fail("invalid KGPU constant-window index c[" + Twine(C) + "] in kernel '" +
         MF->getFunction().getName() + "'");
  MachineInstrBuilder MIB = startMI(KGPU::ULDC);
  MIB.addReg(Dst, RegState::Define);
  MIB.addReg(KGPU::URZ);
  MIB.addImm(static_cast<int64_t>(C));
  addGuard(MIB);
}

void KGPUISel::selectIntrinsic(CallInst *CI) {
  Function *Callee = CI->getCalledFunction();
  if (!Callee)
    fail("indirect call is not supported in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  StringRef Name = Callee->getName();
  if (Name.starts_with("llvm.dbg.") || Name.starts_with("llvm.lifetime.") ||
      Name == "llvm.assume")
    return;
  if (Name == "llvm.expect") {
    if (CI->getType()->isIntegerTy(32))
      Values[CI] = getVal(CI->getArgOperand(0));
    return;
  }
  if (Name == "llvm.kgpu.param.load.i32") {
    Register D = newUR();
    selectParamLoad(CI, D);
    Values[CI] = ValueRef{D, true};
    return;
  }
  if (Name == "llvm.kgpu.read.tid.x") {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::S2R);
    MIB.addReg(D, RegState::Define);
    MIB.addImm(0x05); // SR_TID_X
    addGuard(MIB);
    Values[CI] = ValueRef{D, false};
    return;
  }
  if (Name == "llvm.kgpu.read.ctaid.x" || Name == "llvm.kgpu.read.ctaid.y" ||
      Name == "llvm.kgpu.read.ctaid.z") {
    unsigned Sr = Name.ends_with(".y") ? 0x03 : (Name.ends_with(".z") ? 0x04 : 0x02);
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::S2UR);
    MIB.addReg(D, RegState::Define);
    MIB.addImm(Sr);
    addGuard(MIB);
    Values[CI] = ValueRef{D, true};
    return;
  }
  if (Name == "llvm.kgpu.read.ntid.x") {
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::ULDC);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(KGPU::URZ);
    MIB.addImm(11);
    addGuard(MIB);
    Values[CI] = ValueRef{D, true};
    return;
  }
  if (Name == "llvm.kgpu.read.nctaid.x" ||
      Name == "llvm.kgpu.read.nctaid.y" ||
      Name == "llvm.kgpu.read.nctaid.z") {
    unsigned C = Name.ends_with(".y") ? 9 : (Name.ends_with(".z") ? 10 : 8);
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::ULDC);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(KGPU::URZ);
    MIB.addImm(C);
    addGuard(MIB);
    Values[CI] = ValueRef{D, true};
    return;
  }
  if (Name == "llvm.kgpu.read.laneid") {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::S2R);
    MIB.addReg(D, RegState::Define);
    MIB.addImm(0x00); // SR_LANEID
    addGuard(MIB);
    Values[CI] = ValueRef{D, false};
    return;
  }
  if (Name.starts_with("llvm.kgpu.read."))
    fail("unsupported KGPU read intrinsic '" + Name + "' in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  if (Name.starts_with("llvm.kgpu."))
    fail("unsupported KGPU intrinsic '" + Name + "' in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  if (Callee->isIntrinsic())
    fail("unsupported intrinsic '" + Name + "' in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  fail("unresolved call to '" + Name + "' in C05 (kernel '" +
       MF->getFunction().getName() + "')");
}

KGPUISel::ValueRef KGPUISel::selectAdd(const Value *L, const Value *R) {
  ValueRef A = getVal(L);
  ValueRef B = getVal(R);
  if (A.Uniform && B.Uniform) {
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::UIADD3);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(A.Reg);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::URZ);
    addGuard(MIB);
    return ValueRef{D, true};
  }
  if (A.Uniform != B.Uniform) {
    Register Vec = A.Uniform ? B.Reg : A.Reg;
    Register UR = A.Uniform ? A.Reg : B.Reg;
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IADD3_UR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(Vec);
    MIB.addReg(KGPU::RZ);
    MIB.addReg(UR);
    addGuard(MIB);
    return ValueRef{D, false};
  }
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A.Reg);
  MIB.addReg(B.Reg);
  MIB.addReg(KGPU::RZ);
  addGuard(MIB);
  return ValueRef{D, false};
}

KGPUISel::ValueRef KGPUISel::selectMul(const Value *L, const Value *R) {
  ValueRef A = getVal(L);
  ValueRef B = getVal(R);
  if (A.Uniform && B.Uniform) {
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::UIMAD);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(A.Reg);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::URZ);
    addGuard(MIB);
    return ValueRef{D, true};
  }
  fail("vector multiply is not supported in C05 (kernel '" +
       MF->getFunction().getName() + "')");
  return ValueRef{};
}

Register KGPUISel::addConstantOffset(Register Base, int64_t Off) {
  if (Off == 0)
    return Base;
  if (Off < INT32_MIN || Off > INT32_MAX)
    fail("offset does not fit in 32 bits in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  Register C = materializeConst(static_cast<uint32_t>(static_cast<int32_t>(Off)));
  Register Sum = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
  MIB.addReg(Sum, RegState::Define);
  MIB.addReg(Base);
  MIB.addReg(C);
  MIB.addReg(KGPU::RZ);
  addGuard(MIB);
  return Sum;
}

void KGPUISel::selectLoad(LoadInst *LI) {
  if (LI->isVolatile() || LI->isAtomic())
    fail("volatile or atomic load is not supported in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  Type *Ty = LI->getType();
  if (!(Ty->isIntegerTy(32) || Ty->isFloatTy() || Ty->isPointerTy()))
    fail("unsupported load width/type in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  unsigned AS = LI->getPointerAddressSpace();
  if (AS != 1)
    fail("unsupported load address space AS" + Twine(AS) +
         " in C05; only global AS1 is supported (kernel '" +
         MF->getFunction().getName() + "')");

  AddrRef A = resolvePointer(LI->getPointerOperand());
  Register Dst = newGPR();
  if (A.Uniform) {
    Register Idx = A.Index;
    int64_t Off = A.Offset;
    if (Off % 4 != 0 || Off < -256 || Off > 252) {
      if (!Idx) {
        Idx = materializeConst(static_cast<uint32_t>(static_cast<int32_t>(Off)));
        Off = 0;
      } else {
        Idx = addConstantOffset(Idx, Off);
        Off = 0;
      }
    }
    if (!Idx)
      Idx = KGPU::RZ;
    if (Off % 4 != 0 || Off < -256 || Off > 252)
      fail("LDG.UR offset is out of range in C05 (kernel '" +
           MF->getFunction().getName() + "')");
    MachineInstrBuilder MIB = startMI(KGPU::LDG_UR);
    MIB.addReg(Dst, RegState::Define);
    MIB.addReg(A.Base);
    MIB.addReg(Idx);
    MIB.addImm(Off);
    addGuard(MIB);
  } else {
    Register Addr = A.Base;
    if (A.Index)
      Addr = [&]() {
        Register Sum = newGPR();
        MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
        MIB.addReg(Sum, RegState::Define);
        MIB.addReg(Addr);
        MIB.addReg(A.Index);
        MIB.addReg(KGPU::RZ);
        addGuard(MIB);
        return Sum;
      }();
    int64_t Off = A.Offset;
    if (Off < -32768 || Off > 32767) {
      Addr = addConstantOffset(Addr, Off);
      Off = 0;
    }
    MachineInstrBuilder MIB = startMI(KGPU::LDG);
    MIB.addReg(Dst, RegState::Define);
    MIB.addReg(Addr);
    MIB.addImm(Off);
    addGuard(MIB);
  }
  Values[LI] = ValueRef{Dst, false};
}

void KGPUISel::selectStore(StoreInst *SI) {
  if (SI->isVolatile() || SI->isAtomic())
    fail("volatile or atomic store is not supported in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  Value *Val = SI->getValueOperand();
  Type *Ty = Val->getType();
  if (!(Ty->isIntegerTy(32) || Ty->isFloatTy() || Ty->isPointerTy()))
    fail("unsupported store width/type in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  unsigned AS = SI->getPointerAddressSpace();
  if (AS != 1)
    fail("unsupported store address space AS" + Twine(AS) +
         " in C05; only global AS1 is supported (kernel '" +
         MF->getFunction().getName() + "')");

  Register Data = asGPR(Val);
  AddrRef A = resolvePointer(SI->getPointerOperand());
  if (A.Uniform) {
    Register Idx = A.Index;
    int64_t Off = A.Offset;
    if (Off % 4 != 0 || Off < -256 || Off > 252) {
      if (!Idx) {
        Idx = materializeConst(static_cast<uint32_t>(static_cast<int32_t>(Off)));
        Off = 0;
      } else {
        Idx = addConstantOffset(Idx, Off);
        Off = 0;
      }
    }
    if (!Idx)
      Idx = KGPU::RZ;
    if (Off % 4 != 0 || Off < -256 || Off > 252)
      fail("STG.UR offset is out of range in C05 (kernel '" +
           MF->getFunction().getName() + "')");
    MachineInstrBuilder MIB = startMI(KGPU::STG_UR);
    MIB.addReg(Data);
    MIB.addReg(A.Base);
    MIB.addReg(Idx);
    MIB.addImm(Off);
    addGuard(MIB);
  } else {
    Register Addr = A.Base;
    if (A.Index)
      Addr = [&]() {
        Register Sum = newGPR();
        MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
        MIB.addReg(Sum, RegState::Define);
        MIB.addReg(Addr);
        MIB.addReg(A.Index);
        MIB.addReg(KGPU::RZ);
        addGuard(MIB);
        return Sum;
      }();
    int64_t Off = A.Offset;
    if (Off < -32768 || Off > 32767) {
      Addr = addConstantOffset(Addr, Off);
      Off = 0;
    }
    MachineInstrBuilder MIB = startMI(KGPU::STG);
    MIB.addReg(Data);
    MIB.addReg(Addr);
    MIB.addImm(Off);
    addGuard(MIB);
  }
}

void KGPUISel::emitComparePredicate(ICmpInst *Cmp) {
  unsigned CmpCode = 2; // EQ
  bool Unsigned = false;
  switch (Cmp->getPredicate()) {
  case ICmpInst::ICMP_EQ: CmpCode = 2; Unsigned = false; break;
  case ICmpInst::ICMP_NE: CmpCode = 3; Unsigned = false; break;
  case ICmpInst::ICMP_ULT: CmpCode = 0; Unsigned = true; break;
  case ICmpInst::ICMP_SLT: CmpCode = 0; Unsigned = false; break;
  case ICmpInst::ICMP_ULE: CmpCode = 1; Unsigned = true; break;
  case ICmpInst::ICMP_SLE: CmpCode = 1; Unsigned = false; break;
  case ICmpInst::ICMP_UGT: CmpCode = 4; Unsigned = true; break;
  case ICmpInst::ICMP_SGT: CmpCode = 4; Unsigned = false; break;
  case ICmpInst::ICMP_UGE: CmpCode = 5; Unsigned = true; break;
  case ICmpInst::ICMP_SGE: CmpCode = 5; Unsigned = false; break;
  default:
    fail("unsupported integer comparison predicate in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  }
  Register L = asGPR(Cmp->getOperand(0));
  ValueRef R = getVal(Cmp->getOperand(1));
  if (R.Uniform) {
    MachineInstrBuilder MIB = startMI(KGPU::ISETP_UR);
    MIB.addReg(KGPU::P0, RegState::Define);
    MIB.addReg(L);
    MIB.addReg(R.Reg);
    MIB.addReg(KGPU::PT);
    MIB.addImm(CmpCode);
    MIB.addImm(Unsigned ? 1 : 0);
    MIB.addReg(KGPU::PT);
    MIB.addImm(0);
  } else {
    MachineInstrBuilder MIB = startMI(KGPU::ISETP_R);
    MIB.addReg(KGPU::P0, RegState::Define);
    MIB.addReg(L);
    MIB.addReg(R.Reg);
    MIB.addReg(KGPU::PT);
    MIB.addImm(CmpCode);
    MIB.addImm(Unsigned ? 1 : 0);
    MIB.addReg(KGPU::PT);
    MIB.addImm(0);
  }
}

void KGPUISel::selectInstruction(Instruction &I) {
  if (isa<DbgInfoIntrinsic>(I))
    return;
  if (auto *CI = dyn_cast<CallInst>(&I)) {
    selectIntrinsic(CI);
    return;
  }
  if (auto *GEP = dyn_cast<GetElementPtrInst>(&I)) {
    selectGEP(GEP);
    return;
  }
  if (auto *LI = dyn_cast<LoadInst>(&I)) {
    selectLoad(LI);
    return;
  }
  if (auto *SI = dyn_cast<StoreInst>(&I)) {
    selectStore(SI);
    return;
  }
  if (auto *BO = dyn_cast<BinaryOperator>(&I)) {
    if (BO->getType()->isIntegerTy(32)) {
      switch (BO->getOpcode()) {
      case Instruction::Add:
        Values[BO] = selectAdd(BO->getOperand(0), BO->getOperand(1));
        return;
      case Instruction::Mul:
        Values[BO] = selectMul(BO->getOperand(0), BO->getOperand(1));
        return;
      default:
        fail(Twine("unsupported integer binary operator '") +
             BO->getOpcodeName() + "' in C05 (kernel '" +
             MF->getFunction().getName() + "')");
      }
    }
    if (BO->getType()->isFloatTy() && BO->getOpcode() == Instruction::FAdd) {
      Register A = asGPR(BO->getOperand(0));
      ValueRef B = getVal(BO->getOperand(1));
      Register D = newGPR();
      if (B.Uniform) {
        MachineInstrBuilder MIB = startMI(KGPU::FADD_UR);
        MIB.addReg(D, RegState::Define);
        MIB.addReg(A);
        MIB.addReg(B.Reg);
        addGuard(MIB);
      } else {
        MachineInstrBuilder MIB = startMI(KGPU::FADD_R);
        MIB.addReg(D, RegState::Define);
        MIB.addReg(A);
        MIB.addReg(B.Reg);
        addGuard(MIB);
      }
      Values[BO] = ValueRef{D, false};
      return;
    }
    fail("unsupported binary operator '" + Twine(BO->getOpcodeName()) +
         "' of type " + Twine(BO->getType()->getTypeID()) + " in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  }
  if (auto *CI = dyn_cast<CastInst>(&I)) {
    Type *SrcTy = CI->getSrcTy();
    Type *DstTy = CI->getDestTy();
    unsigned SrcBits =
        MF->getDataLayout().getTypeSizeInBits(SrcTy).getFixedValue();
    unsigned DstBits =
        MF->getDataLayout().getTypeSizeInBits(DstTy).getFixedValue();
    auto SupportedScalar = [](Type *Ty) {
      return Ty->isIntegerTy(32) || Ty->isFloatTy() || Ty->isPointerTy();
    };
    if (SrcBits == 32 && DstBits == 32 && SupportedScalar(SrcTy) &&
        SupportedScalar(DstTy)) {
      Values[CI] = getVal(CI->getOperand(0));
      return;
    }
    fail("unsupported cast in C05 (kernel '" + MF->getFunction().getName() +
         "')");
  }
  if (isa<ICmpInst>(I)) {
    // Consumed by the branch predicate emitter.
    return;
  }
  if (isa<AllocaInst>(I))
    fail("stack alloca remains after promotion; frame-index stack frames are "
         "not supported in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  fail("unsupported instruction '" + Twine(I.getOpcodeName()) +
       "' in C05 (kernel '" + MF->getFunction().getName() + "')");
}

void KGPUISel::selectBlock(BasicBlock &BB) {
  for (Instruction &I : BB) {
    if (I.isTerminator())
      break;
    if (isa<PHINode>(I))
      fail("PHI nodes are not supported in C05 (kernel '" +
           MF->getFunction().getName() + "')");
    selectInstruction(I);
  }
}

bool KGPUISel::isVoidReturn(BasicBlock &BB) {
  ReturnInst *RI = dyn_cast<ReturnInst>(BB.getTerminator());
  return RI && !RI->getReturnValue();
}

bool KGPUISel::isBodyBlock(BasicBlock *B, BasicBlock *Join) {
  BranchInst *BI = dyn_cast<BranchInst>(B->getTerminator());
  if (!BI || !BI->isUnconditional())
    return false;
  return BI->getSuccessor(0) == Join;
}

void KGPUISel::selectKernel(Function &F) {
  BasicBlock &Entry = F.getEntryBlock();
  for (BasicBlock &BB : F) {
    if (BB.empty() || !BB.getTerminator())
      fail("malformed basic block in kernel '" + F.getName() + "'");
    if (isa<PHINode>(BB.front()))
      fail("PHI nodes are not supported in C05 (kernel '" + F.getName() + "')");
  }
  BranchInst *BI = dyn_cast<BranchInst>(Entry.getTerminator());
  if (!BI) {
    if (!isVoidReturn(Entry))
      fail("unsupported terminator in kernel '" + F.getName() + "'");
    selectBlock(Entry);
    emitExit();
    return;
  }
  if (BI->isUnconditional()) {
    BasicBlock *Succ = BI->getSuccessor(0);
    if (Succ == &Entry)
      fail("loops are not supported in C05 (kernel '" + F.getName() + "')");
    selectBlock(Entry);
    if (!isVoidReturn(*Succ))
      fail("unsupported control flow after unconditional branch in kernel '" +
           F.getName() + "'");
    selectBlock(*Succ);
    emitExit();
    return;
  }
  if (!BI->isConditional())
    fail("unsupported branch in kernel '" + F.getName() + "'");
  BasicBlock *T = BI->getSuccessor(0);
  BasicBlock *F5 = BI->getSuccessor(1);
  if (T == F5 || T == &Entry || F5 == &Entry)
    fail("unsupported CFG in C05 (kernel '" + F.getName() + "')");
  BasicBlock *Body = nullptr;
  BasicBlock *Join = nullptr;
  bool Invert = false;
  if (isBodyBlock(T, F5)) {
    Body = T;
    Join = F5;
    Invert = false;
  } else if (isBodyBlock(F5, T)) {
    Body = F5;
    Join = T;
    Invert = true;
  } else {
    fail("unsupported CFG in C05; only straight-line or a single if-then "
         "diamond is supported (kernel '" +
         F.getName() + "')");
  }
  if (!isVoidReturn(*Join))
    fail("unsupported join terminator in C05 (kernel '" + F.getName() + "')");
  if (F.size() != 3)
    fail("unsupported CFG complexity in C05 (kernel '" + F.getName() + "')");
  for (Instruction &I : Entry) {
    if (I.isTerminator())
      break;
    if (isa<PHINode>(I))
      fail("PHI nodes are not supported in C05 (kernel '" + F.getName() + "')");
    selectInstruction(I);
  }
  Value *Cond = BI->getCondition();
  ICmpInst *Cmp = dyn_cast<ICmpInst>(Cond);
  if (!Cmp)
    fail("conditional branch condition must be an integer comparison in C05 "
         "(kernel '" +
         F.getName() + "')");
  emitComparePredicate(Cmp);
  GuardReg = KGPU::P0;
  GuardInv = Invert ? 1 : 0;
  selectBlock(*Body);
  GuardReg = KGPU::PT;
  GuardInv = 0;
  selectBlock(*Join);
  emitExit();
}

bool KGPUISel::runOnMachineFunction(MachineFunction &MFn) {
  MF = &MFn;
  Function &F = MF->getFunction();
  TII = static_cast<const KGPUInstrInfo *>(
      MF->getSubtarget().getInstrInfo());
  MRI = &MF->getRegInfo();

  // Codegen runs on the whole module, but C05 emits one kernel entry per file.
  // Non-selected functions (other kernels and device helper definitions) get a
  // trivial valid machine function that the AsmPrinter omits.
  const Function *Selected = getFirstKGPUFunction(*F.getParent());
  if (Selected != &F) {
    MBB = MF->CreateMachineBasicBlock();
    MF->push_back(MBB);
    GuardReg = KGPU::PT;
    GuardInv = 0;
    emitExit();
    return true;
  }

  if (F.arg_size() != 0)
    fail("kernel '" + F.getName() +
         "' still has formal arguments; C04 kernel parameter lowering must "
         "run before C05 code generation");
  MBB = MF->CreateMachineBasicBlock();
  MF->push_back(MBB);
  GuardReg = KGPU::PT;
  GuardInv = 0;
  Values.clear();
  Addrs.clear();
  selectKernel(F);
  return true;
}

} // namespace llvm

char KGPUISel::ID = 0;
INITIALIZE_PASS(KGPUISel, "kgpu-isel", "KGPU instruction selection", false,
                false)
