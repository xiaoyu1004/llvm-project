//===-- KGPUISel.cpp - KGPU Instruction Selection -------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// IR-to-machine instruction selection for KGPU kernels. Supports straight-line
// integer/float kernels and a single if-then diamond lowered to predication.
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

#include <functional>

using namespace llvm;

namespace llvm {

FunctionPass *createKGPUISelPass() { return new KGPUISel(); }

KGPUISel::KGPUISel() : MachineFunctionPass(ID) {}

void KGPUISel::fail(const Twine &Msg) const {
  report_fatal_error("KGPU: " + Msg, false);
}

bool KGPUISel::isGuarded() const {
  return GuardReg != KGPU::PT || GuardInv != 0;
}

Register KGPUISel::newGPR() {
  return MRI->createVirtualRegister(&KGPU::GPR32RegClass);
}

Register KGPUISel::newUR() {
  return MRI->createVirtualRegister(&KGPU::UR32RegClass);
}

Register KGPUISel::newPred(bool Uniform) {
  return MRI->createVirtualRegister(Uniform ? &KGPU::UPREDRegClass
                                            : &KGPU::PREDRegClass);
}

MachineInstrBuilder KGPUISel::startMI(unsigned Opcode) {
  return BuildMI(*MBB, MBB->end(), CurrentDebugLoc, TII->get(Opcode));
}

void KGPUISel::addGuard(MachineInstrBuilder &MIB) {
  MIB.addReg(GuardReg);
  MIB.addImm(GuardInv);
}

void KGPUISel::addUniformGuard(MachineInstrBuilder &MIB) {
  MIB.addReg(KGPU::UPT);
  MIB.addImm(0);
}

void KGPUISel::emitExit() {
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
  Register SavedGuard = GuardReg;
  int64_t SavedInv = GuardInv;
  if (CFGMode == CFGState) {
    GuardReg = KGPU::PT;
    GuardInv = 0;
  }
  auto Restore = [&]() {
    GuardReg = SavedGuard;
    GuardInv = SavedInv;
  };
  Register Dst = newGPR();
  if (Val <= 0x7FFFFF || Val >= 0xFF800000) {
    emitMOVImm(Dst, Val & 0xFFFFFF, /*ZExt=*/false);
    Restore();
    return Dst;
  }
  if (Val <= 0xFFFFFF) {
    emitMOVImm(Dst, Val, /*ZExt=*/true);
    Restore();
    return Dst;
  }
  Register RLo = newGPR();
  emitMOVImm(RLo, Val & 0xFFFF, /*ZExt=*/false);
  MachineInstrBuilder MIB = startMI(KGPU::MOVHI);
  MIB.addReg(Dst, RegState::Define);
  MIB.addReg(RLo);
  MIB.addImm(static_cast<int64_t>((Val >> 16) & 0xFFFF));
  addGuard(MIB);
  Restore();
  return Dst;
}

Register KGPUISel::materializeURConst(uint32_t Val) {
  Register Dst = newUR();
  if (Val <= 0x7FFFFF || Val >= 0xFF800000) {
    MachineInstrBuilder MIB = startMI(KGPU::UMOVI);
    MIB.addReg(Dst, RegState::Define);
    MIB.addImm(static_cast<int64_t>(Val & 0xFFFFFF));
    MIB.addImm(0);
    addUniformGuard(MIB);
    return Dst;
  }
  {
    MachineInstrBuilder MIB = startMI(KGPU::UMOVI);
    MIB.addReg(Dst, RegState::Define);
    MIB.addImm(static_cast<int64_t>(Val & 0xFFFF));
    MIB.addImm(0);
    addUniformGuard(MIB);
  }
  Register Merged = newUR();
  MachineInstrBuilder MIB = startMI(KGPU::UMOVHI);
  MIB.addReg(Merged, RegState::Define);
  MIB.addReg(Dst);
  MIB.addImm(static_cast<int64_t>((Val >> 16) & 0xFFFF));
  addUniformGuard(MIB);
  return Merged;
}

void KGPUISel::materializeConst64(uint64_t Val, Register &Hi, Register &Lo) {
  uint32_t L = static_cast<uint32_t>(Val);
  uint32_t H = static_cast<uint32_t>(Val >> 32);
  Lo = (L == 0) ? Register(KGPU::RZ) : materializeConst(L);
  Hi = (H == 0) ? Register(KGPU::RZ) : materializeConst(H);
}

Register KGPUISel::truncate32(Register V, unsigned Bits) {
  if (Bits >= 32)
    return V;
  uint32_t Mask = (Bits >= 31) ? 0xFFFFFFFFu : ((1u << Bits) - 1u);
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::LOPI);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(V);
  MIB.addImm(static_cast<int64_t>(Mask));
  MIB.addImm(0); // AND
  addGuard(MIB);
  return D;
}

Register KGPUISel::signExtend32(Register V, unsigned Bits) {
  if (Bits >= 32)
    return V;
  unsigned Shift = 32 - Bits;
  Register T = newGPR();
  MachineInstrBuilder SH = startMI(KGPU::SHFI);
  SH.addReg(T, RegState::Define);
  SH.addReg(V);
  SH.addImm(static_cast<int64_t>(Shift));
  SH.addImm(0); // SHL
  addGuard(SH);
  Register D = newGPR();
  MachineInstrBuilder SA = startMI(KGPU::SHFI);
  SA.addReg(D, RegState::Define);
  SA.addReg(T);
  SA.addImm(static_cast<int64_t>(Shift));
  SA.addImm(2); // SHR_S32
  addGuard(SA);
  return D;
}

Register KGPUISel::extend32(Register V, unsigned FromBits, bool Signed) {
  if (FromBits >= 32)
    return V;
  return Signed ? signExtend32(V, FromBits) : truncate32(V, FromBits);
}

Register KGPUISel::predicateToGPR(const PredRef &P) {
  if (P.Reg == KGPU::PT) {
    return materializeConst(P.Neg ? 0u : 1u);
  }
  if (!P.Reg)
    fail("invalid predicate register in kernel '" +
         MF->getFunction().getName() + "'");
  Register One = materializeConst(1);
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::SEL_R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(One);
  MIB.addReg(KGPU::RZ);
  MIB.addReg(P.Reg);
  MIB.addImm(P.Neg ? 1 : 0);
  MIB.addImm(0);
  addGuard(MIB);
  return D;
}

KGPUISel::ValueRef KGPUISel::getVal(const Value *V) {
  auto It = Values.find(V);
  if (It != Values.end())
    return It->second;

  auto PIt = Preds.find(V);
  if (PIt != Preds.end()) {
    Register G = predicateToGPR(PIt->second);
    ValueRef R{G, false, Register(), false, 32};
    Values[V] = R;
    return R;
  }

  if (auto *CI = dyn_cast<ConstantInt>(V)) {
    unsigned BW = CI->getBitWidth();
    if (BW == 1) {
      uint32_t Val = CI->isZero() ? 0u : 1u;
      ValueRef R{materializeConst(Val), false, Register(), false, 32};
      Values[V] = R;
      return R;
    }
    if (BW <= 32) {
      uint32_t Val = static_cast<uint32_t>(CI->getZExtValue());
      ValueRef R{materializeConst(Val), false, Register(), false, BW};
      Values[V] = R;
      return R;
    }
    if (BW == 64) {
      Register Lo, Hi;
      materializeConst64(CI->getZExtValue(), Hi, Lo);
      ValueRef R{Lo, false, Hi, true, 64};
      Values[V] = R;
      return R;
    }
    fail("unsupported integer constant width " + Twine(BW) +
         " in kernel '" + MF->getFunction().getName() + "'");
  }
  if (auto *CF = dyn_cast<ConstantFP>(V)) {
    if (!CF->getType()->isFloatTy())
      fail("unsupported floating-point constant width in kernel '" +
           MF->getFunction().getName() + "'");
    uint32_t Bits = static_cast<uint32_t>(
        CF->getValueAPF().bitcastToAPInt().getZExtValue());
    ValueRef R{materializeConst(Bits), false, Register(), false, 32};
    Values[V] = R;
    return R;
  }
  if (isa<ConstantPointerNull>(V)) {
    ValueRef R{materializeConst(0), false, Register(), false, 32};
    Values[V] = R;
    return R;
  }
  if (isa<UndefValue>(V) || isa<PoisonValue>(V)) {
    Type *Ty = V->getType();
    unsigned BW = Ty->isIntegerTy() ? Ty->getIntegerBitWidth() : 32;
    if (BW == 64) {
      ValueRef R{Register(KGPU::RZ), false, Register(KGPU::RZ), true, 64};
      Values[V] = R;
      return R;
    }
    ValueRef R{materializeConst(0), false, Register(), false, BW};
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
          B.addImm(0);
          addGuard(B);
          Cur = Sum;
        }
        if (A.Offset != 0) {
          Register C =
              materializeConst(static_cast<uint32_t>(A.Offset));
          Register Sum = newGPR();
          MachineInstrBuilder B = startMI(KGPU::IADD3_R);
          B.addReg(Sum, RegState::Define);
          B.addReg(Cur);
          B.addReg(C);
          B.addReg(KGPU::RZ);
          B.addImm(0);
          addGuard(B);
          Cur = Sum;
        }
        ValueRef R{Cur, false, Register(), false, 32};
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
        B.addImm(0);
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
        B.addImm(0);
        addGuard(B);
        Cur = Sum;
      }
      ValueRef R{Cur, false, Register(), false, 32};
      Values[V] = R;
      return R;
    }
  }
  if (auto *I = dyn_cast<Instruction>(V)) {
    if (!I->isTerminator()) {
      bool Saved = ForceNoDefer;
      ForceNoDefer = true;
      selectInstruction(const_cast<Instruction &>(*I));
      ForceNoDefer = Saved;
      It = Values.find(V);
      if (It != Values.end())
        return It->second;
    }
  }

  fail("value has no selected KGPU register in kernel '" +
       MF->getFunction().getName() + "'");
  return ValueRef{};
}

KGPUISel::ValueRef KGPUISel::getVal32(const Value *V, bool Signed) {
  ValueRef R = getVal(V);
  if (R.Is64)
    fail("unexpected 64-bit operand in 32-bit operation in kernel '" +
         MF->getFunction().getName() + "'");
  if (R.Bits == 32)
    return R;
  Register G = R.Uniform ? asGPRVal(R) : R.Reg;
  Register E = extend32(G, R.Bits, Signed);
  return ValueRef{E, false, Register(), false, 32};
}

Register KGPUISel::asGPRVal(const ValueRef &R) {
  if (!R.Uniform)
    return R.Reg;
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::UR2R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(R.Reg);
  addGuard(MIB);
  return D;
}

Register KGPUISel::asURVal(const ValueRef &R) {
  if (R.Uniform)
    return R.Reg;
  Register D = newUR();
  MachineInstrBuilder MIB = startMI(KGPU::R2UR);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(R.Reg);
  addUniformGuard(MIB);
  return D;
}

Register KGPUISel::asGPR(const Value *V) {
  return asGPRVal(getVal(V));
}

Register KGPUISel::asUR(const Value *V) {
  return asURVal(getVal(V));
}

KGPUISel::PredRef KGPUISel::getPred(const Value *V) {
  if (CFGMode == CFGState) {
    if (auto *CI = dyn_cast<ConstantInt>(V)) {
      if (CI->getBitWidth() == 1)
        return PredRef{KGPU::PT, CI->isZero(), false};
    }
    if (V->getType()->isIntegerTy(1)) {
      auto VIt = Values.find(V);
      if (VIt != Values.end()) {
        ValueRef R = VIt->second;
        if (R.Bits == 1 || R.Bits == 32) {
          Register G = R.Uniform ? asGPRVal(R) : R.Reg;
          return emitSetpImm(G, 0, 3 /*NE*/, false);
        }
      }
    }
  }
  auto It = Preds.find(V);
  if (It != Preds.end())
    return It->second;

  if (auto *CI = dyn_cast<ConstantInt>(V)) {
    if (CI->getBitWidth() == 1) {
      PredRef P{KGPU::PT, CI->isZero(), false};
      Preds[V] = P;
      return P;
    }
  }
  if (auto *Cmp = dyn_cast<ICmpInst>(V)) {
    PredRef P = emitCompare(Cmp->getOperand(0), Cmp->getOperand(1),
                            Cmp->getPredicate());
    Preds[Cmp] = P;
    return P;
  }
  if (auto *Cmp = dyn_cast<FCmpInst>(V)) {
    PredRef P = emitFCmp(Cmp->getOperand(0), Cmp->getOperand(1),
                         Cmp->getPredicate());
    Preds[Cmp] = P;
    return P;
  }
  if (auto *BO = dyn_cast<BinaryOperator>(V)) {
    if (BO->getType()->isIntegerTy(1)) {
      PredRef A = getPred(BO->getOperand(0));
      PredRef B = getPred(BO->getOperand(1));
      PredRef R;
      switch (BO->getOpcode()) {
      case Instruction::And:
      case Instruction::Mul:
        R = combinePreds(A, B, 0);
        break;
      case Instruction::Or:
        R = combinePreds(A, B, 1);
        break;
      case Instruction::Xor:
      case Instruction::Add:
      case Instruction::Sub:
        if (B.Reg == KGPU::PT) {
          R = A;
          if (!B.Neg)
            R.Neg = !R.Neg;
        } else if (A.Reg == KGPU::PT) {
          R = B;
          if (!A.Neg)
            R.Neg = !R.Neg;
        } else {
          R = combinePreds(A, B, 2);
        }
        break;
      default:
        fail("unsupported i1 binary operator in kernel '" +
             MF->getFunction().getName() + "'");
      }
      Preds[BO] = R;
      return R;
    }
  }
  if (auto *Tr = dyn_cast<TruncInst>(V)) {
    if (Tr->getType()->isIntegerTy(1)) {
      ValueRef Src = getVal32(Tr->getOperand(0), false);
      Register Masked = truncate32(Src.Reg, 1);
      PredRef P = emitSetpImm(Masked, 0, 3 /*NE*/, false);
      Preds[Tr] = P;
      return P;
    }
  }
  if (auto *SI = dyn_cast<SelectInst>(V)) {
    if (SI->getType()->isIntegerTy(1)) {
      PredRef C = getPred(SI->getCondition());
      PredRef T = getPred(SI->getTrueValue());
      PredRef F = getPred(SI->getFalseValue());
      Register Tv = predicateToGPR(T);
      Register Fv = predicateToGPR(F);
      Register R = emitSel(Tv, Fv, false, C);
      PredRef P = emitSetpImm(R, 0, 3 /*NE*/, false);
      Preds[SI] = P;
      return P;
    }
  }
  auto VIt = Values.find(V);
  if (VIt != Values.end()) {
    ValueRef R = VIt->second;
    if (R.Bits == 1 || R.Bits == 32) {
      Register G = R.Uniform ? asGPRVal(R) : R.Reg;
      PredRef P = emitSetpImm(G, 0, 3 /*NE*/, false);
      Preds[V] = P;
      return P;
    }
  }
  fail("value is not a supported predicate in kernel '" +
       MF->getFunction().getName() + "'");
  return PredRef{};
}

void KGPUISel::selectGEP(GetElementPtrInst *GEP) {
  Value *BasePtr = GEP->getPointerOperand();
  bool IsSharedBase = false;
  if (auto *GV = dyn_cast<GlobalVariable>(BasePtr))
    IsSharedBase = GV->getAddressSpace() == 3;
  else if (isa<ConstantExpr>(BasePtr)) {
    Register DummyB;
    int64_t DummyO = 0;
    IsSharedBase = resolveConstPtr(BasePtr, DummyB, DummyO);
  }
  if (GEP->getNumIndices() != 1 || IsSharedBase) {
    // General GEP path: shared globals and multi-index array addressing.
    AddrRef Base;
    if (auto *BG = dyn_cast<GetElementPtrInst>(BasePtr)) {
      auto It = Addrs.find(BG);
      if (It == Addrs.end()) {
        selectGEP(BG);
        It = Addrs.find(BG);
      }
      if (It == Addrs.end())
        fail("failed to resolve base GEP in kernel '" +
             MF->getFunction().getName() + "'");
      Base = It->second;
    } else {
      Register CB = KGPU::RZ;
      int64_t COff = 0;
      if (resolveConstPtr(BasePtr, CB, COff)) {
        Register BaseR = COff == 0
                             ? Register(KGPU::RZ)
                             : materializeConst(static_cast<uint32_t>(COff));
        Base = AddrRef{BaseR, false, 0, 0, true};
      } else {
        ValueRef B = getVal(BasePtr);
        Base = AddrRef{B.Reg, B.Uniform, 0, 0, true};
      }
    }
    Register Addr;
    if (Base.Uniform) {
      Addr = newGPR();
      MachineInstrBuilder U = startMI(KGPU::UR2R);
      U.addReg(Addr, RegState::Define);
      U.addReg(Base.Base);
      addGuard(U);
    } else {
      Addr = Base.Base;
    }
    auto AddRegToAddr = [&](Register Reg) {
      Register Sum = newGPR();
      MachineInstrBuilder Bld = startMI(KGPU::IADD3_R);
      Bld.addReg(Sum, RegState::Define);
      Bld.addReg(Addr);
      Bld.addReg(Reg);
      Bld.addReg(KGPU::RZ);
      Bld.addImm(0);
      addGuard(Bld);
      Addr = Sum;
    };
    if (Base.Index)
      AddRegToAddr(Base.Index);

    const DataLayout &DL = MF->getDataLayout();
    Type *CurTy = GEP->getSourceElementType();
    int64_t ConstOff = Base.Offset;
    for (unsigned I = 0; I < GEP->getNumIndices(); ++I) {
      Value *Idx = GEP->getOperand(I + 1);
      uint64_t Stride = 0;
      if (I == 0) {
        Stride = DL.getTypeAllocSize(CurTy).getFixedValue();
        if (isa<StructType>(CurTy)) {
          auto *CI = dyn_cast<ConstantInt>(Idx);
          if (!CI || CI->getZExtValue() != 0)
            fail("unsupported struct GEP index in kernel '" +
                 MF->getFunction().getName() + "'");
          continue;
        }
      } else if (auto *AT = dyn_cast<ArrayType>(CurTy)) {
        Type *ElemTy = AT->getElementType();
        Stride = DL.getTypeAllocSize(ElemTy).getFixedValue();
        CurTy = ElemTy;
      } else if (auto *VT = dyn_cast<FixedVectorType>(CurTy)) {
        Type *ElemTy = VT->getElementType();
        Stride = DL.getTypeAllocSize(ElemTy).getFixedValue();
        CurTy = ElemTy;
      } else if (auto *ST = dyn_cast<StructType>(CurTy)) {
        auto *CI = dyn_cast<ConstantInt>(Idx);
        if (!CI)
          fail("dynamic struct field index in GEP is not supported in kernel '" +
               MF->getFunction().getName() + "'");
        unsigned Field = static_cast<unsigned>(CI->getZExtValue());
        const StructLayout *SL = DL.getStructLayout(ST);
        ConstOff += static_cast<int64_t>(SL->getElementOffset(Field));
        CurTy = ST->getElementType(Field);
        continue;
      } else {
        CurTy = GEP->getSourceElementType();
        Stride = 0;
      }
      if (auto *CI = dyn_cast<ConstantInt>(Idx)) {
        int64_t C = CI->getSExtValue();
        ConstOff += C * static_cast<int64_t>(Stride);
        continue;
      }
      if (Stride == 0)
        fail("unsupported GEP index type in kernel '" +
             MF->getFunction().getName() + "'");
      ValueRef IV = getVal32(Idx, false);
      Register IdxReg = asGPRVal(IV);
      if ((Stride & (Stride - 1)) == 0) {
        unsigned Shift = 0;
        uint64_t T = Stride;
        while (T > 1) {
          T >>= 1;
          ++Shift;
        }
        if (Shift != 0) {
          Register Scaled = newGPR();
          MachineInstrBuilder MIB = startMI(KGPU::SHFI);
          MIB.addReg(Scaled, RegState::Define);
          MIB.addReg(IdxReg);
          MIB.addImm(Shift);
          MIB.addImm(0);
          addGuard(MIB);
          IdxReg = Scaled;
        }
      } else {
        ValueRef SV = emitMul32(ValueRef{IdxReg, false, Register(), false, 32},
                                ValueRef{materializeConst(
                                             static_cast<uint32_t>(Stride)),
                                         false, Register(), false, 32},
                                false, false);
        IdxReg = asGPRVal(SV);
      }
      AddRegToAddr(IdxReg);
    }
    Addrs[GEP] = AddrRef{Addr, false, 0, ConstOff, true};
    return;
  }
  if (GEP->getNumIndices() != 1)
    fail("GEP with multiple indices is not supported in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  Type *SrcTy = GEP->getSourceElementType();
  uint64_t ElemSize =
      MF->getDataLayout().getTypeAllocSize(SrcTy).getFixedValue();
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

  ValueRef IV = getVal(IdxV);
  if (IV.Is64)
    fail("64-bit GEP index is not supported in C07 (kernel '" +
         MF->getFunction().getName() + "')");
  Register IdxR = IV.Uniform ? asGPRVal(IV) : IV.Reg;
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
      B.addImm(0);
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
    B.addImm(0);
    addGuard(B);
    Cur = Sum;
  }
  Register Sum = newGPR();
  MachineInstrBuilder B = startMI(KGPU::IADD3_R);
  B.addReg(Sum, RegState::Define);
  B.addReg(Cur);
  B.addReg(IdxR);
  B.addReg(KGPU::RZ);
  B.addImm(0);
  addGuard(B);
  Addrs[GEP] = AddrRef{Sum, false, 0, Base.Offset, true};
}

KGPUISel::AddrRef KGPUISel::resolvePointer(Value *Ptr) {
  {
    Register CB = KGPU::RZ;
    int64_t COff = 0;
    if (resolveConstPtr(Ptr, CB, COff)) {
      Register BaseR = COff == 0
                           ? Register(KGPU::RZ)
                           : materializeConst(static_cast<uint32_t>(COff));
      return AddrRef{BaseR, false, 0, 0, true};
    }
  }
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
  addUniformGuard(MIB);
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
    if (CI->getType()->isIntegerTy(32) || CI->getType()->isIntegerTy(64))
      Values[CI] = getVal(CI->getArgOperand(0));
    return;
  }
  if (Name == "llvm.kgpu.param.load.i32") {
    Register D = newUR();
    selectParamLoad(CI, D);
    Values[CI] = ValueRef{D, true, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.barrier") {
    if (GuardReg != KGPU::PT || GuardInv != 0)
      fail("barrier inside a predicated region is not supported in kernel '" +
           MF->getFunction().getName() + "'");
    MachineInstrBuilder MIB = startMI(KGPU::BAR_SYNC);
    MIB.addImm(0); // bar 0, count 0 (all CTA warps)
    MIB.addReg(KGPU::UPT);
    MIB.addImm(0);
    return;
  }
  if (Name == "llvm.kgpu.smem.keep")
    return;
  if (Name == "llvm.kgpu.mbar.init" ||
      Name == "llvm.kgpu.mbar.arrive" ||
      Name == "llvm.kgpu.mbar.wait" || Name == "llvm.kgpu.tma.load" ||
      Name == "llvm.kgpu.tma.store" || Name == "llvm.kgpu.umma" ||
      Name == "llvm.kgpu.setmaxreg" ||
      Name == "llvm.kgpu.tmem.load32" ||
      Name == "llvm.kgpu.tmem.store32" ||
      Name == "llvm.kgpu.tmem.load128" ||
      Name == "llvm.kgpu.tmem.store128") {
    auto ConstArg = [&](unsigned I, const char *What) -> uint64_t {
      auto *C = dyn_cast<ConstantInt>(CI->getArgOperand(I));
      if (!C)
        fail(Twine("KGPU ") + What +
             " requires a constant argument in kernel '" +
             MF->getFunction().getName() + "'");
      return C->getZExtValue();
    };
    auto ToUR = [&](Value *V) -> Register {
      if (auto *C = dyn_cast<ConstantInt>(V))
        return materializeURConst(static_cast<uint32_t>(C->getZExtValue()));
      return asURVal(getVal(V));
    };
    if (Name == "llvm.kgpu.mbar.init") {
      uint64_t Id = ConstArg(0, "MBAR.INIT") & 7;
      uint64_t Count = ConstArg(1, "MBAR.INIT") & 0x1FF;
      MachineInstrBuilder MIB = startMI(KGPU::MBAR_INIT);
      MIB.addImm(static_cast<int64_t>(Id | (Count << 3)));
      addUniformGuard(MIB);
      return;
    }
    if (Name == "llvm.kgpu.mbar.arrive") {
      uint64_t Id = ConstArg(0, "MBAR.ARRIVE") & 7;
      MachineInstrBuilder MIB = startMI(KGPU::MBAR_ARRIVE);
      MIB.addImm(static_cast<int64_t>(Id));
      addUniformGuard(MIB);
      return;
    }
    if (Name == "llvm.kgpu.mbar.wait") {
      if (GuardReg != KGPU::PT || GuardInv != 0)
        fail("MBAR.WAIT inside predicated region is not supported");
      uint64_t Id = ConstArg(0, "MBAR.WAIT") & 7;
      Value *Phase = CI->getArgOperand(1);
      Register PhaseUR = Register(KGPU::URZ);
      if (auto *C = dyn_cast<ConstantInt>(Phase))
        PhaseUR = (C->getZExtValue() & 1) ? materializeURConst(1)
                                          : Register(KGPU::URZ);
      else
        PhaseUR = asURVal(getVal(Phase));
      MachineInstrBuilder MIB = startMI(KGPU::MBAR_WAIT);
      MIB.addImm(static_cast<int64_t>(Id));
      MIB.addReg(PhaseUR);
      addUniformGuard(MIB);
      return;
    }
    if (Name == "llvm.kgpu.tma.load" || Name == "llvm.kgpu.tma.store") {
      if (GuardReg != KGPU::PT || GuardInv != 0)
        fail("UTMA inside predicated region is not supported");
      uint64_t Smem = ConstArg(0, "UTMA") & 0x7FF;
      Register Addr = ToUR(CI->getArgOperand(1));
      Register Stride = ToUR(CI->getArgOperand(2));
      Register Box = ToUR(CI->getArgOperand(3));
      MachineInstrBuilder MIB =
          startMI(Name.ends_with(".load") ? KGPU::UTMA_LD : KGPU::UTMA_ST);
      MIB.addImm(static_cast<int64_t>(Smem));
      MIB.addReg(Addr);
      MIB.addReg(Stride);
      MIB.addReg(Box);
      addUniformGuard(MIB);
      return;
    }
    if (Name == "llvm.kgpu.umma") {
      if (GuardReg != KGPU::PT || GuardInv != 0)
        fail("UMMA inside predicated region is not supported");
      uint64_t Tmem = ConstArg(0, "UMMA") & 1;
      uint64_t RowA = ConstArg(1, "UMMA") & 0x7FF;
      uint64_t RowB = ConstArg(2, "UMMA") & 0x7FF;
      uint64_t Mbar = ConstArg(3, "UMMA") & 7;
      uint64_t Flags = ConstArg(4, "UMMA") & 7;
      MachineInstrBuilder MIB = startMI(KGPU::UMMA);
      MIB.addImm(static_cast<int64_t>(Tmem));
      MIB.addImm(static_cast<int64_t>(RowA));
      MIB.addImm(static_cast<int64_t>(RowB));
      MIB.addImm(static_cast<int64_t>(Mbar));
      MIB.addImm(static_cast<int64_t>(Flags));
      addUniformGuard(MIB);
      return;
    }
    if (Name == "llvm.kgpu.setmaxreg") {
      if (GuardReg != KGPU::PT || GuardInv != 0)
        fail("SETMAXREG inside predicated region is not supported");
      uint64_t Inc = ConstArg(0, "SETMAXREG") & 1;
      uint64_t Target = ConstArg(1, "SETMAXREG") & 0xFFFF;
      MachineInstrBuilder MIB = startMI(KGPU::SETMAXREG);
      MIB.addImm(static_cast<int64_t>(Target));
      MIB.addImm(static_cast<int64_t>(Inc));
      addUniformGuard(MIB);
      return;
    }
    if (Name == "llvm.kgpu.tmem.load32" ||
        Name == "llvm.kgpu.tmem.store32") {
      if (GuardReg != KGPU::PT || GuardInv != 0)
        fail("TMEM .32 access inside predicated region is not supported");
      bool IsStore = Name.ends_with(".store32");
      uint64_t Imm16 = ConstArg(IsStore ? 2 : 1, "TMEM.32") & 0xFFFF;
      if (!IsStore) {
        Value *Coord = CI->getArgOperand(0);
        Register Base = asGPRVal(getVal32(Coord, false));
        Register Dst = newGPR();
        MachineInstrBuilder MIB = startMI(KGPU::LDTM32);
        MIB.addReg(Dst, RegState::Define);
        MIB.addReg(Base);
        MIB.addImm(static_cast<int64_t>(Imm16));
        addGuard(MIB);
        Values[CI] = ValueRef{Dst, false, Register(), false, 32};
        return;
      }
      Value *Val = CI->getArgOperand(0);
      Value *Coord = CI->getArgOperand(1);
      Register ValR = asGPRVal(getVal32(Val, false));
      Register Base = asGPRVal(getVal32(Coord, false));
      MachineInstrBuilder MIB = startMI(KGPU::STTM32);
      MIB.addReg(ValR);
      MIB.addReg(Base);
      MIB.addImm(static_cast<int64_t>(Imm16));
      addGuard(MIB);
      return;
    }
    if (Name == "llvm.kgpu.tmem.load128" ||
        Name == "llvm.kgpu.tmem.store128") {
      if (GuardReg != KGPU::PT || GuardInv != 0)
        fail("TMEM .128 access inside predicated region is not supported");
      Value *Ptr = CI->getArgOperand(0);
      Value *Coord = CI->getArgOperand(1);
      uint64_t Imm16 = ConstArg(2, "TMEM.128") & 0xFFFF;
      Register Base = asGPRVal(getVal32(Ptr, false));
      Register CoordUR = ToUR(Coord);
      if (Name == "llvm.kgpu.tmem.load128") {
        MachineInstrBuilder L = startMI(KGPU::LDTM128);
        L.addReg(CoordUR);
        L.addImm(static_cast<int64_t>(Imm16));
        addUniformGuard(L);
        for (unsigned I = 0; I != 4; ++I) {
          MachineInstrBuilder S = startMI(KGPU::STG_SZ);
          S.addReg(Register(KGPU::R120 + I));
          S.addReg(Base);
          S.addImm(static_cast<int64_t>(I * 4));
          S.addImm(4);
          addGuard(S);
        }
      } else {
        for (unsigned I = 0; I != 4; ++I) {
          MachineInstrBuilder Ld = startMI(KGPU::LDG_SZ);
          Ld.addReg(Register(KGPU::R120 + I), RegState::Define);
          Ld.addReg(Base);
          Ld.addImm(static_cast<int64_t>(I * 4));
          Ld.addImm(4);
          addGuard(Ld);
        }
        MachineInstrBuilder S = startMI(KGPU::STTM128);
        S.addReg(CoordUR);
        S.addImm(static_cast<int64_t>(Imm16));
        addUniformGuard(S);
      }
      return;
    }
  }
  if (Name.starts_with("llvm.kgpu.vote.")) {
    Value *PredArg = CI->getArgOperand(1);
    PredRef P;
    if (auto *C = dyn_cast<ConstantInt>(PredArg))
      P = PredRef{KGPU::PT, C->isZero(), false};
    else {
      ValueRef PV = getVal32(PredArg, false);
      P = emitSetpImm(asGPRVal(PV), 0, 3 /*NE*/, false);
    }
    unsigned Sub = Name.ends_with(".all") ? 1
                   : Name.ends_with(".eq") ? 2
                                           : 0;
    Register Ur = newUR();
    Register Up = newPred(true);
    Register VoteGuard = KGPU::UPT;
    if (CFGMode == CFGState &&
        (GuardReg != KGPU::PT || GuardInv != 0)) {
      Register AnyUr = newUR();
      Register AnyUp = newPred(true);
      MachineInstrBuilder Any = startMI(KGPU::VOTEU_R);
      Any.addReg(AnyUr, RegState::Define);
      Any.addReg(AnyUp, RegState::Define);
      Any.addReg(GuardReg);
      Any.addImm(GuardInv ? 1 : 0);
      Any.addImm(0);
      Any.addReg(KGPU::UPT);
      Any.addImm(0);
      VoteGuard = AnyUp;
    }
    MachineInstrBuilder MIB = startMI(KGPU::VOTEU_R);
    MIB.addReg(Ur, RegState::Define);
    MIB.addReg(Up, RegState::Define);
    MIB.addReg(P.Reg);
    MIB.addImm(P.Neg ? 1 : 0);
    MIB.addImm(Sub);
    MIB.addReg(VoteGuard);
    MIB.addImm(0);
    Register Ballot = newGPR();
    MachineInstrBuilder UR = startMI(KGPU::UR2R);
    UR.addReg(Ballot, RegState::Define);
    UR.addReg(Ur);
    addGuard(UR);
    if (Name.ends_with(".ballot")) {
      Values[CI] = ValueRef{Ballot, false, Register(), false, 32};
      return;
    }
    ValueRef MaskV = getVal32(CI->getArgOperand(0), false);
    Register MaskR = asGPRVal(MaskV);
    PredRef ResP;
    if (Name.ends_with(".any"))
      ResP = emitSetpImm(Ballot, 0, 3 /*NE*/, false);
    else if (Name.ends_with(".all"))
      ResP = emitSetp(Ballot, MaskR, false, 2 /*EQ*/, false);
    else {
      PredRef PZero = emitSetpImm(Ballot, 0, 2 /*EQ*/, false);
      PredRef PAll = emitSetp(Ballot, MaskR, false, 2 /*EQ*/, false);
      ResP = combinePreds(PZero, PAll, 1 /*OR*/);
    }
    Register Res = predicateToGPR(ResP);
    Values[CI] = ValueRef{Res, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.shfl.i32") {
    auto *WidthC = dyn_cast<ConstantInt>(CI->getArgOperand(3));
    auto *ModeC = dyn_cast<ConstantInt>(CI->getArgOperand(4));
    if (!WidthC || !ModeC)
      fail("shfl width/mode must be constant in kernel '" +
           MF->getFunction().getName() + "'");
    uint32_t Width = static_cast<uint32_t>(WidthC->getZExtValue());
    uint32_t Mode = static_cast<uint32_t>(ModeC->getZExtValue());
    if (Width < 2 || Width > 32 || (Width & (Width - 1)) || Mode > 3)
      fail("unsupported shfl width/mode in kernel '" +
           MF->getFunction().getName() + "'");
    Value *ValIR = CI->getArgOperand(1);
    Value *SrcIR = CI->getArgOperand(2);
    if (Width == 32) {
      ValueRef VV = getVal32(ValIR, false);
      Register Src = asGPRVal(VV);
      Register Lane;
      if (auto *SC = dyn_cast<ConstantInt>(SrcIR))
        Lane = materializeConst(
            static_cast<uint32_t>(SC->getZExtValue()) & 31u);
      else {
        ValueRef SV = getVal32(SrcIR, false);
        Lane = asGPRVal(SV);
      }
      Register D = emitShflInsn(Mode, Src, Lane);
      Values[CI] = ValueRef{D, false, Register(), false, 32};
    } else {
      Values[CI] = emitShflGeneric(ValIR, SrcIR, Width, Mode);
    }
    return;
  }
  if (Name == "llvm.kgpu.read.tid.x") {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::S2R);
    MIB.addReg(D, RegState::Define);
    MIB.addImm(0x05); // SR_TID_X
    addGuard(MIB);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.read.smid") {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::S2R);
    MIB.addReg(D, RegState::Define);
    MIB.addImm(0x06); // SR_SMID
    addGuard(MIB);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.read.warpid") {
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::S2UR);
    MIB.addReg(D, RegState::Define);
    MIB.addImm(0x01); // SR_WARPID
    addUniformGuard(MIB);
    Values[CI] = ValueRef{D, true, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.membar.gpu" || Name == "llvm.kgpu.membar.cta") {
    MachineInstrBuilder MIB = startMI(KGPU::MEMBAR);
    MIB.addImm(Name.ends_with(".gpu") ? 1 : 0);
    MIB.addReg(KGPU::UPT);
    MIB.addImm(0);
    return;
  }
  if (Name == "llvm.kgpu.read.ctaid.x" || Name == "llvm.kgpu.read.ctaid.y" ||
      Name == "llvm.kgpu.read.ctaid.z") {
    unsigned Sr =
        Name.ends_with(".y") ? 0x03 : (Name.ends_with(".z") ? 0x04 : 0x02);
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::S2UR);
    MIB.addReg(D, RegState::Define);
    MIB.addImm(Sr);
    addUniformGuard(MIB);
    Values[CI] = ValueRef{D, true, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.read.ntid.x") {
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::ULDC);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(KGPU::URZ);
    MIB.addImm(11);
    addUniformGuard(MIB);
    Values[CI] = ValueRef{D, true, Register(), false, 32};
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
    addUniformGuard(MIB);
    Values[CI] = ValueRef{D, true, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.read.laneid") {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::S2R);
    MIB.addReg(D, RegState::Define);
    MIB.addImm(0x00); // SR_LANEID
    addGuard(MIB);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.ctpop.i32" || Name == "llvm.ctlz.i32" ||
      Name == "llvm.cttz.i32" || Name == "llvm.bitreverse.i32") {
    unsigned Sub = 0;
    if (Name == "llvm.ctlz.i32")
      Sub = 1;
    else if (Name == "llvm.cttz.i32")
      Sub = 4;
    else if (Name == "llvm.bitreverse.i32")
      Sub = 3;
    ValueRef A = getVal32(CI->getArgOperand(0), false);
    if (A.Uniform) {
      unsigned USub = 8;
      if (Sub == 1)
        USub = 9;
      else if (Sub == 4)
        USub = 10;
      else if (Sub == 3)
        USub = 11;
      Register D = newUR();
      MachineInstrBuilder MIB = startMI(KGPU::ULOPI);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(A.Reg);
      MIB.addImm(0);
      MIB.addImm(USub);
      addUniformGuard(MIB);
      Values[CI] = ValueRef{D, true, Register(), false, 32};
      return;
    }
    Register R = asGPRVal(A);
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::BITOP);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(R);
    MIB.addImm(Sub);
    addGuard(MIB);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.bswap.i32") {
    ValueRef A = getVal32(CI->getArgOperand(0), false);
    Register R = asGPRVal(A);
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::PRMTI);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(R);
    MIB.addImm(0x0123);
    addGuard(MIB);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.fshl.i32" || Name == "llvm.fshr.i32") {
    bool Left = Name == "llvm.fshl.i32";
    ValueRef AV = getVal32(CI->getArgOperand(0), false);
    ValueRef BV = getVal32(CI->getArgOperand(1), false);
    const Value *ShiftV = CI->getArgOperand(2);
    Register A = asGPRVal(AV);
    Register B = asGPRVal(BV);
    Register Amt;
    bool HaveConst = false;
    uint32_t CAmt = 0;
    if (auto *CSI = dyn_cast<ConstantInt>(ShiftV)) {
      CAmt = static_cast<uint32_t>(CSI->getZExtValue()) & 31u;
      HaveConst = true;
    } else {
      ValueRef SV = getVal32(ShiftV, false);
      Amt = asGPRVal(SV);
      Register Masked = newGPR();
      MachineInstrBuilder M = startMI(KGPU::LOPI);
      M.addReg(Masked, RegState::Define);
      M.addReg(Amt);
      M.addImm(31);
      M.addImm(0);
      addGuard(M);
      Amt = Masked;
    }
    Register ShiftReg = Amt;
    if (HaveConst)
      ShiftReg = materializeConst(CAmt);
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::SHF_R);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(B);
    MIB.addReg(ShiftReg);
    MIB.addReg(A);
    uint64_t Sub = (Left ? 0ULL : 2ULL) | 8ULL;
    MIB.addImm(Sub);
    addGuard(MIB);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.smax.i32" || Name == "llvm.smin.i32" ||
      Name == "llvm.umax.i32" || Name == "llvm.umin.i32" ||
      Name == "llvm.smax.i16" || Name == "llvm.smin.i16" ||
      Name == "llvm.umax.i16" || Name == "llvm.umin.i16" ||
      Name == "llvm.smax.i8" || Name == "llvm.smin.i8" ||
      Name == "llvm.umax.i8" || Name == "llvm.umin.i8") {
    bool IsMax = Name.contains("max");
    bool Signed = Name.starts_with("llvm.s");
    unsigned BW = CI->getType()->getIntegerBitWidth();
    Values[CI] = emitMinMax(CI->getArgOperand(0), CI->getArgOperand(1), IsMax,
                            Signed, BW);
    return;
  }
  if (Name == "llvm.smax.i64" || Name == "llvm.smin.i64" ||
      Name == "llvm.umax.i64" || Name == "llvm.umin.i64") {
    bool IsMax = Name.contains("max");
    bool Signed = Name.starts_with("llvm.s");
    ValueRef A = getVal(CI->getArgOperand(0));
    ValueRef B = getVal(CI->getArgOperand(1));
    if (!A.Is64 || !B.Is64)
      fail("64-bit min/max operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    PredRef Cmp = emitI64Compare(A, B, Signed ? (IsMax ? ICmpInst::ICMP_SGT
                                                       : ICmpInst::ICMP_SLT)
                                              : (IsMax ? ICmpInst::ICMP_UGT
                                                       : ICmpInst::ICMP_ULT));
    Values[CI] = emitI64Select(A, B, Cmp);
    return;
  }
  if (Name == "llvm.kgpu.dp4a.s8" || Name == "llvm.kgpu.dp4a.u8s8") {
    ValueRef AV = getVal32(CI->getArgOperand(0), false);
    ValueRef BV = getVal32(CI->getArgOperand(1), false);
    ValueRef CV = getVal32(CI->getArgOperand(2), false);
    Register A = asGPRVal(AV);
    Register C = asGPRVal(CV);
    uint64_t Sub = 8ULL | (Name.ends_with("u8s8") ? 16ULL : 0ULL);
    Register D = newGPR();
    if (BV.Uniform && !AV.Uniform) {
      Register B = BV.Reg;
      MachineInstrBuilder MIB = startMI(KGPU::IMAD_UR);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(A);
      MIB.addReg(B);
      MIB.addReg(C);
      MIB.addImm(Sub | 32);
      addGuard(MIB);
    } else {
      Register B = asGPRVal(BV);
      MachineInstrBuilder MIB = startMI(KGPU::IMAD_RR);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(A);
      MIB.addReg(B);
      MIB.addReg(C);
      MIB.addImm(Sub);
      addGuard(MIB);
    }
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.prmt") {
    ValueRef AV = getVal32(CI->getArgOperand(0), false);
    if (auto *SC = dyn_cast<ConstantInt>(CI->getArgOperand(2))) {
      uint32_t Selv = static_cast<uint32_t>(SC->getZExtValue()) & 0xffff;
      if ((Selv & 0x4444u) == 0) {
        Register A = asGPRVal(AV);
        Register D = newGPR();
        MachineInstrBuilder MIB = startMI(KGPU::PRMTI);
        MIB.addReg(D, RegState::Define);
        MIB.addReg(A);
        MIB.addImm(static_cast<int64_t>(Selv));
        addGuard(MIB);
        Values[CI] = ValueRef{D, false, Register(), false, 32};
        return;
      }
    }
    ValueRef BV = getVal32(CI->getArgOperand(1), false);
    ValueRef SV = getVal32(CI->getArgOperand(2), false);
    Register A = asGPRVal(AV);
    Register B = asGPRVal(BV);
    Register D = newGPR();
    if (SV.Uniform) {
      MachineInstrBuilder MIB = startMI(KGPU::PRMT_UR);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(A);
      MIB.addReg(B);
      MIB.addReg(SV.Reg);
      addGuard(MIB);
    } else {
      MachineInstrBuilder MIB = startMI(KGPU::PRMT_R);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(A);
      MIB.addReg(B);
      MIB.addReg(SV.Reg);
      addGuard(MIB);
    }
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.fma.f32") {
    requireNativeFP("llvm.fma.f32");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Register B = asGPRVal(getVal32(CI->getArgOperand(1), false));
    Register C = asGPRVal(getVal32(CI->getArgOperand(2), false));
    Values[CI] = ValueRef{emitFFmaReg(A, B, C), false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.minnum.f32" || Name == "llvm.maxnum.f32" ||
      Name == "llvm.minimum.f32" || Name == "llvm.maximum.f32") {
    requireNativeFP("floating-point min/max");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Register B = asGPRVal(getVal32(CI->getArgOperand(1), false));
    bool IsMax = Name.contains("max");
    Register D = emitFMnmxReg(A, B, IsMax);
    if (Name.starts_with("llvm.minimum") ||
        Name.starts_with("llvm.maximum")) {
      PredRef PN = emitFPCompareReg(A, B, 7 /*NAN*/);
      Register QNaN = materializeConst(0x7fc00000u);
      D = emitSel(QNaN, D, false, PN);
    }
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.fabs.f32") {
    requireNativeFP("llvm.fabs.f32");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Values[CI] = ValueRef{emitFPAndMask(A, 0x7fffffffu), false, Register(),
                          false, 32};
    return;
  }
  if (Name == "llvm.copysign.f32") {
    requireNativeFP("llvm.copysign.f32");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Register B = asGPRVal(getVal32(CI->getArgOperand(1), false));
    Register AbsA = emitFPAndMask(A, 0x7fffffffu);
    Register SgnB = emitFPAndMask(B, 0x80000000u);
    Values[CI] = ValueRef{emitLOP3Reg(AbsA, SgnB, KGPU::RZ, 0xfc), false,
                          Register(), false, 32};
    return;
  }
  if (Name == "llvm.sqrt.f32") {
    requireNativeFP("llvm.sqrt.f32");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Values[CI] = ValueRef{emitSqrtFReg(A), false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.is.fpclass.f32") {
    auto *MaskC = dyn_cast<ConstantInt>(CI->getArgOperand(1));
    if (!MaskC)
      fail("llvm.is.fpclass mask must be constant in kernel '" +
           MF->getFunction().getName() + "'");
    PredRef P = emitFPClass(CI->getArgOperand(0),
                            static_cast<unsigned>(MaskC->getZExtValue()));
    Preds[CI] = P;
    Register G = predicateToGPR(P);
    Values[CI] = ValueRef{G, false, Register(), false, 1};
    return;
  }
  if (Name == "llvm.kgpu.mufu.f32") {
    requireNativeFP("llvm.kgpu.mufu.f32");
    auto *OpC = dyn_cast<ConstantInt>(CI->getArgOperand(1));
    if (!OpC)
      fail("mufu operation must be constant in kernel '" +
           MF->getFunction().getName() + "'");
    uint32_t Op = static_cast<uint32_t>(OpC->getZExtValue());
    if (Op > 6)
      fail("unsupported mufu operation in kernel '" +
           MF->getFunction().getName() + "'");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Values[CI] = ValueRef{emitMUFUReg(A, Op), false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.f2i.f32") {
    requireNativeFP("llvm.kgpu.f2i.f32");
    auto *UC = dyn_cast<ConstantInt>(CI->getArgOperand(1));
    auto *RC = dyn_cast<ConstantInt>(CI->getArgOperand(2));
    if (!UC || !RC)
      fail("f2i mode must be constant in kernel '" +
           MF->getFunction().getName() + "'");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Register D = emitF2IReg(A, !UC->isZero(), !RC->isZero());
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.i2f.i32") {
    requireNativeFP("llvm.kgpu.i2f.i32");
    auto *UC = dyn_cast<ConstantInt>(CI->getArgOperand(1));
    if (!UC)
      fail("i2f mode must be constant in kernel '" +
           MF->getFunction().getName() + "'");
    ValueRef X = getVal32(CI->getArgOperand(0), !UC->isZero());
    Register A = asGPRVal(X);
    Register D = emitI2FReg(A, !UC->isZero());
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.f2bf16.f32") {
    requireNativeFP("llvm.kgpu.f2bf16.f32");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Values[CI] = ValueRef{emitF2BF16Reg(A), false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.f2bf16x2.f32") {
    requireNativeFP("llvm.kgpu.f2bf16x2.f32");
    Register Lo = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Register Hi = asGPRVal(getVal32(CI->getArgOperand(1), false));
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::FP_F2BF2);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(Lo);
    MIB.addReg(Hi);
    addGuard(MIB);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.kgpu.bf16.to.f32") {
    requireNativeFP("llvm.kgpu.bf16.to.f32");
    auto *HC = dyn_cast<ConstantInt>(CI->getArgOperand(1));
    if (!HC)
      fail("bf16 extraction mode must be constant in kernel '" +
           MF->getFunction().getName() + "'");
    ValueRef X = getVal32(CI->getArgOperand(0), false);
    Register A = asGPRVal(X);
    Register D = emitBF16ToF32Reg(A, !HC->isZero());
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.fptosi.sat.i32.f32" ||
      Name == "llvm.fptoui.sat.i32.f32") {
    requireNativeFP("saturating FP-to-integer conversion");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    bool IsUnsigned = Name.contains("fptoui");
    Register D = emitF2IReg(A, IsUnsigned, /*IsRTZ=*/true);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (Name == "llvm.lrint.i32.f32" || Name == "llvm.llrint.i32.f32") {
    requireNativeFP("llrint conversion");
    Register A = asGPRVal(getVal32(CI->getArgOperand(0), false));
    Register D = emitF2IReg(A, /*IsUnsigned=*/false, /*IsRTZ=*/false);
    if (CI->getType()->isIntegerTy(64)) {
      Register Hi = emitShfImm(D, 31, 2 /*SHR_S32*/);
      Values[CI] = ValueRef{D, false, Hi, true, 64};
    } else {
      Values[CI] = ValueRef{D, false, Register(), false, 32};
    }
    return;
  }
  if (Name == "llvm.sin.f32" || Name == "llvm.cos.f32")
    fail("standard " + Name +
         " intrinsic must be lowered by the KGPU math header (use sinf/cosf); "
         "hardware MUFU.SIN/COS is exposed only through __sinf/__cosf in "
         "kernel '" + MF->getFunction().getName() + "'");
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

Register KGPUISel::addConstantOffset(Register Base, int64_t Off) {
  if (Off == 0)
    return Base;
  if (Off < INT32_MIN || Off > INT32_MAX)
    fail("offset does not fit in 32 bits in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  if (Off >= -32768 && Off <= 32767) {
    Register Sum = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IADDI);
    MIB.addReg(Sum, RegState::Define);
    MIB.addReg(Base);
    MIB.addImm(Off & 0xffff);
    MIB.addImm(0);
    addGuard(MIB);
    return Sum;
  }
  Register C =
      materializeConst(static_cast<uint32_t>(static_cast<int32_t>(Off)));
  Register Sum = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
  MIB.addReg(Sum, RegState::Define);
  MIB.addReg(Base);
  MIB.addReg(C);
  MIB.addReg(KGPU::RZ);
  MIB.addImm(0);
  addGuard(MIB);
  return Sum;
}

bool KGPUISel::resolveConstPtr(Value *V, Register &Base, int64_t &Off) {
  if (auto *GV = dyn_cast<GlobalVariable>(V)) {
    if (GV->getAddressSpace() != 3)
      return false;
    uint64_t O = 0;
    auto It = SharedOffsets.find(GV);
    if (It != SharedOffsets.end())
      O = It->second;
    Off += static_cast<int64_t>(O);
    Base = KGPU::RZ;
    return true;
  }
  auto *CE = dyn_cast<ConstantExpr>(V);
  if (!CE)
    return false;
  unsigned Opc = CE->getOpcode();
  if (Opc == Instruction::AddrSpaceCast || Opc == Instruction::BitCast)
    return resolveConstPtr(CE->getOperand(0), Base, Off);
  if (Opc == Instruction::GetElementPtr) {
    if (!resolveConstPtr(CE->getOperand(0), Base, Off))
      return false;
    auto *GO = cast<GEPOperator>(CE);
    const DataLayout &DL = MF->getDataLayout();
    unsigned IndexBits =
        DL.getIndexSizeInBits(CE->getType()->getPointerAddressSpace());
    if (IndexBits == 0)
      IndexBits = 32;
    APInt Delta(IndexBits, 0);
    if (!GO->accumulateConstantOffset(DL, Delta))
      return false;
    Off += Delta.getSExtValue();
    return true;
  }
  return false;
}

void KGPUISel::computeSharedLayout(Module &M) {
  SharedOffsets.clear();
  StaticSharedBytes = 0;
  const DataLayout &DL = M.getDataLayout();
  uint64_t Cur = 0;
  for (GlobalVariable &GV : M.globals()) {
    if (GV.getAddressSpace() != 3 || GV.isDeclaration())
      continue;
    uint64_t Sz = DL.getTypeAllocSize(GV.getValueType()).getFixedValue();
    uint64_t Al = GV.getAlign() ? GV.getAlign()->value() : 1;
    if (Al == 0)
      Al = 1;
    Cur = ((Cur + Al - 1) / Al) * Al;
    if (Cur > 131072 || Sz > 131072 - Cur)
      fail("shared memory allocation exceeds the 128 KiB limit");
    SharedOffsets[&GV] = Cur;
    Cur += Sz;
  }
  StaticSharedBytes = Cur;
  uint64_t DynBase = alignUpKGPUShared(Cur);
  for (GlobalVariable &GV : M.globals()) {
    if (GV.getAddressSpace() == 3 && GV.isDeclaration())
      SharedOffsets[&GV] = DynBase;
  }
}

void KGPUISel::emitCopyPhysToVirt(Register Dst, Register Src) {
  MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
  MIB.addReg(Dst, RegState::Define);
  MIB.addReg(Src);
  MIB.addReg(KGPU::RZ);
  MIB.addReg(KGPU::RZ);
  MIB.addImm(0);
  addGuard(MIB);
}

void KGPUISel::emitCopyVirtToPhys(Register DstPhys, Register Src) {
  MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
  MIB.addReg(DstPhys, RegState::Define);
  MIB.addReg(Src);
  MIB.addReg(KGPU::RZ);
  MIB.addReg(KGPU::RZ);
  MIB.addImm(0);
  addGuard(MIB);
}

void KGPUISel::emitMemOp(Value *Ptr, unsigned AS, unsigned Bytes,
                         const SmallVectorImpl<Register> &InWords,
                         SmallVectorImpl<Register> &OutWords, bool IsStore,
                         bool SignedNarrow, unsigned Alignment,
                         unsigned CacheBits) {
  AddrRef A = resolvePointer(Ptr);
  unsigned Chunk = 4;
  if (Bytes == 1)
    Chunk = 1;
  else if (Bytes == 2)
    Chunk = Alignment >= 2 ? 2 : 1;
  else if (Alignment >= 16 && Bytes >= 16)
    Chunk = 16;
  else if (Alignment >= 8 && Bytes >= 8)
    Chunk = 8;
  else if (Alignment >= 4)
    Chunk = 4;
  else if (Alignment >= 2)
    Chunk = 2;
  else
    Chunk = 1;
  while (Chunk > Bytes)
    Chunk >>= 1;

  if (AS == 3 && CacheBits)
    fail("cache policy is not supported on shared memory in kernel '" +
         MF->getFunction().getName() + "'");
  Register BaseAddr = A.Base;
  bool UseUniform32 =
      A.Uniform && (AS == 1 || AS == 4) && Bytes == 4 && Chunk == 4 &&
      CacheBits == 0;
  if (!UseUniform32) {
    if (A.Uniform) {
      BaseAddr = newGPR();
      MachineInstrBuilder U = startMI(KGPU::UR2R);
      U.addReg(BaseAddr, RegState::Define);
      U.addReg(A.Base);
      addGuard(U);
    }
    if (A.Index) {
      Register Sum = newGPR();
      MachineInstrBuilder B = startMI(KGPU::IADD3_R);
      B.addReg(Sum, RegState::Define);
      B.addReg(BaseAddr);
      B.addReg(A.Index);
      B.addReg(KGPU::RZ);
      B.addImm(0);
      addGuard(B);
      BaseAddr = Sum;
    }
  }

  auto ChunkAddr = [&](int64_t Off, Register &OutBase, int64_t &OutImm) {
    OutBase = BaseAddr;
    OutImm = Off;
    if (AS == 3) {
      if (Off >= 0 && Off <= 65535)
        return;
    } else {
      if (Off >= -32768 && Off <= 32767)
        return;
    }
    OutBase = addConstantOffset(BaseAddr, Off);
    OutImm = 0;
  };

  auto EmitRawLoad = [&](Register Dst, int64_t Off, unsigned SizeCode,
                         unsigned NRegsChunk) -> SmallVector<Register, 4> {
    Register B;
    int64_t Imm;
    ChunkAddr(Off, B, Imm);
    SmallVector<Register, 4> Words;
    if (NRegsChunk == 1) {
      MachineInstrBuilder MIB =
          startMI(AS == 3 ? KGPU::LDS_SZ : KGPU::LDG_SZ);
      MIB.addReg(Dst, RegState::Define);
      MIB.addReg(B);
      MIB.addImm(Imm);
      MIB.addImm(SizeCode);
      addGuard(MIB);
      Words.push_back(Dst);
      return Words;
    }
    unsigned WOp = AS == 3 ? (NRegsChunk == 2 ? KGPU::LDS_W2 : KGPU::LDS_W4)
                           : (NRegsChunk == 2 ? KGPU::LDG_W2 : KGPU::LDG_W4);
    MachineInstrBuilder MIB = startMI(WOp);
    MIB.addReg(B);
    MIB.addImm(Imm);
    MIB.addImm(SizeCode);
    addGuard(MIB);
    for (unsigned I = 0; I < NRegsChunk; ++I) {
      Register V = newGPR();
      Register Phys = Register(KGPU::R120 + I);
      emitCopyPhysToVirt(V, Phys);
      Words.push_back(V);
    }
    return Words;
  };

  auto EmitRawStore = [&](const SmallVectorImpl<Register> &Words, int64_t Off,
                          unsigned SizeCode, unsigned NRegsChunk) {
    Register B;
    int64_t Imm;
    ChunkAddr(Off, B, Imm);
    if (NRegsChunk == 1) {
      MachineInstrBuilder MIB =
          startMI(AS == 3 ? KGPU::STS_SZ : KGPU::STG_SZ);
      MIB.addReg(Words[0]);
      MIB.addReg(B);
      MIB.addImm(Imm);
      MIB.addImm(SizeCode);
      addGuard(MIB);
      return;
    }
    for (unsigned I = 0; I < NRegsChunk; ++I)
      emitCopyVirtToPhys(Register(KGPU::R120 + I), Words[I]);
    unsigned WOp = AS == 3 ? (NRegsChunk == 2 ? KGPU::STS_W2 : KGPU::STS_W4)
                           : (NRegsChunk == 2 ? KGPU::STG_W2 : KGPU::STG_W4);
    MachineInstrBuilder MIB = startMI(WOp);
    MIB.addReg(B);
    MIB.addImm(Imm);
    MIB.addImm(SizeCode);
    addGuard(MIB);
  };

  auto ShiftLeft = [&](Register R, unsigned Sh) -> Register {
    if (Sh == 0)
      return R;
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::SHFI);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(R);
    MIB.addImm(static_cast<int64_t>(Sh));
    MIB.addImm(0);
    addGuard(MIB);
    return D;
  };
  auto ShiftRight = [&](Register R, unsigned Sh) -> Register {
    if (Sh == 0)
      return R;
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::SHFI);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(R);
    MIB.addImm(static_cast<int64_t>(Sh));
    MIB.addImm(1);
    addGuard(MIB);
    return D;
  };
  auto OrRegs = [&](Register Areg, Register Breg) -> Register {
    ValueRef V = emitBitwise32(ValueRef{Areg, false, Register(), false, 32},
                               ValueRef{Breg, false, Register(), false, 32}, 1);
    return asGPRVal(V);
  };

  if (!IsStore) {
    OutWords.clear();
    unsigned TotalChunks = Bytes / Chunk;
    if (Chunk == 4 || Chunk == 8 || Chunk == 16) {
      for (unsigned C = 0; C < TotalChunks; ++C) {
        int64_t Off = A.Offset + static_cast<int64_t>(C * Chunk);
        unsigned Code = Chunk == 4 ? 4 : (Chunk == 8 ? 5 : 6);
        unsigned NRegs = Chunk / 4;
        if (Chunk == 4 && AS == 1 && Bytes == 4 && A.Uniform &&
            CacheBits == 0) {
          Register Idx = A.Index;
          int64_t IOff = Off;
          if (IOff % 4 != 0 || IOff < -256 || IOff > 252) {
            if (!Idx) {
              Idx = materializeConst(static_cast<uint32_t>(IOff));
              IOff = 0;
            } else {
              Idx = addConstantOffset(Idx, IOff);
              IOff = 0;
            }
          }
          if (!Idx)
            Idx = KGPU::RZ;
          Register Dst = newGPR();
          MachineInstrBuilder MIB = startMI(KGPU::LDG_UR);
          MIB.addReg(Dst, RegState::Define);
          MIB.addReg(A.Base);
          MIB.addReg(Idx);
          MIB.addImm(IOff);
          MIB.addImm(4);
          addGuard(MIB);
          OutWords.push_back(Dst);
          continue;
        }
        SmallVector<Register, 4> W;
        if (Chunk == 4 && AS == 1 && Bytes == 4 && CacheBits == 0) {
          Register Dst = newGPR();
          Register B;
          int64_t Imm;
          ChunkAddr(Off, B, Imm);
          MachineInstrBuilder MIB = startMI(KGPU::LDG);
          MIB.addReg(Dst, RegState::Define);
          MIB.addReg(B);
          MIB.addImm(Imm);
          MIB.addImm(4);
          addGuard(MIB);
          W.push_back(Dst);
        } else {
          Register Dummy = newGPR();
          W = EmitRawLoad(Dummy, Off, Code | CacheBits, NRegs);
        }
        for (Register R : W)
          OutWords.push_back(R);
      }
      return;
    }
    // Chunk is 1 or 2 bytes: load every chunk and assemble 32-bit words.
    SmallVector<Register, 16> Chunks;
    for (unsigned C = 0; C < TotalChunks; ++C) {
      int64_t Off = A.Offset + static_cast<int64_t>(C * Chunk);
      bool UseSigned = SignedNarrow && Bytes == Chunk;
      unsigned Code = Chunk == 1 ? (UseSigned ? 1u : 0u)
                                 : (UseSigned ? 3u : 2u);
      Register Dst = newGPR();
      SmallVector<Register, 4> W =
          EmitRawLoad(Dst, Off, Code | CacheBits, 1);
      Chunks.push_back(W[0]);
    }
    unsigned OutCount = (Bytes + 3) / 4;
    unsigned PerWord = 4 / Chunk;
    for (unsigned W = 0; W < OutCount; ++W) {
      Register Acc = 0;
      for (unsigned J = 0; J < PerWord; ++J) {
        unsigned CI = W * PerWord + J;
        if (CI >= Chunks.size())
          break;
        Register R = ShiftLeft(Chunks[CI], J * Chunk * 8);
        if (!Acc)
          Acc = R;
        else
          Acc = OrRegs(Acc, R);
      }
      OutWords.push_back(Acc ? Acc : Register(KGPU::RZ));
    }
    return;
  }

  // Store path.
  auto WordAt = [&](unsigned Index) -> Register {
    if (Index < InWords.size())
      return InWords[Index];
    fail("internal memory store width mismatch in kernel '" +
         MF->getFunction().getName() + "'");
  };
  unsigned TotalChunks = Bytes / Chunk;
  if (Chunk == 4 || Chunk == 8 || Chunk == 16) {
    for (unsigned C = 0; C < TotalChunks; ++C) {
      int64_t Off = A.Offset + static_cast<int64_t>(C * Chunk);
      unsigned NRegs = Chunk / 4;
      SmallVector<Register, 4> W;
      for (unsigned J = 0; J < NRegs; ++J)
        W.push_back(WordAt(C * NRegs + J));
      if (Chunk == 4 && AS == 1 && Bytes == 4 && A.Uniform &&
          CacheBits == 0) {
        Register Idx = A.Index;
        int64_t IOff = Off;
        if (IOff % 4 != 0 || IOff < -256 || IOff > 252) {
          if (!Idx) {
            Idx = materializeConst(static_cast<uint32_t>(IOff));
            IOff = 0;
          } else {
            Idx = addConstantOffset(Idx, IOff);
            IOff = 0;
          }
        }
        if (!Idx)
          Idx = KGPU::RZ;
        MachineInstrBuilder MIB = startMI(KGPU::STG_UR);
        MIB.addReg(W[0]);
        MIB.addReg(A.Base);
        MIB.addReg(Idx);
        MIB.addImm(IOff);
        MIB.addImm(4);
        addGuard(MIB);
        continue;
      }
      if (Chunk == 4 && AS == 1 && Bytes == 4 && CacheBits == 0) {
        Register B;
        int64_t Imm;
        ChunkAddr(Off, B, Imm);
        MachineInstrBuilder MIB = startMI(KGPU::STG);
        MIB.addReg(W[0]);
        MIB.addReg(B);
        MIB.addImm(Imm);
        MIB.addImm(4);
        addGuard(MIB);
        continue;
      }
      unsigned Code = Chunk == 4 ? 4 : (Chunk == 8 ? 5 : 6);
      EmitRawStore(W, Off, Code | CacheBits, NRegs);
    }
    return;
  }
  // Store chunk 1 or 2 bytes, extracting the relevant slice of each word.
  for (unsigned C = 0; C < TotalChunks; ++C) {
    unsigned ByteOff = C * Chunk;
    unsigned WordIndex = ByteOff / 4;
    unsigned Shift = (ByteOff % 4) * 8;
    Register Val = ShiftRight(WordAt(WordIndex), Shift);
    int64_t Off = A.Offset + static_cast<int64_t>(ByteOff);
    unsigned Code = Chunk == 1 ? 0u : 2u;
    SmallVector<Register, 1> W{Val};
    EmitRawStore(W, Off, Code | CacheBits, 1);
  }
}

void KGPUISel::selectLoad(LoadInst *LI) {
  if (LI->isAtomic())
    fail("atomic load is not supported in kernel '" +
         MF->getFunction().getName() + "'");
  unsigned CacheBits = 0;
  if (MDNode *MD = LI->getMetadata("kgpu.cache")) {
    auto *S = MD->getNumOperands() == 1
                  ? dyn_cast<MDString>(MD->getOperand(0))
                  : nullptr;
    if (!S || S->getString() != "cg")
      fail("unsupported !kgpu.cache policy on load in kernel '" +
           MF->getFunction().getName() + "'");
    CacheBits |= 8;
  }
  if (LI->isVolatile())
    CacheBits |= 8;
  if (LI->getPointerAddressSpace() == 3 && CacheBits)
    fail("cache policy is not supported on shared memory in kernel '" +
         MF->getFunction().getName() + "'");
  Type *Ty = LI->getType();
  if (auto *VT = dyn_cast<FixedVectorType>(Ty)) {
    unsigned N = VT->getNumElements();
    if ((N != 2 && N != 4) ||
        (!VT->getElementType()->isIntegerTy(32) &&
         !VT->getElementType()->isFloatTy()))
      fail("unsupported vector load type in kernel '" +
           MF->getFunction().getName() + "'");
    unsigned AS = LI->getPointerAddressSpace();
    if (AS != 1 && AS != 3)
      fail("unsupported vector load address space AS" + Twine(AS) +
           " in kernel '" + MF->getFunction().getName() + "'");
    SmallVector<Register, 4> Words;
    SmallVector<Register, 4> DummyIn;
    emitMemOp(LI->getPointerOperand(), AS, N * 4, DummyIn, Words, false, false,
              LI->getAlign().value(), CacheBits);
    VecComponents[LI] = Words;
    Values[LI] = ValueRef{Words[0], false, Words.size() > 1 ? Words[1] : Register(),
                          Words.size() == 2, N * 32};
    return;
  }
  if (Ty->isDoubleTy())
    fail("FP64 (double) memory accesses are not supported in kernel '" +
         MF->getFunction().getName() + "'");
  if (!(Ty->isIntegerTy(8) || Ty->isIntegerTy(16) || Ty->isIntegerTy(32) ||
        Ty->isIntegerTy(64) || Ty->isFloatTy() || Ty->isBFloatTy() ||
        Ty->isPointerTy()))
    fail("unsupported load width/type in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  unsigned AS = LI->getPointerAddressSpace();
  if (AS != 1 && AS != 3 && AS != 4)
    fail("unsupported load address space AS" + Twine(AS) +
         " in C05 only AS1/AS3/AS4 are supported (kernel '" +
         MF->getFunction().getName() + "')");
  unsigned Bits = Ty->isIntegerTy()
                      ? Ty->getIntegerBitWidth()
                      : (Ty->isFloatTy() || Ty->isPointerTy()
                             ? 32
                             : static_cast<unsigned>(LI->getType()->getPrimitiveSizeInBits().getFixedValue()));
  bool SignedNarrow = false;
  if (Bits == 8 || Bits == 16) {
    bool AllSExt = !LI->use_empty();
    for (const User *U : LI->users()) {
      if (!isa<SExtInst>(U)) {
        AllSExt = false;
        break;
      }
    }
    SignedNarrow = AllSExt;
  }
  unsigned Bytes = (Bits + 7) / 8;
  SmallVector<Register, 4> Words;
  SmallVector<Register, 4> DummyIn;
  emitMemOp(LI->getPointerOperand(), AS, Bytes, DummyIn, Words, false,
            SignedNarrow, LI->getAlign().value(), CacheBits);
  if (Bits == 64) {
    Values[LI] = ValueRef{Words[0], false, Words[1], true, 64};
  } else {
    Values[LI] = ValueRef{Words[0], false, Register(), false, Bits};
  }
}

void KGPUISel::selectStore(StoreInst *SI) {
  if (SI->isAtomic())
    fail("atomic store is not supported in kernel '" +
         MF->getFunction().getName() + "'");
  unsigned CacheBits = 0;
  if (MDNode *MD = SI->getMetadata("kgpu.cache")) {
    auto *S = MD->getNumOperands() == 1
                  ? dyn_cast<MDString>(MD->getOperand(0))
                  : nullptr;
    if (!S || S->getString() != "wt")
      fail("unsupported !kgpu.cache policy on store in kernel '" +
           MF->getFunction().getName() + "'");
    CacheBits |= 8;
  }
  if (SI->isVolatile())
    CacheBits |= 8;
  if (SI->getPointerAddressSpace() == 3 && CacheBits)
    fail("cache policy is not supported on shared memory in kernel '" +
         MF->getFunction().getName() + "'");
  Value *Val = SI->getValueOperand();
  Type *Ty = Val->getType();
  unsigned AS = SI->getPointerAddressSpace();
  if (AS != 1 && AS != 3)
    fail("unsupported store address space AS" + Twine(AS) +
         " in C05 only AS1/AS3 are supported (kernel '" +
         MF->getFunction().getName() + "')");
  if (auto *VT = dyn_cast<FixedVectorType>(Ty)) {
    unsigned N = VT->getNumElements();
    if ((N != 2 && N != 4) ||
        (!VT->getElementType()->isIntegerTy(32) &&
         !VT->getElementType()->isFloatTy()))
      fail("unsupported vector store type in kernel '" +
           MF->getFunction().getName() + "'");
    SmallVector<Register, 4> Words;
    if (!getVectorComponents(Val, Words) || Words.size() != N)
      fail("unsupported vector store value in kernel '" +
           MF->getFunction().getName() + "'");
    SmallVector<Register, 4> DummyOut;
    emitMemOp(SI->getPointerOperand(), AS, N * 4, Words, DummyOut, true, false,
              SI->getAlign().value(), CacheBits);
    return;
  }
  if (Ty->isDoubleTy())
    fail("FP64 (double) memory accesses are not supported in kernel '" +
         MF->getFunction().getName() + "'");
  if (!(Ty->isIntegerTy(8) || Ty->isIntegerTy(16) || Ty->isIntegerTy(32) ||
        Ty->isIntegerTy(64) || Ty->isFloatTy() || Ty->isBFloatTy() ||
        Ty->isPointerTy()))
    fail("unsupported store width/type in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  unsigned Bits = Ty->isIntegerTy()
                      ? Ty->getIntegerBitWidth()
                      : (Ty->isFloatTy() || Ty->isPointerTy()
                             ? 32
                             : static_cast<unsigned>(Ty->getPrimitiveSizeInBits().getFixedValue()));
  unsigned Bytes = (Bits + 7) / 8;
  SmallVector<Register, 4> Words;
  if (Bits == 64) {
    ValueRef V = getVal(Val);
    if (!V.Is64)
      fail("64-bit store operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    Words.push_back(V.Reg);
    Words.push_back(V.Hi);
  } else {
    Words.push_back(asGPR(Val));
  }
  SmallVector<Register, 4> DummyOut;
  emitMemOp(SI->getPointerOperand(), AS, Bytes, Words, DummyOut, true, false,
            SI->getAlign().value(), CacheBits);
}

void KGPUISel::selectAtomicRMW(AtomicRMWInst *RMW) {
  if (RMW->isVolatile())
    fail("volatile atomicrmw is not supported in kernel '" +
         MF->getFunction().getName() + "'");
  if (RMW->getPointerAddressSpace() != 1)
    fail("atomicrmw is only supported on global AS1 in kernel '" +
         MF->getFunction().getName() + "'");
  if (RMW->getAlign().value() < 4)
    fail("atomicrmw requires 4-byte alignment in kernel '" +
         MF->getFunction().getName() + "'");
  AtomicRMWInst::BinOp Op = RMW->getOperation();
  Type *Ty = RMW->getValOperand()->getType();
  unsigned Opc;
  if (Ty->isIntegerTy(32)) {
    switch (Op) {
    case AtomicRMWInst::Add: Opc = 0; break;
    case AtomicRMWInst::Min: Opc = 2; break;
    case AtomicRMWInst::Max: Opc = 3; break;
    case AtomicRMWInst::UMin: Opc = 4; break;
    case AtomicRMWInst::UMax: Opc = 5; break;
    case AtomicRMWInst::Xchg: Opc = 6; break;
    default:
      fail("unsupported atomicrmw operation in kernel '" +
           MF->getFunction().getName() + "'");
      return;
    }
  } else if (Ty->isFloatTy()) {
    if (Op == AtomicRMWInst::FAdd)
      Opc = 1;
    else if (Op == AtomicRMWInst::Xchg)
      Opc = 6;
    else {
      fail("unsupported f32 atomicrmw operation in kernel '" +
           MF->getFunction().getName() + "'");
      return;
    }
  } else {
    fail("unsupported atomicrmw type in kernel '" +
         MF->getFunction().getName() + "'");
    return;
  }

  AddrRef A = resolvePointer(RMW->getPointerOperand());
  Register Addr;
  if (A.Base == KGPU::RZ && !A.Index) {
    Addr = A.Offset ? materializeConst(static_cast<uint32_t>(A.Offset))
                    : materializeConst(0);
  } else {
    Addr = A.Base;
    if (A.Uniform) {
      Register G = newGPR();
      MachineInstrBuilder U = startMI(KGPU::UR2R);
      U.addReg(G, RegState::Define);
      U.addReg(A.Base);
      addGuard(U);
      Addr = G;
    }
    if (A.Index) {
      Register Sum = newGPR();
      MachineInstrBuilder B = startMI(KGPU::IADD3_R);
      B.addReg(Sum, RegState::Define);
      B.addReg(Addr);
      B.addReg(A.Index);
      B.addReg(KGPU::RZ);
      B.addImm(0);
      addGuard(B);
      Addr = Sum;
    }
    if (A.Offset != 0)
      Addr = addConstantOffset(Addr, A.Offset);
  }

  ValueRef VV = getVal32(RMW->getValOperand(), false);
  Register ValR = asGPRVal(VV);
  Register Dst = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::ATOM_RMW);
  MIB.addReg(Dst, RegState::Define);
  MIB.addReg(Addr);
  MIB.addReg(ValR);
  MIB.addImm(Opc);
  addGuard(MIB);
  Values[RMW] = ValueRef{Dst, false, Register(), false, 32};
}

bool KGPUISel::getVectorComponents(Value *V, SmallVectorImpl<Register> &Out) {
  auto It = VecComponents.find(V);
  if (It != VecComponents.end()) {
    Out.append(It->second.begin(), It->second.end());
    return true;
  }
  auto *VT = dyn_cast<FixedVectorType>(V->getType());
  if (!VT)
    return false;
  unsigned N = VT->getNumElements();
  if (isa<UndefValue>(V) || isa<ConstantAggregateZero>(V)) {
    for (unsigned I = 0; I < N; ++I)
      Out.push_back(KGPU::RZ);
    return true;
  }
  if (auto *IE = dyn_cast<InsertElementInst>(V)) {
    SmallVector<Register, 4> Base;
    if (!getVectorComponents(IE->getOperand(0), Base))
      return false;
    auto *CI = dyn_cast<ConstantInt>(IE->getOperand(2));
    if (!CI)
      return false;
    unsigned Idx = static_cast<unsigned>(CI->getZExtValue());
    if (Idx >= Base.size())
      return false;
    Base[Idx] = asGPR(IE->getOperand(1));
    Out.append(Base.begin(), Base.end());
    VecComponents[V] = Base;
    return true;
  }
  if (auto *BC = dyn_cast<BitCastInst>(V)) {
    if (BC->getSrcTy()->isVectorTy())
      return getVectorComponents(BC->getOperand(0), Out);
  }
  return false;
}

void KGPUISel::selectExtractElement(ExtractElementInst *EE) {
  auto *CI = dyn_cast<ConstantInt>(EE->getIndexOperand());
  if (!CI)
    fail("dynamic extractelement index is not supported in kernel '" +
         MF->getFunction().getName() + "'");
  unsigned Idx = static_cast<unsigned>(CI->getZExtValue());
  SmallVector<Register, 4> Comps;
  if (!getVectorComponents(EE->getVectorOperand(), Comps) || Idx >= Comps.size())
    fail("unsupported vector extractelement in kernel '" +
         MF->getFunction().getName() + "'");
  Values[EE] = ValueRef{Comps[Idx], false, Register(), false, 32};
}

void KGPUISel::selectInsertElement(InsertElementInst *IE) {
  auto *CI = dyn_cast<ConstantInt>(IE->getOperand(2));
  if (!CI)
    fail("dynamic insertelement index is not supported in kernel '" +
         MF->getFunction().getName() + "'");
  SmallVector<Register, 4> Comps;
  if (!getVectorComponents(IE->getOperand(0), Comps))
    fail("unsupported vector insertelement base in kernel '" +
         MF->getFunction().getName() + "'");
  unsigned Idx = static_cast<unsigned>(CI->getZExtValue());
  if (Idx >= Comps.size())
    fail("insertelement index out of range in kernel '" +
         MF->getFunction().getName() + "'");
  Comps[Idx] = asGPR(IE->getOperand(1));
  VecComponents[IE] = Comps;
  Values[IE] = ValueRef{Comps[0], false, Register(), false, 32};
}

unsigned KGPUISel::cmpCode(CmpInst::Predicate P, bool &Unsigned) const {
  Unsigned = false;
  switch (P) {
  case ICmpInst::ICMP_EQ:
    return 2;
  case ICmpInst::ICMP_NE:
    return 3;
  case ICmpInst::ICMP_ULT:
    Unsigned = true;
    return 0;
  case ICmpInst::ICMP_SLT:
    return 0;
  case ICmpInst::ICMP_ULE:
    Unsigned = true;
    return 1;
  case ICmpInst::ICMP_SLE:
    return 1;
  case ICmpInst::ICMP_UGT:
    Unsigned = true;
    return 4;
  case ICmpInst::ICMP_SGT:
    return 4;
  case ICmpInst::ICMP_UGE:
    Unsigned = true;
    return 5;
  case ICmpInst::ICMP_SGE:
    return 5;
  default:
    fail("unsupported integer comparison predicate in kernel '" +
         MF->getFunction().getName() + "'");
  }
}

KGPUISel::PredRef KGPUISel::emitSetp(Register A, Register B, bool BUR,
                                     unsigned Cmp, bool Unsigned) {
  Register D = newPred(false);
  MachineInstrBuilder MIB = startMI(BUR ? KGPU::ISETP_UR : KGPU::ISETP_R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(B);
  MIB.addReg(KGPU::PT);
  MIB.addImm(0);
  MIB.addImm(0);
  MIB.addImm(static_cast<int64_t>((Cmp << 1) | (BUR ? 1 : 0) |
                                  (Unsigned ? 16 : 0)));
  addGuard(MIB);
  return PredRef{D, false, false};
}

KGPUISel::PredRef KGPUISel::emitSetpComb(Register A, Register B, bool BUR,
                                         unsigned Cmp, bool Unsigned,
                                         const PredRef &Ps, unsigned Comb) {
  Register D = newPred(false);
  MachineInstrBuilder MIB = startMI(BUR ? KGPU::ISETP_UR : KGPU::ISETP_R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(B);
  MIB.addReg(Ps.Reg);
  MIB.addImm(Ps.Neg ? 1 : 0);
  MIB.addImm(static_cast<int64_t>(Comb));
  MIB.addImm(static_cast<int64_t>((Cmp << 1) | (BUR ? 1 : 0) |
                                  (Unsigned ? 16 : 0)));
  addGuard(MIB);
  return PredRef{D, false, false};
}

KGPUISel::PredRef KGPUISel::emitSetpImm(Register A, int64_t Imm, unsigned Cmp,
                                        bool Unsigned) {
  Register D = newPred(false);
  MachineInstrBuilder MIB = startMI(KGPU::ISETPI);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addImm(Imm & 0xffff);
  MIB.addImm(static_cast<int64_t>(Cmp | (Unsigned ? 8 : 0)));
  addGuard(MIB);
  return PredRef{D, false, false};
}

void KGPUISel::requireNativeFP(const char *What) const {
  if (StrictFP)
    fail(Twine("strict KGPU FP mode is unsupported for ") + What +
         " in native FP32 backend (kernel '" +
         MF->getFunction().getName() + "')");
}

Register KGPUISel::emitLOP3Reg(Register A, Register B, Register C,
                               unsigned Lut) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::LOP3);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(B);
  MIB.addReg(C);
  MIB.addImm(static_cast<int64_t>(Lut));
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitLOPIReg(Register A, uint32_t Mask, unsigned Sub) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::LOPI);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addImm(static_cast<int64_t>(Mask & 0xffff));
  MIB.addImm(static_cast<int64_t>(Sub));
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitShfImm(Register A, unsigned Amt, unsigned Kind) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::SHFI);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addImm(static_cast<int64_t>(Amt & 31));
  MIB.addImm(static_cast<int64_t>(Kind));
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitFPAndMask(Register A, uint32_t Mask) {
  Register M = materializeConst(Mask);
  return emitLOP3Reg(A, M, KGPU::RZ, 0xC0);
}

Register KGPUISel::emitFPXorMask(Register A, uint32_t Mask) {
  Register M = materializeConst(Mask);
  return emitLOP3Reg(A, M, KGPU::RZ, 0x3C);
}

Register KGPUISel::emitFAddReg(Register A, Register B, bool NegB) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::FP_FADD);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(B);
  MIB.addImm(NegB ? 8 : 0);
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitFMulReg(Register A, Register B) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::FP_FMUL);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(B);
  MIB.addImm(0);
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitFFmaReg(Register A, Register B, Register C,
                               unsigned Sub) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::FP_FFMA);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(B);
  MIB.addReg(C);
  MIB.addImm(static_cast<int64_t>(Sub));
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitFMnmxReg(Register A, Register B, bool IsMax) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::FP_FMNMX);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(B);
  MIB.addImm(IsMax ? 2 : 0);
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitMUFUReg(Register A, unsigned Op) {
  if (Op > 6)
    fail("invalid MUFU operation in kernel '" + MF->getFunction().getName() +
         "'");
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::FP_MUFU);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addImm(static_cast<int64_t>(Op));
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitF2IReg(Register A, bool IsUnsigned, bool IsRTZ) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::FP_F2I);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addImm((IsUnsigned ? 1 : 0) | (IsRTZ ? 2 : 0));
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitI2FReg(Register A, bool IsUnsigned) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::FP_I2F);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addImm(IsUnsigned ? 1 : 0);
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitF2BF16Reg(Register A) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::FP_F2BF2);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(KGPU::RZ);
  addGuard(MIB);
  return D;
}

Register KGPUISel::emitBF16ToF32Reg(Register A, bool High) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::FP_BF2F);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addImm(High ? 1 : 0);
  addGuard(MIB);
  return D;
}

KGPUISel::PredRef KGPUISel::emitFPCompareReg(Register A, Register B,
                                             unsigned Cmp) {
  Register D = newPred(false);
  MachineInstrBuilder MIB = startMI(KGPU::FP_FSETP);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(B);
  MIB.addImm(static_cast<int64_t>((Cmp & 7) << 1));
  addGuard(MIB);
  return PredRef{D, false, false};
}

KGPUISel::PredRef KGPUISel::emitFPCompareImm(Register A, uint16_t High16,
                                             unsigned Cmp) {
  Register D = newPred(false);
  MachineInstrBuilder MIB = startMI(KGPU::FP_FSETP_I);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addImm(High16);
  MIB.addImm(static_cast<int64_t>(Cmp & 7));
  addGuard(MIB);
  return PredRef{D, false, false};
}

KGPUISel::PredRef KGPUISel::emitFCmp(Value *LHS, Value *RHS,
                                     CmpInst::Predicate P) {
  requireNativeFP("floating-point compare");
  if (!LHS->getType()->isFloatTy() || !RHS->getType()->isFloatTy())
    fail("FP64 or non-FP32 compare is not supported in kernel '" +
         MF->getFunction().getName() + "'");
  Register SA = asGPRVal(getVal32(LHS, false));
  bool UseImm = false;
  uint16_t ImmHigh = 0;
  if (auto *CF = dyn_cast<ConstantFP>(RHS)) {
    uint32_t Bits = static_cast<uint32_t>(
        CF->getValueAPF().bitcastToAPInt().getZExtValue());
    if ((Bits & 0xffffu) == 0) {
      UseImm = true;
      ImmHigh = static_cast<uint16_t>(Bits >> 16);
    }
  }
  Register SB;
  if (!UseImm)
    SB = asGPRVal(getVal32(RHS, false));
  auto Base = [&](unsigned CmpMode) -> PredRef {
    return UseImm ? emitFPCompareImm(SA, ImmHigh, CmpMode)
                  : emitFPCompareReg(SA, SB, CmpMode);
  };
  switch (P) {
  case FCmpInst::FCMP_FALSE:
    return PredRef{KGPU::PT, true, false};
  case FCmpInst::FCMP_TRUE:
    return PredRef{KGPU::PT, false, false};
  case FCmpInst::FCMP_OEQ:
    return Base(2);
  case FCmpInst::FCMP_OGT:
    return Base(4);
  case FCmpInst::FCMP_OGE:
    return Base(5);
  case FCmpInst::FCMP_OLT:
    return Base(0);
  case FCmpInst::FCMP_OLE:
    return Base(1);
  case FCmpInst::FCMP_ONE:
    return combinePreds(Base(6 /*NUM*/), Base(3 /*NE*/), 0 /*AND*/);
  case FCmpInst::FCMP_ORD:
    return Base(6);
  case FCmpInst::FCMP_UNO:
    return Base(7);
  case FCmpInst::FCMP_UEQ:
    return combinePreds(Base(7 /*NAN*/), Base(2 /*EQ*/), 1 /*OR*/);
  case FCmpInst::FCMP_UGT:
    return combinePreds(Base(7), Base(4), 1);
  case FCmpInst::FCMP_UGE:
    return combinePreds(Base(7), Base(5), 1);
  case FCmpInst::FCMP_ULT:
    return combinePreds(Base(7), Base(0), 1);
  case FCmpInst::FCMP_ULE:
    return combinePreds(Base(7), Base(1), 1);
  case FCmpInst::FCMP_UNE:
    return Base(3);
  default:
    fail("unsupported floating-point comparison predicate in kernel '" +
         MF->getFunction().getName() + "'");
  }
}

KGPUISel::PredRef KGPUISel::emitFPClass(Value *X, unsigned Mask) {
  requireNativeFP("llvm.is.fpclass");
  Mask &= 0x3ffu;
  if (Mask == 0)
    return PredRef{KGPU::PT, true, false};
  if (Mask == 0x3ffu)
    return PredRef{KGPU::PT, false, false};
  Register A = asGPRVal(getVal32(X, false));
  auto GetNaN = [&]() { return emitFPCompareReg(A, KGPU::RZ, 7 /*NAN*/); };
  auto GetAbs = [&]() { return emitFPAndMask(A, 0x7fffffffu); };
  auto GetInf = [&]() {
    Register Abs = GetAbs();
    Register Inf = materializeConst(0x7f800000u);
    return emitFPCompareReg(Abs, Inf, 2 /*EQ*/);
  };
  auto GetZero = [&]() {
    Register Abs = GetAbs();
    return emitFPCompareReg(Abs, KGPU::RZ, 2 /*EQ*/);
  };
  auto GetExp = [&]() {
    Register Abs = GetAbs();
    return emitLOPIReg(emitShfImm(Abs, 23, 1), 0xff, 0);
  };
  auto GetNormal = [&]() {
    Register Exp = GetExp();
    PredRef EZero = emitSetpImm(Exp, 0, 2 /*EQ*/, false);
    PredRef EAll = emitSetpImm(Exp, 0xff, 2 /*EQ*/, false);
    PredRef R = combinePreds(EZero, EAll, 1 /*OR*/);
    R.Neg = !R.Neg;
    return R;
  };
  auto GetSub = [&]() {
    Register Abs = GetAbs();
    Register Exp = emitLOPIReg(emitShfImm(Abs, 23, 1), 0xff, 0);
    Register Frac = emitLOP3Reg(Abs, materializeConst(0x7fffffu), KGPU::RZ,
                                0xC0);
    PredRef EZero = emitSetpImm(Exp, 0, 2 /*EQ*/, false);
    PredRef FZero = emitSetpImm(Frac, 0, 2 /*EQ*/, false);
    FZero.Neg = !FZero.Neg;
    return combinePreds(EZero, FZero, 0 /*AND*/);
  };
  auto GetNeg = [&]() { return emitSetpImm(A, 0, 0 /*LT*/, false); };
  auto ApplySign = [&](PredRef Base, bool WantNeg) {
    PredRef S = GetNeg();
    if (!WantNeg)
      S.Neg = !S.Neg;
    return combinePreds(S, Base, 0 /*AND*/);
  };
  if (Mask == 0x0003u)
    return GetNaN();
  if (Mask == 0x0204u)
    return GetInf();
  if (Mask == 0x0060u)
    return GetZero();
  if (Mask == 0x0108u)
    return GetNormal();
  if (Mask == 0x0090u)
    return GetSub();
  if (Mask == 0x01f8u) { // finite = !(NaN | Inf)
    PredRef Pn = GetNaN();
    PredRef Pi = GetInf();
    PredRef R = combinePreds(Pn, Pi, 1 /*OR*/);
    R.Neg = !R.Neg;
    return R;
  }
  unsigned Pop = 0;
  for (unsigned M = Mask; M; M &= M - 1)
    ++Pop;
  if (Pop > 4) {
    PredRef Comp = emitFPClass(X, (~Mask) & 0x3ffu);
    Comp.Neg = !Comp.Neg;
    return Comp;
  }
  auto ClassPred = [&](unsigned Bit) -> PredRef {
    switch (Bit) {
    case 0: { // sNaN
      PredRef Pn = GetNaN();
      Register Q = emitLOP3Reg(A, materializeConst(0x400000u), KGPU::RZ, 0xC0);
      PredRef Quiet = emitSetpImm(Q, 0, 3 /*NE*/, false);
      Quiet.Neg = !Quiet.Neg;
      return combinePreds(Pn, Quiet, 0 /*AND*/);
    }
    case 1: { // qNaN
      PredRef Pn = GetNaN();
      Register Q = emitLOP3Reg(A, materializeConst(0x400000u), KGPU::RZ, 0xC0);
      PredRef Quiet = emitSetpImm(Q, 0, 3 /*NE*/, false);
      return combinePreds(Pn, Quiet, 0);
    }
    case 2: // NegInf
      return ApplySign(GetInf(), true);
    case 3: // NegNormal
      return ApplySign(GetNormal(), true);
    case 4: // NegSubnormal
      return ApplySign(GetSub(), true);
    case 5: // NegZero
      return ApplySign(GetZero(), true);
    case 6: // PosZero
      return ApplySign(GetZero(), false);
    case 7: // PosSubnormal
      return ApplySign(GetSub(), false);
    case 8: // PosNormal
      return ApplySign(GetNormal(), false);
    case 9: // PosInf
      return ApplySign(GetInf(), false);
    default:
      return PredRef{KGPU::PT, true, false};
    }
  };
  bool Have = false;
  PredRef Result;
  for (unsigned Bit = 0; Bit < 10; ++Bit) {
    if ((Mask & (1u << Bit)) == 0)
      continue;
    PredRef P = ClassPred(Bit);
    if (!Have) {
      Result = P;
      Have = true;
    } else {
      Result = combinePreds(Result, P, 1 /*OR*/);
    }
  }
  if (!Have)
    return PredRef{KGPU::PT, true, false};
  return Result;
}

Register KGPUISel::emitSqrtFReg(Register A) {
  requireNativeFP("sqrtf lowering");
  Register R = emitMUFUReg(A, 3 /*RSQ*/);
  Register Half = materializeConst(0x3f000000u);
  Register OneHalf = materializeConst(0x3fc00000u);
  for (int I = 0; I < 2; ++I) {
    // Keep intermediate magnitudes near 1: 0.5*(x*r)*r avoids underflowing
    // 0.5*x for tiny normal inputs under FTZ.
    Register XR = emitFMulReg(A, R);
    Register T = emitFMulReg(XR, R);
    Register HalfT = emitFMulReg(T, Half);
    Register U = emitFAddReg(OneHalf, HalfT, true);
    R = emitFMulReg(R, U);
  }
  Register S = emitFMulReg(A, R);
  // One fused residual correction removes the 1-ulp seed/rounding bias:
  // err = fma(-S, S, A), S = S + err * (0.5 * R).
  Register Err = emitFFmaReg(S, S, A, 2 /*neg src0*/);
  Register HalfR = emitFMulReg(Half, R);
  Register Corr = emitFMulReg(Err, HalfR);
  S = emitFAddReg(S, Corr, false);
  Register QNaN = materializeConst(0x7fc00000u);
  Register PosInf = materializeConst(0x7f800000u);
  Register SignZero = emitFPAndMask(A, 0x80000000u);
  PredRef PZero = emitFPCompareReg(A, KGPU::RZ, 2 /*EQ*/);
  PredRef PNeg = emitFPCompareReg(A, KGPU::RZ, 0 /*LT*/);
  PredRef PInf = emitFPCompareReg(A, PosInf, 2 /*EQ*/);
  PredRef PNaN = emitFPCompareReg(A, KGPU::RZ, 7 /*NAN*/);
  Register Res = S;
  Res = emitSel(PosInf, Res, false, PInf);
  Res = emitSel(SignZero, Res, false, PZero);
  Res = emitSel(QNaN, Res, false, PNeg);
  Res = emitSel(QNaN, Res, false, PNaN);
  return Res;
}

Register KGPUISel::emitFDivReg(Register A, Register B) {
  requireNativeFP("floating-point division");
  Register Two = materializeConst(0x40000000u);
  // Scale both operands by a power of two when |B| is extreme so MUFU.RCP
  // and the Newton intermediates stay normal under FTZ/DAZ. Scaling is exact
  // and leaves the quotient unchanged.
  Register BigThresh = materializeConst(0x71800000u);   // 2^100
  Register SmallThresh = materializeConst(0x0d800000u); // 2^-100
  Register ScaleDown = materializeConst(0x1f800000u);   // 2^-64
  Register ScaleUp = materializeConst(0x5f800000u);     // 2^64
  Register Scale = materializeConst(0x3f800000u);       // 1.0
  PredRef PBigB = emitFPCompareReg(B, BigThresh, 4 /*GT*/);
  PredRef PSmallB = emitFPCompareReg(B, SmallThresh, 0 /*LT*/);
  Scale = emitSel(ScaleDown, Scale, false, PBigB);
  Scale = emitSel(ScaleUp, Scale, false, PSmallB);
  Register AS = emitFMulReg(A, Scale);
  Register BS = emitFMulReg(B, Scale);
  Register R0 = emitMUFUReg(BS, 2 /*RCP*/);
  Register T = emitFMulReg(BS, R0);
  Register U = emitFAddReg(Two, T, true);
  Register R1 = emitFMulReg(R0, U);
  T = emitFMulReg(BS, R1);
  U = emitFAddReg(Two, T, true);
  Register R2 = emitFMulReg(R1, U);
  Register Q = emitFMulReg(AS, R2);
  Register BQ = emitFMulReg(BS, Q);
  Register Err = emitFAddReg(AS, BQ, true);
  Register Corr = emitFMulReg(Err, R2);
  Register Q2 = emitFAddReg(Q, Corr, false);
  Register QNaN = materializeConst(0x7fc00000u);
  Register Xor = emitLOP3Reg(A, B, KGPU::RZ, 0x3c);
  Register Sgn = emitFPAndMask(Xor, 0x80000000u);
  Register InfBits = materializeConst(0x7f800000u);
  Register SignInf = emitLOP3Reg(Sgn, InfBits, KGPU::RZ, 0xfc);
  Register AbsA = emitFPAndMask(A, 0x7fffffffu);
  Register AbsB = emitFPAndMask(B, 0x7fffffffu);
  PredRef PNaN = emitFPCompareReg(A, B, 7 /*NAN*/);
  PredRef PA0 = emitFPCompareReg(A, KGPU::RZ, 2 /*EQ*/);
  PredRef PB0 = emitFPCompareReg(B, KGPU::RZ, 2 /*EQ*/);
  PredRef PAInf = emitFPCompareReg(AbsA, InfBits, 2);
  PredRef PBInf = emitFPCompareReg(AbsB, InfBits, 2);
  Register Res = Q2;
  Res = emitSel(SignInf, Res, false, PAInf);
  Res = emitSel(Sgn, Res, false, PBInf);
  Res = emitSel(Sgn, Res, false, PA0);
  Res = emitSel(SignInf, Res, false, PB0);
  Res = emitSel(QNaN, Res, false, combinePreds(PA0, PB0, 0));
  Res = emitSel(QNaN, Res, false, combinePreds(PAInf, PBInf, 0));
  Res = emitSel(QNaN, Res, false, PNaN);
  return Res;
}

KGPUISel::PredRef KGPUISel::combinePreds(const PredRef &A, const PredRef &B,
                                         unsigned Comb) {
  Register GA = predicateToGPR(A);
  Register GB = predicateToGPR(B);
  uint32_t Lut = Comb == 0 ? 0xC0u : (Comb == 1 ? 0xFCu : 0x3Cu);
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::LOP3);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(GA);
  MIB.addReg(GB);
  MIB.addReg(KGPU::RZ);
  MIB.addImm(static_cast<int64_t>(Lut));
  addGuard(MIB);
  return emitSetpImm(D, 0, 3 /*NE*/, false);
}

Register KGPUISel::emitSel(Register A, Register B, bool BUR,
                           const PredRef &P, unsigned Comb) {
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(BUR ? KGPU::SEL_UR : KGPU::SEL_R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(A);
  MIB.addReg(B);
  MIB.addReg(P.Reg);
  MIB.addImm(P.Neg ? 1 : 0);
  MIB.addImm(static_cast<int64_t>(Comb));
  addGuard(MIB);
  return D;
}

KGPUISel::PredRef KGPUISel::emitCompare(Value *LHS, Value *RHS,
                                        CmpInst::Predicate P) {
  Type *Ty = LHS->getType();
  unsigned Bits = 32;
  if (Ty->isIntegerTy())
    Bits = Ty->getIntegerBitWidth();
  else if (Ty->isPointerTy())
    Bits = 32;
  else if (Ty->isFloatTy())
    Bits = 32;

  bool Unsigned = false;
  unsigned Cmp = cmpCode(P, Unsigned);

  if (Bits == 1) {
    Register A = predicateToGPR(getPred(LHS));
    Register B = predicateToGPR(getPred(RHS));
    if (Cmp == 2)
      return emitSetp(A, B, false, 2, false);
    if (Cmp == 3)
      return emitSetp(A, B, false, 3, false);
    return emitSetp(A, B, false, Cmp, Unsigned);
  }

  if (Bits == 64) {
    ValueRef A = getVal(LHS);
    ValueRef B = getVal(RHS);
    if (!A.Is64 || !B.Is64)
      fail("64-bit comparison operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    return emitI64Compare(A, B, P);
  }

  bool SignedExt = !Unsigned && Cmp != 2 && Cmp != 3;
  auto EffectiveConst = [&](const ConstantInt *C, int32_t &Out) {
    int32_t Val = SignedExt ? static_cast<int32_t>(C->getSExtValue())
                            : static_cast<int32_t>(
                                  static_cast<uint32_t>(C->getZExtValue()));
    int32_t Enc = static_cast<int16_t>(Val);
    if (Enc != Val)
      return false;
    Out = Enc;
    return true;
  };
  auto *CR = dyn_cast<ConstantInt>(RHS);
  auto *CL = dyn_cast<ConstantInt>(LHS);
  int32_t ExtC = 0;
  if (CR && EffectiveConst(CR, ExtC)) {
    ValueRef A = getVal32(LHS, SignedExt);
    Register AG = asGPRVal(A);
    return emitSetpImm(AG, ExtC, Cmp, Unsigned);
  }
  if (CL && EffectiveConst(CL, ExtC)) {
    ValueRef B = getVal32(RHS, SignedExt);
    Register BG = asGPRVal(B);
    CmpInst::Predicate Swapped = ICmpInst::getSwappedPredicate(P);
    bool SU = false;
    unsigned SC = cmpCode(Swapped, SU);
    return emitSetpImm(BG, ExtC, SC, SU);
  }
  ValueRef A = getVal32(LHS, SignedExt);
  ValueRef B = getVal32(RHS, SignedExt);
  Register AG = asGPRVal(A);
  if (B.Uniform) {
    return emitSetp(AG, B.Reg, true, Cmp, Unsigned);
  }
  Register BG = asGPRVal(B);
  return emitSetp(AG, BG, false, Cmp, Unsigned);
}

void KGPUISel::emitComparePredicate(ICmpInst *Cmp, bool Uniform) {
  (void)Uniform;
  PredRef P = emitCompare(Cmp->getOperand(0), Cmp->getOperand(1),
                          Cmp->getPredicate());
  Preds[Cmp] = P;
}

KGPUISel::ValueRef KGPUISel::emitAdd32(ValueRef A, ValueRef B) {
  if (A.Uniform && B.Uniform) {
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::UIADD3);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(A.Reg);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::URZ);
    MIB.addImm(0);
    addUniformGuard(MIB);
    return ValueRef{D, true, Register(), false, 32};
  }
  if (A.Uniform != B.Uniform) {
    Register Vec = A.Uniform ? asGPRVal(B) : asGPRVal(A);
    Register UR = A.Uniform ? A.Reg : B.Reg;
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IADD3_UR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(Vec);
    MIB.addReg(KGPU::RZ);
    MIB.addReg(UR);
    MIB.addImm(1); // src2 UR
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  }
  Register AG = asGPRVal(A);
  Register BG = asGPRVal(B);
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(AG);
  MIB.addReg(BG);
  MIB.addReg(KGPU::RZ);
  MIB.addImm(0);
  addGuard(MIB);
  return ValueRef{D, false, Register(), false, 32};
}

KGPUISel::ValueRef KGPUISel::emitSub32(ValueRef A, ValueRef B) {
  if (A.Uniform && B.Uniform) {
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::UIADD3);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(A.Reg);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::URZ);
    MIB.addImm(4); // neg rb
    addUniformGuard(MIB);
    return ValueRef{D, true, Register(), false, 32};
  }
  if (A.Uniform && !B.Uniform) {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IADD3_UR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::RZ);
    MIB.addReg(A.Reg);
    MIB.addImm(1 | 2); // src2 UR, neg ra
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  }
  if (!A.Uniform && B.Uniform) {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IADD3_UR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(A.Reg);
    MIB.addReg(KGPU::RZ);
    MIB.addReg(B.Reg);
    MIB.addImm(1 | 8); // src2 UR, neg c
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  }
  Register AG = asGPRVal(A);
  Register BG = asGPRVal(B);
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(AG);
  MIB.addReg(BG);
  MIB.addReg(KGPU::RZ);
  MIB.addImm(4); // neg rb
  addGuard(MIB);
  return ValueRef{D, false, Register(), false, 32};
}

KGPUISel::ValueRef KGPUISel::emitMul32(ValueRef A, ValueRef B, bool High,
                                       bool Signed) {
  uint64_t Sub = (High ? 2ULL : 0ULL) | (Signed ? 0ULL : 4ULL);
  if (A.Uniform && B.Uniform) {
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::UIMAD);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(A.Reg);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::URZ);
    MIB.addImm(static_cast<int64_t>(Sub));
    addUniformGuard(MIB);
    return ValueRef{D, true, Register(), false, 32};
  }
  Register D = newGPR();
  if (A.Uniform && !B.Uniform) {
    MachineInstrBuilder MIB = startMI(KGPU::IMAD_UR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(B.Reg);
    MIB.addReg(A.Reg);
    MIB.addReg(KGPU::RZ);
    MIB.addImm(static_cast<int64_t>(Sub | (1ULL << 5)));
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  }
  if (!A.Uniform && B.Uniform) {
    MachineInstrBuilder MIB = startMI(KGPU::IMAD_UR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(A.Reg);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::RZ);
    MIB.addImm(static_cast<int64_t>(Sub | (1ULL << 5)));
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  }
  Register AG = asGPRVal(A);
  Register BG = asGPRVal(B);
  MachineInstrBuilder MIB = startMI(KGPU::IMAD_RR);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(AG);
  MIB.addReg(BG);
  MIB.addReg(KGPU::RZ);
  MIB.addImm(static_cast<int64_t>(Sub));
  addGuard(MIB);
  return ValueRef{D, false, Register(), false, 32};
}

KGPUISel::ValueRef KGPUISel::emitBitwise32(ValueRef A, ValueRef B,
                                           unsigned OpKind) {
  uint32_t Lut = 0;
  for (unsigned i = 0; i < 8; ++i) {
    unsigned av = (i >> 2) & 1, bv = (i >> 1) & 1;
    unsigned v = OpKind == 0 ? (av & bv) : (OpKind == 1 ? (av | bv) : (av ^ bv));
    if (v)
      Lut |= (1u << i);
  }
  if (A.Uniform && B.Uniform) {
    Register D = newUR();
    MachineInstrBuilder MIB = startMI(KGPU::ULOP3);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(A.Reg);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::URZ);
    MIB.addImm(static_cast<int64_t>(Lut));
    addUniformGuard(MIB);
    return ValueRef{D, true, Register(), false, 32};
  }
  Register AG = asGPRVal(A);
  Register BG = asGPRVal(B);
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::LOP3);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(AG);
  MIB.addReg(BG);
  MIB.addReg(KGPU::RZ);
  MIB.addImm(static_cast<int64_t>(Lut));
  addGuard(MIB);
  return ValueRef{D, false, Register(), false, 32};
}

KGPUISel::ValueRef KGPUISel::emitShift32(ValueRef A, ValueRef B,
                                         bool ShiftUniform, uint32_t CAmt,
                                         unsigned Kind, bool HaveConst) {
  if (HaveConst && CAmt < 32) {
    if (A.Uniform) {
      Register D = newUR();
      MachineInstrBuilder MIB = startMI(KGPU::ULOPI);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(A.Reg);
      MIB.addImm(static_cast<int64_t>(CAmt));
      MIB.addImm(static_cast<int64_t>(Kind == 0 ? 3 : (Kind == 1 ? 4 : 5)));
      addUniformGuard(MIB);
      return ValueRef{D, true, Register(), false, 32};
    }
    Register AG = asGPRVal(A);
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::SHFI);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(AG);
    MIB.addImm(static_cast<int64_t>(CAmt));
    MIB.addImm(static_cast<int64_t>(Kind));
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  }
  if (HaveConst) {
    B = ValueRef{materializeConst(CAmt), false, Register(), false, 32};
    ShiftUniform = false;
  }
  Register AG = asGPRVal(A);
  if (ShiftUniform) {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::SHF_UR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(AG);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::RZ);
    MIB.addImm(static_cast<int64_t>(1 | (Kind << 1)));
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  }
  Register BG = asGPRVal(B);
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::SHF_R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(AG);
  MIB.addReg(BG);
  MIB.addReg(KGPU::RZ);
  MIB.addImm(static_cast<int64_t>(Kind << 1));
  addGuard(MIB);
  return ValueRef{D, false, Register(), false, 32};
}

KGPUISel::ValueRef KGPUISel::emitMinMax32(ValueRef A, ValueRef B, bool IsMax,
                                          bool Signed) {
  Register AG = asGPRVal(A);
  uint64_t Sub = (IsMax ? 2ULL : 0ULL) | (Signed ? 0ULL : 4ULL);
  if (B.Uniform) {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IMNMX_UR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(AG);
    MIB.addReg(B.Reg);
    MIB.addImm(static_cast<int64_t>(Sub | 1ULL));
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  }
  Register BG = asGPRVal(B);
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(KGPU::IMNMX_R);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(AG);
  MIB.addReg(BG);
  MIB.addImm(static_cast<int64_t>(Sub));
  addGuard(MIB);
  return ValueRef{D, false, Register(), false, 32};
}

KGPUISel::ValueRef KGPUISel::emitUDivRem32(ValueRef A, ValueRef B, bool Rem,
                                           bool Signed) {
  Register AG = asGPRVal(A);
  Register BG = asGPRVal(B);
  Register One = materializeConst(1);
  Register SignAReg = KGPU::RZ;
  Register SignQReg = KGPU::RZ;
  if (Signed) {
    PredRef PA = emitSetp(AG, KGPU::RZ, false, 0, false);
    PredRef PB = emitSetp(BG, KGPU::RZ, false, 0, false);
    SignAReg = predicateToGPR(PA);
    Register SignBReg = predicateToGPR(PB);
    Register NegA = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
      MIB.addReg(NegA, RegState::Define);
      MIB.addReg(AG);
      MIB.addReg(KGPU::RZ);
      MIB.addReg(KGPU::RZ);
      MIB.addImm(2); // neg ra
      addGuard(MIB);
    }
    AG = emitSel(NegA, AG, false, PA);
    Register NegB = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
      MIB.addReg(NegB, RegState::Define);
      MIB.addReg(BG);
      MIB.addReg(KGPU::RZ);
      MIB.addReg(KGPU::RZ);
      MIB.addImm(2);
      addGuard(MIB);
    }
    BG = emitSel(NegB, BG, false, PB);
    Register Xor = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::LOP3);
      MIB.addReg(Xor, RegState::Define);
      MIB.addReg(SignAReg);
      MIB.addReg(SignBReg);
      MIB.addReg(KGPU::RZ);
      MIB.addImm(0x3C);
      addGuard(MIB);
    }
    SignQReg = Xor;
  }
  Register Q = KGPU::RZ;
  Register R = KGPU::RZ;
  Register CurA = AG;
  for (unsigned i = 0; i < 32; ++i) {
    Register Bit = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::SHFI);
      MIB.addReg(Bit, RegState::Define);
      MIB.addReg(CurA);
      MIB.addImm(31);
      MIB.addImm(1);
      addGuard(MIB);
    }
    Register NA = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::SHFI);
      MIB.addReg(NA, RegState::Define);
      MIB.addReg(CurA);
      MIB.addImm(1);
      MIB.addImm(0);
      addGuard(MIB);
    }
    Register Rsh = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::SHFI);
      MIB.addReg(Rsh, RegState::Define);
      MIB.addReg(R);
      MIB.addImm(1);
      MIB.addImm(0);
      addGuard(MIB);
    }
    Register Nr = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
      MIB.addReg(Nr, RegState::Define);
      MIB.addReg(Rsh);
      MIB.addReg(Bit);
      MIB.addReg(KGPU::RZ);
      MIB.addImm(0);
      addGuard(MIB);
    }
    Register Diff = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
      MIB.addReg(Diff, RegState::Define);
      MIB.addReg(Nr);
      MIB.addReg(BG);
      MIB.addReg(KGPU::RZ);
      MIB.addImm(4);
      addGuard(MIB);
    }
    PredRef Ge = emitSetp(Nr, BG, false, 5, true);
    Register NewR = emitSel(Diff, Nr, false, Ge);
    Register QB = emitSel(One, Register(KGPU::RZ), false, Ge);
    Register Qsh = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::SHFI);
      MIB.addReg(Qsh, RegState::Define);
      MIB.addReg(Q);
      MIB.addImm(1);
      MIB.addImm(0);
      addGuard(MIB);
    }
    Register NQ = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
      MIB.addReg(NQ, RegState::Define);
      MIB.addReg(Qsh);
      MIB.addReg(QB);
      MIB.addReg(KGPU::RZ);
      MIB.addImm(0);
      addGuard(MIB);
    }
    CurA = NA;
    R = NewR;
    Q = NQ;
  }
  if (Signed) {
    Register SignSel = Rem ? SignAReg : SignQReg;
    PredRef NegP = emitSetp(SignSel, KGPU::RZ, false, 3, false);
    Register V = Rem ? R : Q;
    Register NegV = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
      MIB.addReg(NegV, RegState::Define);
      MIB.addReg(V);
      MIB.addReg(KGPU::RZ);
      MIB.addReg(KGPU::RZ);
      MIB.addImm(2);
      addGuard(MIB);
    }
    Register Res = emitSel(NegV, V, false, NegP);
    return ValueRef{Res, false, Register(), false, 32};
  }
  return ValueRef{Rem ? R : Q, false, Register(), false, 32};
}


static bool isUniformIR(const Value *V) {
  if (isa<Constant>(V))
    return true;
  if (const auto *CI = dyn_cast<CallInst>(V)) {
    if (const Function *F = CI->getCalledFunction()) {
      StringRef N = F->getName();
      if (N.starts_with("llvm.kgpu.param.load") ||
          N == "llvm.kgpu.read.ctaid.x" || N == "llvm.kgpu.read.ctaid.y" ||
          N == "llvm.kgpu.read.ctaid.z" || N == "llvm.kgpu.read.ntid.x" ||
          N == "llvm.kgpu.read.warpid" ||
          N == "llvm.kgpu.read.nctaid.x" ||
          N == "llvm.kgpu.read.nctaid.y" ||
          N == "llvm.kgpu.read.nctaid.z")
        return true;
    }
    return false;
  }
  if (const auto *BO = dyn_cast<BinaryOperator>(V))
    return isUniformIR(BO->getOperand(0)) && isUniformIR(BO->getOperand(1));
  if (const auto *Cast = dyn_cast<CastInst>(V))
    return isUniformIR(Cast->getOperand(0));
  if (const auto *Sel = dyn_cast<SelectInst>(V))
    return isUniformIR(Sel->getCondition()) &&
           isUniformIR(Sel->getTrueValue()) &&
           isUniformIR(Sel->getFalseValue());
  return false;
}

namespace {

bool matchScaleVal(const Value *V, int &ScaleCode, const Value *&Base) {
  if (const auto *Sh = dyn_cast<BinaryOperator>(V)) {
    if (Sh->getOpcode() == Instruction::Shl) {
    if (auto *C = dyn_cast<ConstantInt>(Sh->getOperand(1))) {
      unsigned K = static_cast<unsigned>(C->getZExtValue());
      if (K == 1 || K == 2 || K == 4) {
        ScaleCode = K == 1 ? 1 : (K == 2 ? 2 : 3);
        Base = Sh->getOperand(0);
        return true;
      }
    }
    }
  }
  if (const auto *BO = dyn_cast<BinaryOperator>(V)) {
    if (BO->getOpcode() == Instruction::Mul) {
      for (unsigned i = 0; i < 2; ++i) {
        if (auto *C = dyn_cast<ConstantInt>(BO->getOperand(i))) {
          unsigned K = static_cast<unsigned>(C->getZExtValue());
          if (K == 2 || K == 4 || K == 16) {
            ScaleCode = K == 2 ? 1 : (K == 4 ? 2 : 3);
            Base = BO->getOperand(1 - i);
            return true;
          }
        }
      }
    }
  }
  return false;
}

} // namespace

KGPUISel::ValueRef KGPUISel::emitAdd(Value *L, Value *R, unsigned Bits) {
  if (Bits < 32) {
    ValueRef A = getVal32(L, false);
    ValueRef B = getVal32(R, false);
    ValueRef S = emitAdd32(A, B);
    Register D = truncate32(S.Reg, Bits);
    return ValueRef{D, S.Uniform, Register(), false, Bits};
  }
  if (Bits == 64) {
    ValueRef A = getVal(L);
    ValueRef B = getVal(R);
    if (!A.Is64 || !B.Is64)
      fail("64-bit add operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    return emitI64Add(A, B, false);
  }
  if (Bits != 32)
    fail("unsupported integer add width " + Twine(Bits) + " in kernel '" +
         MF->getFunction().getName() + "'");

  int Code = 0;
  const Value *Base = nullptr;
  auto MatchScaled = [&](Value *V) {
    if (Values.count(V))
      return false;
    if (!V->hasOneUse())
      return false;
    return matchScaleVal(V, Code, Base);
  };
  auto ScaledAdd = [&](Value *Other, const Value *SBase, int SCode) {
    ValueRef O = getVal32(Other, false);
    ValueRef B = getVal32(SBase, false);
    uint64_t Sub = static_cast<uint64_t>(SCode) << 4;
    if (O.Uniform && B.Uniform) {
      Register D = newUR();
      MachineInstrBuilder MIB = startMI(KGPU::UIADD3);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(O.Reg);
      MIB.addReg(B.Reg);
      MIB.addReg(KGPU::URZ);
      MIB.addImm(static_cast<int64_t>(Sub));
      addUniformGuard(MIB);
      return ValueRef{D, true, Register(), false, 32};
    }
    if (O.Uniform && !B.Uniform) {
      Register D = newGPR();
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_UR);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(KGPU::RZ);
      MIB.addReg(B.Reg);
      MIB.addReg(O.Reg);
      MIB.addImm(static_cast<int64_t>(1 | Sub));
      addGuard(MIB);
      return ValueRef{D, false, Register(), false, 32};
    }
    Register OG = asGPRVal(O);
    Register BG = asGPRVal(B);
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(OG);
    MIB.addReg(BG);
    MIB.addReg(KGPU::RZ);
    MIB.addImm(static_cast<int64_t>(Sub));
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  };

  if (MatchScaled(R))
    return ScaledAdd(L, Base, Code);
  if (MatchScaled(L))
    return ScaledAdd(R, Base, Code);

  auto TryFuseMad = [&](Value *V, Value *Other, ValueRef &Out) -> bool {
    auto *Mul = dyn_cast<BinaryOperator>(V);
    if (!Mul || Mul->getOpcode() != Instruction::Mul)
      return false;
    if (Values.count(V) || !V->hasOneUse())
      return false;
    ValueRef A = getVal32(Mul->getOperand(0), false);
    ValueRef B = getVal32(Mul->getOperand(1), false);
    if (A.Uniform && B.Uniform) {
      ValueRef M = emitMul32(A, B, false, false);
      Values[V] = M;
      return false;
    }
    ValueRef C = getVal32(Other, false);
    if (A.Uniform && B.Uniform && C.Uniform) {
      Register D = newUR();
      MachineInstrBuilder MIB = startMI(KGPU::UIMAD);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(A.Reg);
      MIB.addReg(B.Reg);
      MIB.addReg(C.Reg);
      MIB.addImm(0);
      addUniformGuard(MIB);
      Out = ValueRef{D, true, Register(), false, 32};
      return true;
    }
    Register AG = asGPRVal(A);
    Register BG = asGPRVal(B);
    Register CG = asGPRVal(C);
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IMAD_RR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(AG);
    MIB.addReg(BG);
    MIB.addReg(CG);
    MIB.addImm(0);
    addGuard(MIB);
    Out = ValueRef{D, false, Register(), false, 32};
    return true;
  };

  ValueRef Fused;
  if (TryFuseMad(R, L, Fused)) {
    Values[R] = Fused;
    return Fused;
  }
  if (TryFuseMad(L, R, Fused)) {
    Values[L] = Fused;
    return Fused;
  }

  const ConstantInt *CL = dyn_cast<ConstantInt>(L);
  const ConstantInt *CR = dyn_cast<ConstantInt>(R);
  if (CL || CR) {
    const ConstantInt *C = CR ? CR : CL;
    Value *Other = CR ? L : R;
    uint32_t Raw = static_cast<uint32_t>(C->getZExtValue());
    int32_t CS = static_cast<int32_t>(Raw);
    if (CS >= -32768 && CS <= 32767) {
      ValueRef O = getVal32(Other, false);
      if (O.Uniform) {
        Register D = newUR();
        MachineInstrBuilder MIB = startMI(KGPU::UIADDI);
        MIB.addReg(D, RegState::Define);
        MIB.addReg(O.Reg);
        MIB.addImm(static_cast<int64_t>(CS & 0xffff));
        MIB.addImm(0);
        addUniformGuard(MIB);
        return ValueRef{D, true, Register(), false, 32};
      }
      Register OG = asGPRVal(O);
      Register D = newGPR();
      MachineInstrBuilder MIB = startMI(KGPU::IADDI);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(OG);
      MIB.addImm(static_cast<int64_t>(CS & 0xffff));
      MIB.addImm(0);
      addGuard(MIB);
      return ValueRef{D, false, Register(), false, 32};
    }
  }

  if ((CL || CR)) {
    if (CL && !CR) {
      ValueRef B = getVal32(R, false);
      if (B.Uniform) {
        uint32_t Raw = static_cast<uint32_t>(CL->getZExtValue());
        ValueRef U{materializeURConst(Raw), true, Register(), false, 32};
        return emitAdd32(U, B);
      }
    } else if (CR && !CL) {
      ValueRef A = getVal32(L, false);
      if (A.Uniform) {
        uint32_t Raw = static_cast<uint32_t>(CR->getZExtValue());
        ValueRef U{materializeURConst(Raw), true, Register(), false, 32};
        return emitAdd32(A, U);
      }
    }
  }
  ValueRef A = getVal32(L, false);
  ValueRef B = getVal32(R, false);
  return emitAdd32(A, B);
}

KGPUISel::ValueRef KGPUISel::emitSub(Value *L, Value *R, unsigned Bits) {
  if (Bits < 32) {
    ValueRef A = getVal32(L, false);
    ValueRef B = getVal32(R, false);
    ValueRef S = emitSub32(A, B);
    Register D = truncate32(S.Reg, Bits);
    return ValueRef{D, S.Uniform, Register(), false, Bits};
  }
  if (Bits == 64) {
    ValueRef A = getVal(L);
    ValueRef B = getVal(R);
    if (!A.Is64 || !B.Is64)
      fail("64-bit sub operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    return emitI64Add(A, B, true);
  }
  if (Bits != 32)
    fail("unsupported integer sub width " + Twine(Bits) + " in kernel '" +
         MF->getFunction().getName() + "'");

  int Code = 0;
  const Value *Base = nullptr;
  auto MatchScaled = [&](Value *V) {
    if (Values.count(V))
      return false;
    if (!V->hasOneUse())
      return false;
    return matchScaleVal(V, Code, Base);
  };
  auto ScaledSub = [&](Value *Left, int SCode, const Value *SBase) {
    ValueRef LV = getVal32(Left, false);
    ValueRef BV = getVal32(SBase, false);
    uint64_t Sub = 4ULL | (static_cast<uint64_t>(SCode) << 4);
    if (LV.Uniform && BV.Uniform) {
      Register D = newUR();
      MachineInstrBuilder MIB = startMI(KGPU::UIADD3);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(LV.Reg);
      MIB.addReg(BV.Reg);
      MIB.addReg(KGPU::URZ);
      MIB.addImm(static_cast<int64_t>(Sub));
      addUniformGuard(MIB);
      return ValueRef{D, true, Register(), false, 32};
    }
    if (LV.Uniform) {
      Register D = newGPR();
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_UR);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(KGPU::RZ);
      MIB.addReg(BV.Reg);
      MIB.addReg(LV.Reg);
      MIB.addImm(static_cast<int64_t>(1 | Sub));
      addGuard(MIB);
      return ValueRef{D, false, Register(), false, 32};
    }
    Register LG = asGPRVal(LV);
    Register BG = asGPRVal(BV);
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(LG);
    MIB.addReg(BG);
    MIB.addReg(KGPU::RZ);
    MIB.addImm(static_cast<int64_t>(Sub));
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  };
  if (MatchScaled(R))
    return ScaledSub(L, Code, Base);
  if (MatchScaled(L)) {
    ValueRef RV = getVal32(R, false);
    ValueRef BV = getVal32(Base, false);
    uint64_t Sub = 2ULL | (static_cast<uint64_t>(Code) << 4);
    if (RV.Uniform && BV.Uniform) {
      Register D = newUR();
      MachineInstrBuilder MIB = startMI(KGPU::UIADD3);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(RV.Reg);
      MIB.addReg(BV.Reg);
      MIB.addReg(KGPU::URZ);
      MIB.addImm(static_cast<int64_t>(Sub));
      addUniformGuard(MIB);
      return ValueRef{D, true, Register(), false, 32};
    }
    if (RV.Uniform) {
      Register D = newGPR();
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_UR);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(KGPU::RZ);
      MIB.addReg(BV.Reg);
      MIB.addReg(RV.Reg);
      MIB.addImm(static_cast<int64_t>(1 | 8 | (static_cast<uint64_t>(Code) << 4)));
      addGuard(MIB);
      return ValueRef{D, false, Register(), false, 32};
    }
    Register RG = asGPRVal(RV);
    Register BG = asGPRVal(BV);
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(RG);
    MIB.addReg(BG);
    MIB.addReg(KGPU::RZ);
    MIB.addImm(static_cast<int64_t>(Sub));
    addGuard(MIB);
    return ValueRef{D, false, Register(), false, 32};
  }

  const ConstantInt *CL = dyn_cast<ConstantInt>(L);
  const ConstantInt *CR = dyn_cast<ConstantInt>(R);
  if (CL) {
    int32_t CS = static_cast<int32_t>(CL->getZExtValue());
    if (CS >= -32768 && CS <= 32767) {
      ValueRef O = getVal32(R, false);
      if (O.Uniform) {
        Register D = newUR();
        MachineInstrBuilder MIB = startMI(KGPU::UIADDI);
        MIB.addReg(D, RegState::Define);
        MIB.addReg(O.Reg);
        MIB.addImm(static_cast<int64_t>(CS & 0xffff));
        MIB.addImm(1);
        addUniformGuard(MIB);
        return ValueRef{D, true, Register(), false, 32};
      }
      Register OG = asGPRVal(O);
      Register D = newGPR();
      MachineInstrBuilder MIB = startMI(KGPU::IADDI);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(OG);
      MIB.addImm(static_cast<int64_t>(CS & 0xffff));
      MIB.addImm(1);
      addGuard(MIB);
      return ValueRef{D, false, Register(), false, 32};
    }
  }
  if (CR) {
    int32_t CS = static_cast<int32_t>(CR->getZExtValue());
    int64_t NegC = -static_cast<int64_t>(CS);
    if (NegC >= -32768 && NegC <= 32767) {
      ValueRef O = getVal32(L, false);
      if (O.Uniform) {
        Register D = newUR();
        MachineInstrBuilder MIB = startMI(KGPU::UIADDI);
        MIB.addReg(D, RegState::Define);
        MIB.addReg(O.Reg);
        MIB.addImm(static_cast<int64_t>(NegC & 0xffff));
        MIB.addImm(0);
        addUniformGuard(MIB);
        return ValueRef{D, true, Register(), false, 32};
      }
      Register OG = asGPRVal(O);
      Register D = newGPR();
      MachineInstrBuilder MIB = startMI(KGPU::IADDI);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(OG);
      MIB.addImm(static_cast<int64_t>(NegC & 0xffff));
      MIB.addImm(0);
      addGuard(MIB);
      return ValueRef{D, false, Register(), false, 32};
    }
  }
  if ((CL || CR)) {
    if (CL && !CR) {
      ValueRef B = getVal32(R, false);
      if (B.Uniform) {
        uint32_t Raw = static_cast<uint32_t>(CL->getZExtValue());
        ValueRef U{materializeURConst(Raw), true, Register(), false, 32};
        return emitSub32(U, B);
      }
    } else if (CR && !CL) {
      ValueRef A = getVal32(L, false);
      if (A.Uniform) {
        uint32_t Raw = static_cast<uint32_t>(CR->getZExtValue());
        ValueRef U{materializeURConst(Raw), true, Register(), false, 32};
        return emitSub32(A, U);
      }
    }
  }
  ValueRef A = getVal32(L, false);
  ValueRef B = getVal32(R, false);
  return emitSub32(A, B);
}

KGPUISel::ValueRef KGPUISel::emitMul(Value *L, Value *R, unsigned Bits,
                                     bool High, bool Signed) {
  if (Bits < 32) {
    ValueRef A = getVal32(L, false);
    ValueRef B = getVal32(R, false);
    ValueRef P = emitMul32(A, B, High, Signed);
    Register D = truncate32(P.Reg, Bits);
    return ValueRef{D, P.Uniform, Register(), false, Bits};
  }
  if (Bits == 64) {
    ValueRef A = getVal(L);
    ValueRef B = getVal(R);
    if (!A.Is64 || !B.Is64)
      fail("64-bit mul operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    return emitI64Mul(A, B);
  }
  if (Bits != 32)
    fail("unsupported integer mul width " + Twine(Bits) + " in kernel '" +
         MF->getFunction().getName() + "'");

  const ConstantInt *CL = dyn_cast<ConstantInt>(L);
  const ConstantInt *CR = dyn_cast<ConstantInt>(R);
  if (CL || CR) {
    const ConstantInt *C = CR ? CR : CL;
    Value *Other = CR ? L : R;
    uint32_t Raw = static_cast<uint32_t>(C->getZExtValue());
    int32_t CS = static_cast<int32_t>(Raw);
    bool FitsS16 = CS >= -32768 && CS <= 32767;
    bool FitsU16 = Raw <= 65535;
    bool Usable = High ? (Signed ? FitsS16 : FitsU16) : (FitsS16 || FitsU16);
    if (Usable) {
      bool UseUnsigned = High ? !Signed : !FitsS16;
      int64_t Imm = UseUnsigned ? static_cast<int64_t>(Raw)
                                : static_cast<int64_t>(CS & 0xffff);
      uint64_t Sub = (High ? 1ULL : 0ULL) | (UseUnsigned ? 2ULL : 0ULL);
      ValueRef O = getVal32(Other, false);
      if (O.Uniform) {
        Register D = newUR();
        MachineInstrBuilder MIB = startMI(KGPU::UIMULI);
        MIB.addReg(D, RegState::Define);
        MIB.addReg(O.Reg);
        MIB.addImm(Imm);
        MIB.addImm(static_cast<int64_t>(Sub));
        addUniformGuard(MIB);
        return ValueRef{D, true, Register(), false, 32};
      }
      Register OG = asGPRVal(O);
      Register D = newGPR();
      MachineInstrBuilder MIB = startMI(KGPU::IMULI);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(OG);
      MIB.addImm(Imm);
      MIB.addImm(static_cast<int64_t>(Sub));
      addGuard(MIB);
      return ValueRef{D, false, Register(), false, 32};
    }
  }
  if ((CL || CR)) {
    if (CL && !CR) {
      ValueRef B = getVal32(R, false);
      if (B.Uniform) {
        uint32_t Raw = static_cast<uint32_t>(CL->getZExtValue());
        ValueRef U{materializeURConst(Raw), true, Register(), false, 32};
        return emitMul32(U, B, High, Signed);
      }
    } else if (CR && !CL) {
      ValueRef A = getVal32(L, false);
      if (A.Uniform) {
        uint32_t Raw = static_cast<uint32_t>(CR->getZExtValue());
        ValueRef U{materializeURConst(Raw), true, Register(), false, 32};
        return emitMul32(A, U, High, Signed);
      }
    }
  }
  ValueRef A = getVal32(L, false);
  ValueRef B = getVal32(R, false);
  return emitMul32(A, B, High, Signed);
}

KGPUISel::ValueRef KGPUISel::emitUDivRem(Value *L, Value *R, unsigned Bits,
                                         bool Rem, bool Signed) {
  if (Bits < 32) {
    ValueRef A = getVal32(L, Signed);
    ValueRef B = getVal32(R, Signed);
    ValueRef Q = emitUDivRem32(A, B, Rem, Signed);
    Register D = truncate32(Q.Reg, Bits);
    return ValueRef{D, false, Register(), false, Bits};
  }
  if (Bits == 64) {
    ValueRef A = getVal(L);
    ValueRef B = getVal(R);
    if (!A.Is64 || !B.Is64)
      fail("64-bit div operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    return emitI64UDivRem(A, B, Rem, Signed);
  }
  if (Bits != 32)
    fail("unsupported integer division width " + Twine(Bits) + " in kernel '" +
         MF->getFunction().getName() + "'");
  ValueRef A = getVal32(L, Signed);
  ValueRef B = getVal32(R, Signed);
  return emitUDivRem32(A, B, Rem, Signed);
}

KGPUISel::ValueRef KGPUISel::emitShift(BinaryOperator *BO) {
  unsigned Bits = BO->getType()->getIntegerBitWidth();
  unsigned Kind = BO->getOpcode() == Instruction::Shl
                      ? 0
                      : (BO->getOpcode() == Instruction::LShr ? 1 : 2);
  Value *AmtV = BO->getOperand(1);
  ConstantInt *CA = dyn_cast<ConstantInt>(AmtV);
  bool HaveConst = CA != nullptr;
  uint32_t CAmt = HaveConst ? static_cast<uint32_t>(CA->getZExtValue()) : 0;
  if (Bits == 64) {
    ValueRef A = getVal(BO->getOperand(0));
    if (!A.Is64)
      fail("64-bit shift operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    if (HaveConst)
      return emitI64ShiftConst(A, CAmt, Kind);
    ValueRef RawAmt = getVal(AmtV);
    if (RawAmt.Is64) {
      ValueRef Amt32{RawAmt.Reg, false, Register(), false, 32};
      return emitI64Shift(A, Amt32, false, CAmt, false, Kind);
    }
    ValueRef Amt = getVal32(AmtV, false);
    return emitI64Shift(A, Amt, Amt.Uniform, CAmt, false, Kind);
  }
  bool SignedA = Kind == 2;
  ValueRef A = getVal32(BO->getOperand(0), SignedA);
  if (Bits < 32) {
    ValueRef B;
    bool BUniform = false;
    if (!HaveConst) {
      B = getVal32(AmtV, false);
      BUniform = B.Uniform;
    }
    ValueRef S = emitShift32(A, B, BUniform, CAmt, Kind, HaveConst);
    Register D = truncate32(S.Reg, Bits);
    return ValueRef{D, S.Uniform, Register(), false, Bits};
  }
  ValueRef B;
  bool BUniform = false;
  if (!HaveConst) {
    B = getVal32(AmtV, false);
    BUniform = B.Uniform;
  }
  return emitShift32(A, B, BUniform, CAmt, Kind, HaveConst);
}

KGPUISel::ValueRef KGPUISel::emitLogical(BinaryOperator *BO) {
  unsigned Bits = BO->getType()->getIntegerBitWidth();
  unsigned OpKind = BO->getOpcode() == Instruction::And
                        ? 0
                        : (BO->getOpcode() == Instruction::Or ? 1 : 2);
  Value *L = BO->getOperand(0);
  Value *R = BO->getOperand(1);
  if (Bits == 64) {
    ValueRef A = getVal(L);
    ValueRef B = getVal(R);
    if (!A.Is64 || !B.Is64)
      fail("64-bit logical operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    return emitI64Logical(A, B, OpKind);
  }
  if (Bits == 32) {
    const ConstantInt *CL = dyn_cast<ConstantInt>(L);
    const ConstantInt *CR = dyn_cast<ConstantInt>(R);
    const ConstantInt *C = CL ? CL : CR;
    Value *Other = CL ? R : L;
    if (C) {
      uint32_t Raw = static_cast<uint32_t>(C->getZExtValue());
      if (BO->getOpcode() == Instruction::Xor && Raw == 0xFFFFFFFFu) {
        ValueRef O = getVal32(Other, false);
        if (O.Uniform) {
          Register D = newUR();
          MachineInstrBuilder MIB = startMI(KGPU::ULOP3);
          MIB.addReg(D, RegState::Define);
          MIB.addReg(O.Reg);
          MIB.addReg(KGPU::URZ);
          MIB.addReg(KGPU::URZ);
          MIB.addImm(0x0F);
          addUniformGuard(MIB);
          return ValueRef{D, true, Register(), false, 32};
        }
        Register OG = asGPRVal(O);
        Register D = newGPR();
        MachineInstrBuilder MIB = startMI(KGPU::LOP3);
        MIB.addReg(D, RegState::Define);
        MIB.addReg(OG);
        MIB.addReg(KGPU::RZ);
        MIB.addReg(KGPU::RZ);
        MIB.addImm(0x0F);
        addGuard(MIB);
        return ValueRef{D, false, Register(), false, 32};
      }
      if (Raw <= 0xFFFFu || (Raw >> 16) == 0xFFFFu) {
        unsigned Sub = 0;
        uint32_t Imm = 0;
        if (BO->getOpcode() == Instruction::And) {
          if (Raw <= 0xFFFFu) {
            Sub = 0;
            Imm = Raw;
          } else {
            Sub = 3;
            Imm = (~Raw) & 0xFFFFu;
          }
        } else if (BO->getOpcode() == Instruction::Or && Raw <= 0xFFFFu) {
          Sub = 1;
          Imm = Raw;
        } else if (BO->getOpcode() == Instruction::Xor && Raw <= 0xFFFFu) {
          Sub = 2;
          Imm = Raw;
        } else {
          goto GenericLogical;
        }
        ValueRef O = getVal32(Other, false);
        if (O.Uniform && Sub <= 2) {
          Register D = newUR();
          MachineInstrBuilder MIB = startMI(KGPU::ULOPI);
          MIB.addReg(D, RegState::Define);
          MIB.addReg(O.Reg);
          MIB.addImm(static_cast<int64_t>(Imm));
          MIB.addImm(static_cast<int64_t>(Sub));
          addUniformGuard(MIB);
          return ValueRef{D, true, Register(), false, 32};
        }
        if (O.Uniform) {
          ValueRef U{materializeURConst(Raw), true, Register(), false, 32};
          return emitBitwise32(O, U, OpKind);
        }
        Register OG = asGPRVal(O);
        Register D = newGPR();
        MachineInstrBuilder MIB = startMI(KGPU::LOPI);
        MIB.addReg(D, RegState::Define);
        MIB.addReg(OG);
        MIB.addImm(static_cast<int64_t>(Imm));
        MIB.addImm(static_cast<int64_t>(Sub));
        addGuard(MIB);
        return ValueRef{D, false, Register(), false, 32};
      }
    }
  GenericLogical:;
  }
  if (Bits == 32) {
    const ConstantInt *CL = dyn_cast<ConstantInt>(L);
    const ConstantInt *CR = dyn_cast<ConstantInt>(R);
    if (CL && !CR) {
      ValueRef O = getVal32(R, false);
      if (O.Uniform) {
        uint32_t Raw = static_cast<uint32_t>(CL->getZExtValue());
        ValueRef U{materializeURConst(Raw), true, Register(), false, 32};
        return emitBitwise32(O, U, OpKind);
      }
    } else if (CR && !CL) {
      ValueRef O = getVal32(L, false);
      if (O.Uniform) {
        uint32_t Raw = static_cast<uint32_t>(CR->getZExtValue());
        ValueRef U{materializeURConst(Raw), true, Register(), false, 32};
        return emitBitwise32(O, U, OpKind);
      }
    }
  }
  ValueRef A = getVal32(L, false);
  ValueRef B = getVal32(R, false);
  ValueRef Res = emitBitwise32(A, B, OpKind);
  if (Bits < 32) {
    Register D = truncate32(Res.Reg, Bits);
    return ValueRef{D, Res.Uniform, Register(), false, Bits};
  }
  return Res;
}

KGPUISel::ValueRef KGPUISel::emitMinMax(Value *L, Value *R, bool IsMax,
                                        bool Signed, unsigned Bits) {
  if (Bits == 64) {
    ValueRef A = getVal(L);
    ValueRef B = getVal(R);
    if (!A.Is64 || !B.Is64)
      fail("64-bit min/max operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    PredRef Cmp = emitI64Compare(
        A, B,
        Signed ? (IsMax ? ICmpInst::ICMP_SGT : ICmpInst::ICMP_SLT)
               : (IsMax ? ICmpInst::ICMP_UGT : ICmpInst::ICMP_ULT));
    return emitI64Select(A, B, Cmp);
  }
  if (Bits < 32) {
    ValueRef A = getVal32(L, Signed);
    ValueRef B = getVal32(R, Signed);
    ValueRef Res = emitMinMax32(A, B, IsMax, Signed);
    Register D = truncate32(Res.Reg, Bits);
    return ValueRef{D, false, Register(), false, Bits};
  }
  if (Bits != 32)
    fail("unsupported integer min/max width " + Twine(Bits) + " in kernel '" +
         MF->getFunction().getName() + "'");
  const ConstantInt *CL = dyn_cast<ConstantInt>(L);
  const ConstantInt *CR = dyn_cast<ConstantInt>(R);
  if (CL || CR) {
    const ConstantInt *C = CR ? CR : CL;
    Value *Other = CR ? L : R;
    int32_t CS = static_cast<int32_t>(static_cast<uint32_t>(C->getZExtValue()));
    bool Usable = Signed ? (CS >= -32768 && CS <= 32767)
                         : (CS >= 0 && CS <= 32767);
    if (Usable) {
      ValueRef O = getVal32(Other, Signed);
      Register OG = asGPRVal(O);
      Register D = newGPR();
      MachineInstrBuilder MIB = startMI(KGPU::IMNMXI);
      MIB.addReg(D, RegState::Define);
      MIB.addReg(OG);
      MIB.addImm(static_cast<int64_t>(CS & 0xffff));
      MIB.addImm(static_cast<int64_t>((IsMax ? 1 : 0) | (Signed ? 0 : 2)));
      addGuard(MIB);
      return ValueRef{D, false, Register(), false, 32};
    }
  }
  ValueRef A = getVal32(L, Signed);
  ValueRef B = getVal32(R, Signed);
  return emitMinMax32(A, B, IsMax, Signed);
}

KGPUISel::ValueRef KGPUISel::emitI64Add(ValueRef A, ValueRef B, bool Sub) {
  Register LoD = newGPR();
  {
    MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
    MIB.addReg(LoD, RegState::Define);
    MIB.addReg(A.Reg);
    MIB.addReg(B.Reg);
    MIB.addReg(KGPU::RZ);
    MIB.addImm(Sub ? 4 : 0);
    addGuard(MIB);
  }
  PredRef CarryP = Sub ? emitSetp(A.Reg, B.Reg, false, 0, true)
                       : emitSetp(LoD, A.Reg, false, 0, true);
  Register Carry = predicateToGPR(CarryP);
  Register HiD = newGPR();
  {
    MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
    MIB.addReg(HiD, RegState::Define);
    MIB.addReg(A.Hi);
    MIB.addReg(B.Hi);
    MIB.addReg(Carry);
    MIB.addImm(Sub ? 12 : 0);
    addGuard(MIB);
  }
  return ValueRef{LoD, false, HiD, true, 64};
}

KGPUISel::ValueRef KGPUISel::emitI64ShiftConst(ValueRef A, unsigned Amt,
                                               unsigned Kind) {
  auto Make = [&](Register Lo, Register Hi) {
    return ValueRef{Lo, false, Hi, true, 64};
  };
  if (Amt == 0)
    return A;
  if (Amt >= 64) {
    if (Kind == 2) {
      Register S = newGPR();
      MachineInstrBuilder MIB = startMI(KGPU::SHFI);
      MIB.addReg(S, RegState::Define);
      MIB.addReg(A.Hi);
      MIB.addImm(31);
      MIB.addImm(2);
      addGuard(MIB);
      return Make(S, S);
    }
    return Make(Register(KGPU::RZ), Register(KGPU::RZ));
  }
  auto ShfI = [&](Register Src, unsigned Sh, unsigned Mode) {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::SHFI);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(Src);
    MIB.addImm(Sh);
    MIB.addImm(Mode);
    addGuard(MIB);
    return D;
  };
  auto ShfR = [&](Register Ra, Register Rs, Register Rh, uint64_t Sub) {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::SHF_R);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(Ra);
    MIB.addReg(Rs);
    MIB.addReg(Rh);
    MIB.addImm(static_cast<int64_t>(Sub));
    addGuard(MIB);
    return D;
  };
  if (Kind == 0) {
    if (Amt < 32) {
      Register Lo = ShfI(A.Reg, Amt, 0);
      Register K = materializeConst(Amt);
      Register Hi = ShfR(A.Reg, K, A.Hi, 8);
      return Make(Lo, Hi);
    }
    if (Amt == 32)
      return Make(Register(KGPU::RZ), A.Reg);
    Register Hi = ShfI(A.Reg, Amt - 32, 0);
    return Make(Register(KGPU::RZ), Hi);
  }
  if (Kind == 1) {
    if (Amt < 32) {
      Register Hi = ShfI(A.Hi, Amt, 1);
      Register K = materializeConst(Amt);
      Register Lo = ShfR(A.Reg, K, A.Hi, 10);
      return Make(Lo, Hi);
    }
    if (Amt == 32)
      return Make(A.Hi, Register(KGPU::RZ));
    Register Lo = ShfI(A.Hi, Amt - 32, 1);
    return Make(Lo, Register(KGPU::RZ));
  }
  if (Amt < 32) {
    Register Hi = ShfI(A.Hi, Amt, 2);
    Register K = materializeConst(Amt);
    Register Lo = ShfR(A.Reg, K, A.Hi, 10);
    return Make(Lo, Hi);
  }
  Register Sign = ShfI(A.Hi, 31, 2);
  if (Amt == 32)
    return Make(A.Hi, Sign);
  Register Lo = ShfI(A.Hi, Amt - 32, 2);
  return Make(Lo, Sign);
}

KGPUISel::ValueRef KGPUISel::emitI64Shift(ValueRef A, ValueRef Amt,
                                          bool AmtUniform, uint32_t CAmt,
                                          bool HaveConst, unsigned Kind) {
  if (HaveConst)
    return emitI64ShiftConst(A, CAmt, Kind);
  Register S = asGPRVal(Amt);
  Register K = newGPR();
  {
    MachineInstrBuilder MIB = startMI(KGPU::LOPI);
    MIB.addReg(K, RegState::Define);
    MIB.addReg(S);
    MIB.addImm(63);
    MIB.addImm(0);
    addGuard(MIB);
  }
  Register Km32 = newGPR();
  {
    MachineInstrBuilder MIB = startMI(KGPU::IADDI);
    MIB.addReg(Km32, RegState::Define);
    MIB.addReg(K);
    MIB.addImm(static_cast<int64_t>((-32) & 0xffff));
    MIB.addImm(0);
    addGuard(MIB);
  }
  PredRef Ge = emitSetpImm(K, 32, 5 /*GE*/, true);
  auto Shf = [&](Register Ra, Register Rs, Register Rh, uint64_t Sub) {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::SHF_R);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(Ra);
    MIB.addReg(Rs);
    MIB.addReg(Rh);
    MIB.addImm(static_cast<int64_t>(Sub));
    addGuard(MIB);
    return D;
  };
  if (Kind == 0) {
    Register Lo = Shf(A.Reg, K, KGPU::RZ, 0);
    Register HiLt = Shf(A.Reg, K, A.Hi, 8);
    Register HiGe = Shf(A.Reg, Km32, KGPU::RZ, 0);
    Register Hi = emitSel(HiGe, HiLt, false, Ge);
    return ValueRef{Lo, false, Hi, true, 64};
  }
  if (Kind == 1) {
    Register Hi = Shf(A.Hi, K, KGPU::RZ, 2);
    Register LoLt = Shf(A.Reg, K, A.Hi, 10);
    Register LoGe = Shf(A.Hi, Km32, KGPU::RZ, 2);
    Register Lo = emitSel(LoGe, LoLt, false, Ge);
    return ValueRef{Lo, false, Hi, true, 64};
  }
  Register Hi = Shf(A.Hi, K, KGPU::RZ, 4);
  Register LoLt = Shf(A.Reg, K, A.Hi, 10);
  Register LoGe = Shf(A.Hi, Km32, KGPU::RZ, 4);
  Register Lo = emitSel(LoGe, LoLt, false, Ge);
  return ValueRef{Lo, false, Hi, true, 64};
}

KGPUISel::ValueRef KGPUISel::emitI64Mul(ValueRef A, ValueRef B) {
  auto Mad = [&](Register X, Register Y, Register Z, uint64_t Sub) {
    Register D = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::IMAD_RR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(X);
    MIB.addReg(Y);
    MIB.addReg(Z);
    MIB.addImm(static_cast<int64_t>(Sub));
    addGuard(MIB);
    return D;
  };
  Register Lo = Mad(A.Reg, B.Reg, KGPU::RZ, 0);
  Register T = Mad(A.Reg, B.Hi, KGPU::RZ, 0);
  Register T2 = Mad(A.Hi, B.Reg, T, 0);
  Register Hi = Mad(A.Reg, B.Reg, T2, 6);
  return ValueRef{Lo, false, Hi, true, 64};
}

KGPUISel::PredRef KGPUISel::emitI64Compare(ValueRef A, ValueRef B,
                                           CmpInst::Predicate P) {
  CmpInst::Predicate Q = P;
  bool Swap = false;
  bool Inv = false;
  switch (P) {
  case ICmpInst::ICMP_EQ:
  case ICmpInst::ICMP_NE:
  case ICmpInst::ICMP_ULT:
  case ICmpInst::ICMP_SLT:
    break;
  case ICmpInst::ICMP_UGT:
    Q = ICmpInst::ICMP_ULT;
    Swap = true;
    break;
  case ICmpInst::ICMP_ULE:
    Q = ICmpInst::ICMP_ULT;
    Swap = true;
    Inv = true;
    break;
  case ICmpInst::ICMP_UGE:
    Q = ICmpInst::ICMP_ULT;
    Inv = true;
    break;
  case ICmpInst::ICMP_SGT:
    Q = ICmpInst::ICMP_SLT;
    Swap = true;
    break;
  case ICmpInst::ICMP_SLE:
    Q = ICmpInst::ICMP_SLT;
    Swap = true;
    Inv = true;
    break;
  case ICmpInst::ICMP_SGE:
    Q = ICmpInst::ICMP_SLT;
    Inv = true;
    break;
  default:
    fail("unsupported 64-bit comparison predicate in kernel '" +
         MF->getFunction().getName() + "'");
  }
  if (Swap)
    std::swap(A, B);
  if (A.Hi == B.Hi) {
    PredRef Res;
    if (Q == ICmpInst::ICMP_EQ || Q == ICmpInst::ICMP_NE) {
      unsigned C = Q == ICmpInst::ICMP_EQ ? 2 : 3;
      Res = emitSetp(A.Reg, B.Reg, false, C, false);
    } else {
      Res = emitSetp(A.Reg, B.Reg, false, 0, true);
    }
    if (Inv)
      Res.Neg = !Res.Neg;
    return Res;
  }
  if (Q == ICmpInst::ICMP_EQ || Q == ICmpInst::ICMP_NE) {
    unsigned C = Q == ICmpInst::ICMP_EQ ? 2 : 3;
    PredRef HiP = emitSetp(A.Hi, B.Hi, false, C, false);
    PredRef Res = emitSetpComb(A.Reg, B.Reg, false, C, false, HiP,
                               Q == ICmpInst::ICMP_EQ ? 0 : 1);
    if (Inv)
      Res.Neg = !Res.Neg;
    return Res;
  }
  bool Uns = P == ICmpInst::ICMP_ULT || P == ICmpInst::ICMP_UGT ||
             P == ICmpInst::ICMP_ULE || P == ICmpInst::ICMP_UGE;
  PredRef HiLT = emitSetp(A.Hi, B.Hi, false, 0, Uns);
  PredRef HiEQ = emitSetp(A.Hi, B.Hi, false, 2, false);
  PredRef LoAnd = emitSetpComb(A.Reg, B.Reg, false, 0, true, HiEQ, 0);
  PredRef Res = combinePreds(HiLT, LoAnd, 1);
  if (Inv)
    Res.Neg = !Res.Neg;
  return Res;
}

KGPUISel::ValueRef KGPUISel::emitI64Select(ValueRef T, ValueRef F,
                                           const PredRef &P) {
  Register Lo = emitSel(T.Reg, F.Reg, false, P);
  Register Hi = emitSel(T.Hi, F.Hi, false, P);
  return ValueRef{Lo, false, Hi, true, 64};
}

KGPUISel::ValueRef KGPUISel::emitI64Logical(ValueRef A, ValueRef B,
                                            unsigned OpKind) {
  ValueRef ALo{A.Reg, false, Register(), false, 32};
  ValueRef BLo{B.Reg, false, Register(), false, 32};
  ValueRef AHi{A.Hi, false, Register(), false, 32};
  ValueRef BHi{B.Hi, false, Register(), false, 32};
  ValueRef Lo = emitBitwise32(ALo, BLo, OpKind);
  ValueRef Hi = emitBitwise32(AHi, BHi, OpKind);
  return ValueRef{Lo.Reg, false, Hi.Reg, true, 64};
}

KGPUISel::ValueRef KGPUISel::emitI64UDivRem(ValueRef A, ValueRef B, bool Rem,
                                            bool Signed) {
  auto MakeZ = []() {
    return ValueRef{Register(KGPU::RZ), false, Register(KGPU::RZ), true, 64};
  };
  auto Neg64 = [&](ValueRef V) { return emitI64Add(MakeZ(), V, true); };
  Register OneLo = materializeConst(1);
  Register SignAR = KGPU::RZ;
  Register SignQR = KGPU::RZ;
  if (Signed) {
    PredRef PA = emitSetp(A.Hi, KGPU::RZ, false, 0, false);
    PredRef PB = emitSetp(B.Hi, KGPU::RZ, false, 0, false);
    SignAR = predicateToGPR(PA);
    Register SignBR = predicateToGPR(PB);
    A = emitI64Select(Neg64(A), A, PA);
    B = emitI64Select(Neg64(B), B, PB);
    Register Xor = newGPR();
    MachineInstrBuilder MIB = startMI(KGPU::LOP3);
    MIB.addReg(Xor, RegState::Define);
    MIB.addReg(SignAR);
    MIB.addReg(SignBR);
    MIB.addReg(KGPU::RZ);
    MIB.addImm(0x3C);
    addGuard(MIB);
    SignQR = Xor;
  }
  Register K1 = materializeConst(1);
  auto Shl1 = [&](ValueRef V) {
    Register LoD = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::SHFI);
      MIB.addReg(LoD, RegState::Define);
      MIB.addReg(V.Reg);
      MIB.addImm(1);
      MIB.addImm(0);
      addGuard(MIB);
    }
    Register HiD = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::SHF_R);
      MIB.addReg(HiD, RegState::Define);
      MIB.addReg(V.Reg);
      MIB.addReg(K1);
      MIB.addReg(V.Hi);
      MIB.addImm(8);
      addGuard(MIB);
    }
    return ValueRef{LoD, false, HiD, true, 64};
  };
  ValueRef RV = MakeZ();
  ValueRef QV = MakeZ();
  ValueRef Cur = A;
  for (unsigned i = 0; i < 64; ++i) {
    Register Bit = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::SHFI);
      MIB.addReg(Bit, RegState::Define);
      MIB.addReg(Cur.Hi);
      MIB.addImm(31);
      MIB.addImm(1);
      addGuard(MIB);
    }
    Cur = Shl1(Cur);
    ValueRef RSh = Shl1(RV);
    Register NrLo = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
      MIB.addReg(NrLo, RegState::Define);
      MIB.addReg(RSh.Reg);
      MIB.addReg(Bit);
      MIB.addReg(KGPU::RZ);
      MIB.addImm(0);
      addGuard(MIB);
    }
    ValueRef Nr{NrLo, false, RSh.Hi, true, 64};
    ValueRef Diff = emitI64Add(Nr, B, true);
    PredRef Ge = emitI64Compare(Nr, B, ICmpInst::ICMP_UGE);
    RV = emitI64Select(Diff, Nr, Ge);
    Register QB = emitSel(OneLo, Register(KGPU::RZ), false, Ge);
    ValueRef QSh = Shl1(QV);
    Register NQLo = newGPR();
    {
      MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
      MIB.addReg(NQLo, RegState::Define);
      MIB.addReg(QSh.Reg);
      MIB.addReg(QB);
      MIB.addReg(KGPU::RZ);
      MIB.addImm(0);
      addGuard(MIB);
    }
    QV = ValueRef{NQLo, false, QSh.Hi, true, 64};
  }
  if (Signed) {
    ValueRef V = Rem ? RV : QV;
    ValueRef NegV = Neg64(V);
    Register SignSel = Rem ? SignAR : SignQR;
    PredRef NP = emitSetp(SignSel, KGPU::RZ, false, 3, false);
    return emitI64Select(NegV, V, NP);
  }
  return Rem ? RV : QV;
}

namespace {

bool IsFitsMulHiConst(const ConstantInt *CI, bool Signed) {
  if (Signed) {
    int64_t S = CI->getSExtValue();
    return S >= -2147483648LL && S <= 2147483647LL;
  }
  uint64_t Z = CI->getZExtValue();
  return Z <= 0xffffffffULL;
}

bool IsMulHiCast(const Value *V) {
  const auto *CA = dyn_cast<CastInst>(V);
  if (!CA || !CA->getSrcTy()->isIntegerTy(32))
    return false;
  return isa<SExtInst>(CA) || isa<ZExtInst>(CA);
}

bool matchMulHiMul(const Value *V) {
  const auto *BO = dyn_cast<BinaryOperator>(V);
  if (!BO || BO->getOpcode() != Instruction::Mul ||
      !BO->getType()->isIntegerTy(64))
    return false;
  const Value *A = BO->getOperand(0);
  const Value *B = BO->getOperand(1);
  const auto *CA = dyn_cast<CastInst>(A);
  const auto *CB = dyn_cast<CastInst>(B);
  const auto *KA = dyn_cast<ConstantInt>(A);
  const auto *KB = dyn_cast<ConstantInt>(B);
  bool AC = IsMulHiCast(A), BC = IsMulHiCast(B);
  if (!AC && !KA)
    return false;
  if (!BC && !KB)
    return false;
  if (AC && BC) {
    bool SA = isa<SExtInst>(CA), SB = isa<SExtInst>(CB);
    bool ZA = isa<ZExtInst>(CA), ZB = isa<ZExtInst>(CB);
    return (SA && SB) || (ZA && ZB);
  }
  if (AC && KB)
    return IsFitsMulHiConst(KB, isa<SExtInst>(CA));
  if (BC && KA)
    return IsFitsMulHiConst(KA, isa<SExtInst>(CB));
  return false;
}

bool isMulHiRoot(const Value *V) {
  if (!V->hasOneUse())
    return false;
  if (matchMulHiMul(V)) {
    const Value *U = *V->user_begin();
    const auto *LS = dyn_cast<BinaryOperator>(U);
    if (!LS || (LS->getOpcode() != Instruction::LShr &&
                LS->getOpcode() != Instruction::AShr) ||
        !LS->hasOneUse() || !LS->getType()->isIntegerTy(64))
      return false;
    auto *C = dyn_cast<ConstantInt>(LS->getOperand(1));
    if (!C || C->getZExtValue() != 32)
      return false;
    const Value *T = *LS->user_begin();
    const auto *Tr = dyn_cast<TruncInst>(T);
    return Tr && Tr->getType()->isIntegerTy(32);
  }
  if (const auto *LS = dyn_cast<BinaryOperator>(V)) {
    if ((LS->getOpcode() != Instruction::LShr &&
         LS->getOpcode() != Instruction::AShr) ||
        !LS->getType()->isIntegerTy(64) || !LS->hasOneUse())
      return false;
    auto *C = dyn_cast<ConstantInt>(LS->getOperand(1));
    if (!C || C->getZExtValue() != 32)
      return false;
    const Value *T = *LS->user_begin();
    const auto *Tr = dyn_cast<TruncInst>(T);
    if (!Tr || !Tr->getType()->isIntegerTy(32))
      return false;
    const Value *M = LS->getOperand(0);
    return matchMulHiMul(M) && M->hasOneUse();
  }
  return false;
}

} // namespace

void KGPUISel::selectCast(CastInst *CI) {
  Type *SrcTy = CI->getSrcTy();
  Type *DstTy = CI->getDestTy();
  unsigned SB = MF->getDataLayout().getTypeSizeInBits(SrcTy).getFixedValue();
  unsigned DB = MF->getDataLayout().getTypeSizeInBits(DstTy).getFixedValue();
  if (SrcTy->isDoubleTy() || DstTy->isDoubleTy())
    fail("FP64 (double) casts are not supported in KGPU native FP32 mode "
         "(kernel '" + MF->getFunction().getName() + "')");
  if (SrcTy->isHalfTy() || DstTy->isHalfTy())
    fail("FP16 (half) casts are not supported in KGPU native FP32/BF16 mode "
         "(kernel '" + MF->getFunction().getName() + "')");
  auto Supported32 = [](Type *Ty) {
    return Ty->isIntegerTy(32) || Ty->isFloatTy() || Ty->isPointerTy();
  };
  if (SB == 32 && DB == 32 && Supported32(SrcTy) && Supported32(DstTy) &&
      (isa<BitCastInst>(CI) || isa<PtrToIntInst>(CI) ||
       isa<IntToPtrInst>(CI) || isa<AddrSpaceCastInst>(CI) ||
       isa<BitCastOperator>(CI))) {
    Values[CI] = getVal(CI->getOperand(0));
    return;
  }
  if (isa<BitCastInst>(CI) && SB == DB) {
    Values[CI] = getVal(CI->getOperand(0));
    return;
  }

  if (auto *Tr = dyn_cast<TruncInst>(CI)) {
    if (DB == 1) {
      ValueRef S = getVal32(Tr->getOperand(0), false);
      Register Masked = truncate32(S.Reg, 1);
      PredRef P = emitSetpImm(Masked, 0, 3 /*NE*/, false);
      Preds[CI] = P;
      return;
    }
    if (SB == 64 && DB == 32) {
      if (isMulHiRoot(Tr->getOperand(0))) {
        auto *LS = cast<BinaryOperator>(Tr->getOperand(0));
        auto *Mul = cast<BinaryOperator>(LS->getOperand(0));
        Value *MA = Mul->getOperand(0);
        Value *MB = Mul->getOperand(1);
        auto *CA = dyn_cast<CastInst>(MA);
        auto *CB = dyn_cast<CastInst>(MB);
        bool Signed = CA ? isa<SExtInst>(CA) : isa<SExtInst>(CB);
        Value *CAOp = CA ? CA->getOperand(0) : MA;
        Value *CBOp = CB ? CB->getOperand(0) : MB;
        auto ConvertConst = [&](Value *V) -> Value * {
          auto *KI = dyn_cast<ConstantInt>(V);
          if (!KI || KI->getBitWidth() <= 32)
            return V;
          uint32_t Raw = Signed
                             ? static_cast<uint32_t>(KI->getSExtValue())
                             : static_cast<uint32_t>(KI->getZExtValue());
          return ConstantInt::get(KI->getContext(), APInt(32, Raw, false));
        };
        CAOp = ConvertConst(CAOp);
        CBOp = ConvertConst(CBOp);
        if (isa<ConstantInt>(CAOp) || isa<ConstantInt>(CBOp)) {
          Values[CI] = emitMul(CAOp, CBOp, 32, true, Signed);
          return;
        }
        ValueRef AV = getVal32(CAOp, false);
        ValueRef BV = getVal32(CBOp, false);
        uint64_t Sub = 2ULL | (Signed ? 0ULL : 4ULL);
        if (AV.Uniform && BV.Uniform) {
          Register D = newUR();
          MachineInstrBuilder MIB = startMI(KGPU::UIMAD);
          MIB.addReg(D, RegState::Define);
          MIB.addReg(AV.Reg);
          MIB.addReg(BV.Reg);
          MIB.addReg(KGPU::URZ);
          MIB.addImm(static_cast<int64_t>(Sub));
          addUniformGuard(MIB);
          Values[CI] = ValueRef{D, true, Register(), false, 32};
          return;
        }
        Register D = newGPR();
        if (AV.Uniform != BV.Uniform) {
          Register Vec = AV.Uniform ? asGPRVal(BV) : asGPRVal(AV);
          Register UR = AV.Uniform ? AV.Reg : BV.Reg;
          MachineInstrBuilder MIB = startMI(KGPU::IMAD_UR);
          MIB.addReg(D, RegState::Define);
          MIB.addReg(Vec);
          MIB.addReg(UR);
          MIB.addReg(KGPU::RZ);
          MIB.addImm(static_cast<int64_t>(Sub | 32));
          addGuard(MIB);
        } else {
          Register AG = asGPRVal(AV);
          Register BG = asGPRVal(BV);
          MachineInstrBuilder MIB = startMI(KGPU::IMAD_RR);
          MIB.addReg(D, RegState::Define);
          MIB.addReg(AG);
          MIB.addReg(BG);
          MIB.addReg(KGPU::RZ);
          MIB.addImm(static_cast<int64_t>(Sub));
          addGuard(MIB);
        }
        Values[CI] = ValueRef{D, false, Register(), false, 32};
        return;
      }
      ValueRef S = getVal(Tr->getOperand(0));
      if (!S.Is64)
        fail("64-bit trunc source mismatch in kernel '" +
             MF->getFunction().getName() + "'");
      Values[CI] = ValueRef{S.Reg, false, Register(), false, 32};
      return;
    }
    if (DB < 32) {
      ValueRef S = getVal(Tr->getOperand(0));
      Register G = S.Is64 ? S.Reg : asGPRVal(S);
      Register M = truncate32(G, DB);
      Values[CI] = ValueRef{M, false, Register(), false, DB};
      return;
    }
    fail("unsupported trunc cast in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  }

  if (auto *FT = dyn_cast<FPTruncInst>(CI)) {
    if (FT->getSrcTy()->isFloatTy() && FT->getDestTy()->isBFloatTy()) {
      requireNativeFP("FP32 to BF16 conversion");
      Register A = asGPRVal(getVal32(FT->getOperand(0), false));
      Register D = emitF2BF16Reg(A);
      Values[CI] = ValueRef{D, false, Register(), false, 16};
      return;
    }
    fail("unsupported floating-point trunc cast in kernel '" +
         MF->getFunction().getName() + "'");
  }
  if (auto *FE = dyn_cast<FPExtInst>(CI)) {
    if (FE->getSrcTy()->isBFloatTy() && FE->getDestTy()->isFloatTy()) {
      requireNativeFP("BF16 to FP32 conversion");
      ValueRef S = getVal(FE->getOperand(0));
      Register A = asGPRVal(S);
      Register D = emitBF16ToF32Reg(A, false);
      Values[CI] = ValueRef{D, false, Register(), false, 32};
      return;
    }
    fail("unsupported floating-point extension cast in kernel '" +
         MF->getFunction().getName() + "'");
  }
  if (isa<FPToSIInst>(CI) || isa<FPToUIInst>(CI)) {
    requireNativeFP("FP32 to integer conversion");
    if (DB != 32)
      fail("only 32-bit FP-to-integer conversion is supported in kernel '" +
           MF->getFunction().getName() + "'");
    Register A;
    Value *Op = CI->getOperand(0);
    if (Op->getType()->isFloatTy()) {
      A = asGPRVal(getVal32(Op, false));
    } else if (Op->getType()->isBFloatTy()) {
      A = asGPRVal(getVal(Op));
      A = emitBF16ToF32Reg(A, false);
    } else {
      fail("unsupported source type for FP-to-integer conversion in kernel '" +
           MF->getFunction().getName() + "'");
    }
    bool IsUnsigned = isa<FPToUIInst>(CI);
    Register D = emitF2IReg(A, IsUnsigned, /*IsRTZ=*/true);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }
  if (isa<SIToFPInst>(CI) || isa<UIToFPInst>(CI)) {
    requireNativeFP("integer to FP32 conversion");
    if (!DstTy->isFloatTy() || SB > 32)
      fail("unsupported integer-to-FP conversion width in kernel '" +
           MF->getFunction().getName() + "'");
    bool IsUnsigned = isa<UIToFPInst>(CI);
    Value *Op = CI->getOperand(0);
    ValueRef S = getVal32(Op, !IsUnsigned);
    Register A = asGPRVal(S);
    Register D = emitI2FReg(A, IsUnsigned);
    Values[CI] = ValueRef{D, false, Register(), false, 32};
    return;
  }

  bool Signed = isa<SExtInst>(CI);
  if (isa<SExtInst>(CI) || isa<ZExtInst>(CI)) {
    if (SB == 1) {
      PredRef P = getPred(CI->getOperand(0));
      Register V = predicateToGPR(P);
      if (Signed) {
        Register Neg = newGPR();
        MachineInstrBuilder MIB = startMI(KGPU::IADD3_R);
        MIB.addReg(Neg, RegState::Define);
        MIB.addReg(V);
        MIB.addReg(KGPU::RZ);
        MIB.addReg(KGPU::RZ);
        MIB.addImm(2);
        addGuard(MIB);
        V = Neg;
      }
      if (DB == 64) {
        Register Hi = KGPU::RZ;
        if (Signed) {
          Hi = newGPR();
          MachineInstrBuilder MIB = startMI(KGPU::SHFI);
          MIB.addReg(Hi, RegState::Define);
          MIB.addReg(V);
          MIB.addImm(31);
          MIB.addImm(2);
          addGuard(MIB);
        }
        Values[CI] = ValueRef{V, false, Hi, true, 64};
      } else {
        Values[CI] = ValueRef{V, false, Register(), false, DB};
      }
      return;
    }
    if (SB <= 32 && DB > 32) {
      if ((isa<ZExtInst>(CI) || isa<SExtInst>(CI)) && CI->hasOneUse()) {
        const Value *U = *CI->user_begin();
        if (matchMulHiMul(U) && isMulHiRoot(U))
          return;
      }
      ValueRef S = getVal(CI->getOperand(0));
      if (S.Is64)
        fail("unexpected 64-bit extension source in kernel '" +
             MF->getFunction().getName() + "'");
      Register G = asGPRVal(S);
      if (SB < 32)
        G = extend32(G, SB, Signed);
      Register Hi = KGPU::RZ;
      if (Signed) {
        Hi = newGPR();
        MachineInstrBuilder MIB = startMI(KGPU::SHFI);
        MIB.addReg(Hi, RegState::Define);
        MIB.addReg(G);
        MIB.addImm(31);
        MIB.addImm(2);
        addGuard(MIB);
      }
      Values[CI] = ValueRef{G, false, Hi, true, 64};
      return;
    }
    if (SB <= 32 && DB <= 32) {
      ValueRef S = getVal(CI->getOperand(0));
      if (S.Is64)
        fail("unexpected 64-bit extension source in kernel '" +
             MF->getFunction().getName() + "'");
      Register G = asGPRVal(S);
      Register E = extend32(G, SB, Signed);
      Values[CI] = ValueRef{E, false, Register(), false, DB};
      return;
    }
    fail("unsupported extension cast in C05 (kernel '" +
         MF->getFunction().getName() + "')");
  }

  if (isa<FreezeInst>(CI)) {
    Values[CI] = getVal(CI->getOperand(0));
    return;
  }
  fail("unsupported cast in C05 (kernel '" + MF->getFunction().getName() +
       "')");
}

void KGPUISel::selectSelect(SelectInst *SI) {
  Type *Ty = SI->getType();
  if (Ty->isIntegerTy(1)) {
    Preds[SI] = getPred(SI);
    return;
  }
  PredRef P = getPred(SI->getCondition());
  unsigned Bits = 32;
  if (Ty->isIntegerTy())
    Bits = Ty->getIntegerBitWidth();
  if (Bits == 64) {
    ValueRef T = getVal(SI->getTrueValue());
    ValueRef F = getVal(SI->getFalseValue());
    if (!T.Is64 || !F.Is64)
      fail("64-bit select operand mismatch in kernel '" +
           MF->getFunction().getName() + "'");
    Values[SI] = emitI64Select(T, F, P);
    return;
  }
  ValueRef TV = getVal(SI->getTrueValue());
  ValueRef FV = getVal(SI->getFalseValue());
  Register T = asGPRVal(TV);
  Register D = newGPR();
  if (FV.Uniform) {
    MachineInstrBuilder MIB = startMI(KGPU::SEL_UR);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(T);
    MIB.addReg(FV.Reg);
    MIB.addReg(P.Reg);
    MIB.addImm(P.Neg ? 1 : 0);
    MIB.addImm(0);
    addGuard(MIB);
  } else {
    Register F = FV.Reg;
    MachineInstrBuilder MIB = startMI(KGPU::SEL_R);
    MIB.addReg(D, RegState::Define);
    MIB.addReg(T);
    MIB.addReg(F);
    MIB.addReg(P.Reg);
    MIB.addImm(P.Neg ? 1 : 0);
    MIB.addImm(0);
    addGuard(MIB);
  }
  if (Bits < 32) {
    Register M = truncate32(D, Bits);
    Values[SI] = ValueRef{M, false, Register(), false, Bits};
  } else {
    Values[SI] = ValueRef{D, false, Register(), false, 32};
  }
}

void KGPUISel::selectBinary(BinaryOperator *BO) {
  Type *Ty = BO->getType();
  if (Ty->isIntegerTy(1)) {
    Preds[BO] = getPred(BO);
    return;
  }
  if (Ty->isIntegerTy()) {
    unsigned Bits = Ty->getIntegerBitWidth();
    Value *L = BO->getOperand(0);
    Value *R = BO->getOperand(1);
    switch (BO->getOpcode()) {
    case Instruction::Add:
      Values[BO] = emitAdd(L, R, Bits);
      return;
    case Instruction::Sub:
      Values[BO] = emitSub(L, R, Bits);
      return;
    case Instruction::Mul:
      Values[BO] = emitMul(L, R, Bits, false, true);
      return;
    case Instruction::UDiv:
      Values[BO] = emitUDivRem(L, R, Bits, false, false);
      return;
    case Instruction::SDiv:
      Values[BO] = emitUDivRem(L, R, Bits, false, true);
      return;
    case Instruction::URem:
      Values[BO] = emitUDivRem(L, R, Bits, true, false);
      return;
    case Instruction::SRem:
      Values[BO] = emitUDivRem(L, R, Bits, true, true);
      return;
    case Instruction::Shl:
    case Instruction::LShr:
    case Instruction::AShr:
      Values[BO] = emitShift(BO);
      return;
    case Instruction::And:
    case Instruction::Or:
    case Instruction::Xor:
      Values[BO] = emitLogical(BO);
      return;
    default:
      fail(Twine("unsupported integer binary operator '") +
           BO->getOpcodeName() + "' in C05 (kernel '" +
           MF->getFunction().getName() + "')");
    }
  }
  if (Ty->isDoubleTy())
    fail("FP64 (double) arithmetic is not supported in KGPU native FP32 mode "
         "(kernel '" + MF->getFunction().getName() + "')");
  if (Ty->isHalfTy())
    fail("FP16 arithmetic is not supported in KGPU native FP32 mode (kernel '" +
         MF->getFunction().getName() + "')");
  if (Ty->isFloatTy()) {
    requireNativeFP("floating-point arithmetic");
    switch (BO->getOpcode()) {
    case Instruction::FAdd: {
      Register A = asGPRVal(getVal32(BO->getOperand(0), false));
      Register B = asGPRVal(getVal32(BO->getOperand(1), false));
      Values[BO] = ValueRef{emitFAddReg(A, B, false), false, Register(),
                            false, 32};
      return;
    }
    case Instruction::FSub: {
      Register A = asGPRVal(getVal32(BO->getOperand(0), false));
      Register B = asGPRVal(getVal32(BO->getOperand(1), false));
      Values[BO] = ValueRef{emitFAddReg(A, B, true), false, Register(),
                            false, 32};
      return;
    }
    case Instruction::FMul: {
      Register A = asGPRVal(getVal32(BO->getOperand(0), false));
      Register B = asGPRVal(getVal32(BO->getOperand(1), false));
      Values[BO] = ValueRef{emitFMulReg(A, B), false, Register(), false, 32};
      return;
    }
    case Instruction::FDiv: {
      Register A = asGPRVal(getVal32(BO->getOperand(0), false));
      Register B = asGPRVal(getVal32(BO->getOperand(1), false));
      Values[BO] = ValueRef{emitFDivReg(A, B), false, Register(), false, 32};
      return;
    }
    default:
      fail("unsupported floating-point binary operator '" +
           Twine(BO->getOpcodeName()) + "' in kernel '" +
           MF->getFunction().getName() + "'");
    }
  }
  fail("unsupported binary operator '" + Twine(BO->getOpcodeName()) +
       "' of type " + Twine(Ty->getTypeID()) + " in C05 (kernel '" +
       MF->getFunction().getName() + "')");
}

void KGPUISel::selectInstruction(Instruction &I) {
  if (isa<DbgInfoIntrinsic>(I))
    return;
  CurrentDebugLoc = I.getDebugLoc();
  if (auto *Freeze = dyn_cast<FreezeInst>(&I)) {
    Values[Freeze] = getVal(Freeze->getOperand(0));
    return;
  }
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
  if (auto *RMW = dyn_cast<AtomicRMWInst>(&I)) {
    selectAtomicRMW(RMW);
    return;
  }
  if (isa<AtomicCmpXchgInst>(&I))
    fail("cmpxchg is not supported in kernel '" +
         MF->getFunction().getName() + "'");
  if (isa<FenceInst>(&I))
    fail("unlowered fence in kernel '" + MF->getFunction().getName() + "'");
  if (auto *EE = dyn_cast<ExtractElementInst>(&I)) {
    selectExtractElement(EE);
    return;
  }
  if (auto *IE = dyn_cast<InsertElementInst>(&I)) {
    selectInsertElement(IE);
    return;
  }
  if (auto *UO = dyn_cast<UnaryOperator>(&I)) {
    if (UO->getOpcode() == Instruction::FNeg) {
      requireNativeFP("fneg lowering");
      if (!UO->getType()->isFloatTy())
        fail("FP64/unsupported type fneg is not supported in kernel '" +
             MF->getFunction().getName() + "'");
      Register A = asGPRVal(getVal32(UO->getOperand(0), false));
      Values[UO] = ValueRef{emitFPXorMask(A, 0x80000000u), false, Register(),
                            false, 32};
      return;
    }
    fail("unsupported unary operator '" + Twine(UO->getOpcodeName()) +
         "' in kernel '" + MF->getFunction().getName() + "'");
  }
  if (auto *BO = dyn_cast<BinaryOperator>(&I)) {
    if (!ForceNoDefer && BO->hasOneUse()) {
      unsigned Bits = BO->getType()->isIntegerTy()
                          ? BO->getType()->getIntegerBitWidth()
                          : 0;
      if (Bits == 64 && (BO->getOpcode() == Instruction::Mul ||
                         BO->getOpcode() == Instruction::LShr ||
                         BO->getOpcode() == Instruction::AShr) &&
          isMulHiRoot(BO))
        return;
      if (Bits == 32 && (isGuarded() || !isUniformIR(BO)) &&
          (BO->getOpcode() == Instruction::Shl ||
           BO->getOpcode() == Instruction::Mul)) {
        const Value *U = *BO->user_begin();
        if (const auto *UBO = dyn_cast<BinaryOperator>(U)) {
          bool IsAddSub = UBO->getOpcode() == Instruction::Add ||
                          UBO->getOpcode() == Instruction::Sub;
          if (IsAddSub && UBO->getType()->isIntegerTy(32)) {
            int Code = 0;
            const Value *BaseV = nullptr;
            if (matchScaleVal(BO, Code, BaseV))
              return;
            if (BO->getOpcode() == Instruction::Mul &&
                UBO->getOpcode() == Instruction::Add)
              return;
          }
        }
      }
    }
    selectBinary(BO);
    return;
  }
  if (auto *CI = dyn_cast<CastInst>(&I)) {
    selectCast(CI);
    return;
  }
  if (isa<ICmpInst>(I) || isa<FCmpInst>(I))
    return;
  if (auto *SI = dyn_cast<SelectInst>(&I)) {
    selectSelect(SI);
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


bool KGPUISel::isUniformCFGValue(const Value *V,
                                 SmallPtrSetImpl<const Value *> &Vis) {
  if (isa<Constant>(V))
    return true;
  if (const auto *Phi = dyn_cast<PHINode>(V)) {
    if (Vis.contains(Phi))
      return true;
    Vis.insert(Phi);
    bool Ok = true;
    for (const Value *In : Phi->incoming_values()) {
      if (!isUniformCFGValue(In, Vis)) {
        Ok = false;
        break;
      }
    }
    Vis.erase(Phi);
    return Ok;
  }
  if (const auto *CI = dyn_cast<CallInst>(V)) {
    if (const Function *Fn = CI->getCalledFunction()) {
      StringRef N = Fn->getName();
      if (N.starts_with("llvm.kgpu.param.load") ||
          N == "llvm.kgpu.read.ctaid.x" || N == "llvm.kgpu.read.ctaid.y" ||
          N == "llvm.kgpu.read.ctaid.z" || N == "llvm.kgpu.read.ntid.x" ||
          N == "llvm.kgpu.read.warpid" ||
          N == "llvm.kgpu.read.nctaid.x" ||
          N == "llvm.kgpu.read.nctaid.y" ||
          N == "llvm.kgpu.read.nctaid.z")
        return true;
      // threadIdx and any other dynamic intrinsic are varying. Only
      // parameters and grid/block geometry are warp-uniform.
      return false;
    }
    return false;
  }
  if (const auto *BO = dyn_cast<BinaryOperator>(V))
    return isUniformCFGValue(BO->getOperand(0), Vis) &&
           isUniformCFGValue(BO->getOperand(1), Vis);
  if (const auto *Cmp = dyn_cast<ICmpInst>(V))
    return isUniformCFGValue(Cmp->getOperand(0), Vis) &&
           isUniformCFGValue(Cmp->getOperand(1), Vis);
  if (const auto *Cmp = dyn_cast<FCmpInst>(V))
    return isUniformCFGValue(Cmp->getOperand(0), Vis) &&
           isUniformCFGValue(Cmp->getOperand(1), Vis);
  if (const auto *Cast = dyn_cast<CastInst>(V))
    return isUniformCFGValue(Cast->getOperand(0), Vis);
  if (const auto *Sel = dyn_cast<SelectInst>(V))
    return isUniformCFGValue(Sel->getCondition(), Vis) &&
           isUniformCFGValue(Sel->getTrueValue(), Vis) &&
           isUniformCFGValue(Sel->getFalseValue(), Vis);
  if (const auto *GEP = dyn_cast<GetElementPtrInst>(V)) {
    for (const Use &Op : GEP->operands())
      if (!isUniformCFGValue(Op.get(), Vis))
        return false;
    return true;
  }
  return false;
}

bool KGPUISel::canUseSimpleCFG(Function &F) {
  if (F.size() > 3)
    return false;
  for (BasicBlock &BB : F) {
    for (Instruction &I : BB) {
      if (isa<PHINode>(I))
        return false;
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        if (const Function *Callee = CB->getCalledFunction()) {
          StringRef N = Callee->getName();
          if (N == "llvm.kgpu.barrier")
            return false;
        }
      }
    }
  }
  return true;
}

bool KGPUISel::isUniformCFG(Function &F) {
  for (BasicBlock &BB : F) {
    SmallPtrSet<const Value *, 16> Vis;
    Instruction *T = BB.getTerminator();
    if (!T)
      return false;
    if (auto *BI = dyn_cast<BranchInst>(T)) {
      if (BI->isConditional() && !isUniformCFGValue(BI->getCondition(), Vis))
        return false;
    } else if (isa<ReturnInst>(T)) {
    } else if (isa<UnreachableInst>(T)) {
    } else if (isa<SwitchInst>(T)) {
      return false;
    } else {
      return false;
    }
  }
  return true;
}

MachineBasicBlock *KGPUISel::createMBB() {
  MachineBasicBlock *B = MF->CreateMachineBasicBlock();
  MF->push_back(B);
  return B;
}

void KGPUISel::startMBB(MachineBasicBlock *B) {
  MBB = B;
  LayoutOrder.push_back(B);
}

void KGPUISel::finishLayout() {
  for (MachineBasicBlock *B : LayoutOrder)
    MF->splice(MF->end(), B);
}

void KGPUISel::emitUncondBRA(MachineBasicBlock *Target) {
  MachineInstrBuilder MIB = startMI(KGPU::BRA);
  MIB.addImm(Target->getNumber());
  MIB.addImm(0);
  MIB.addReg(KGPU::UPT);
  MIB.addImm(0);
  MBB->addSuccessor(Target);
}

void KGPUISel::emitCondBRA(Register Guard, bool Invert,
                           MachineBasicBlock *Target,
                           MachineBasicBlock *Fallthrough) {
  MachineInstrBuilder MIB = startMI(KGPU::BRA);
  MIB.addImm(Target->getNumber());
  MIB.addImm(0);
  MIB.addReg(Guard);
  MIB.addImm(Invert ? 1 : 0);
  MBB->addSuccessor(Target);
  if (Fallthrough && Fallthrough != Target)
    MBB->addSuccessor(Fallthrough);
}

Register KGPUISel::emitShflInsn(unsigned Mode, Register Src,
                                  Register Lane) {
  unsigned Op = Mode == 0 ? KGPU::SHFL_IDX : (Mode == 1 ? KGPU::SHFL_XOR
                                                   : (Mode == 2 ? KGPU::SHFL_UP
                                                                : KGPU::SHFL_DN));
  Register D = newGPR();
  MachineInstrBuilder MIB = startMI(Op);
  MIB.addReg(D, RegState::Define);
  MIB.addReg(Src);
  MIB.addReg(Lane);
  addGuard(MIB);
  return D;
}

KGPUISel::ValueRef KGPUISel::emitShflGeneric(Value *ValIR, Value *SrcIR,
                                             uint32_t Width, uint32_t Mode) {
  ValueRef VV = getVal32(ValIR, false);
  ValueRef SV = getVal32(SrcIR, false);
  Register ValReg = asGPRVal(VV);
  Register SrcReg = asGPRVal(SV);
  Type *I32Ty = Type::getInt32Ty(MF->getFunction().getContext());

  Register LaneR = newGPR();
  MachineInstrBuilder S2 = startMI(KGPU::S2R);
  S2.addReg(LaneR, RegState::Define);
  S2.addImm(0x05); // SR_TID_X
  addGuard(S2);
  ValueRef LaneV{LaneR, false, Register(), false, 32};
  ValueRef Mask31{materializeConst(31), false, Register(), false, 32};
  LaneV = emitBitwise32(LaneV, Mask31, 0 /*AND*/);
  uint32_t WidthMask = Width - 1;
  ValueRef WidthMaskV{materializeConst(WidthMask), false, Register(), false,
                      32};
  ValueRef GroupMaskV{materializeConst(~WidthMask), false, Register(), false,
                      32};
  ValueRef LaneIn = emitBitwise32(LaneV, WidthMaskV, 0);
  ValueRef GroupBase = emitBitwise32(LaneV, GroupMaskV, 0);

  ValueRef Target;
  PredRef Valid;
  switch (Mode) {
  case 0: {
    Valid = emitCompare(SrcIR, ConstantInt::get(I32Ty, Width),
                        ICmpInst::ICMP_ULT);
    ValueRef SMask = emitBitwise32(SV, WidthMaskV, 0);
    Target = emitBitwise32(GroupBase, SMask, 1 /*OR*/);
    break;
  }
  case 1: {
    Valid = emitCompare(SrcIR, ConstantInt::get(I32Ty, Width),
                        ICmpInst::ICMP_ULT);
    Target = emitBitwise32(LaneV, SV, 2 /*XOR*/);
    break;
  }
  case 2: {
    PredRef P1 = emitSetp(asGPRVal(LaneIn), SrcReg, false, 5 /*UGE*/,
                          true);
    PredRef P2 = emitSetpImm(SrcReg, Width, 0 /*ULT*/, true);
    Valid = combinePreds(P1, P2, 0 /*AND*/);
    Target = emitSub32(LaneV, SV);
    break;
  }
  default: {
    ValueRef Sum = emitAdd32(LaneIn, SV);
    PredRef P1 = emitSetpImm(asGPRVal(Sum), Width, 0 /*ULT*/, true);
    PredRef P2 = emitSetpImm(SrcReg, Width, 0 /*ULT*/, true);
    Valid = combinePreds(P1, P2, 0);
    Target = emitAdd32(LaneV, SV);
    break;
  }
  }
  Register Raw = emitShflInsn(0, ValReg, asGPRVal(Target));
  Register Res = emitSel(Raw, ValReg, false, Valid);
  return ValueRef{Res, false, Register(), false, 32};
}

Register KGPUISel::emitVoteU(const PredRef &P, unsigned Sub) {
  if (P.Uniform)
    fail("uniform predicate cannot be voted in kernel '" +
         MF->getFunction().getName() + "'");
  Register Ur = newUR();
  Register Up = newPred(true);
  MachineInstrBuilder MIB = startMI(KGPU::VOTEU_R);
  MIB.addReg(Ur, RegState::Define);
  MIB.addReg(Up, RegState::Define);
  MIB.addReg(P.Reg);
  MIB.addImm(P.Neg ? 1 : 0);
  MIB.addImm(Sub);
  MIB.addReg(KGPU::UPT);
  MIB.addImm(0);
  return Up;
}

void KGPUISel::selectUniformCFG(Function &F) {
  for (BasicBlock &BB : F) {
    for (PHINode &Phi : BB.phis()) {
      Type *Ty = Phi.getType();
      unsigned Bits = Ty->isIntegerTy() ? Ty->getIntegerBitWidth() : 32;
      if (Bits == 64) {
        Register Lo = newGPR();
        Register Hi = newGPR();
        Values[&Phi] = ValueRef{Lo, false, Hi, true, 64};
      } else {
        Register G = newGPR();
        Values[&Phi] = ValueRef{G, false, Register(), false, Bits};
      }
    }
  }

  SmallVector<BasicBlock *, 16> RPO;
  SmallPtrSet<BasicBlock *, 16> Seen;
  std::function<void(BasicBlock *)> Dfs = [&](BasicBlock *B) {
    if (!Seen.insert(B).second)
      return;
    for (BasicBlock *S : successors(B))
      Dfs(S);
    RPO.push_back(B);
  };
  Dfs(&F.getEntryBlock());
  std::reverse(RPO.begin(), RPO.end());

  BasicBlock *EntryIR0 = &F.getEntryBlock();
  for (BasicBlock *BB : RPO) {
    if (BB == EntryIR0)
      BBM[BB] = MBB;
    else
      BBM[BB] = createMBB();
  }

  DenseMap<PHINode *, SmallVector<std::pair<MachineBasicBlock *, ValueRef>, 4>>
      PhiIncoming;

  auto CaptureIncoming = [&](BasicBlock *Pred, BasicBlock *Succ,
                             MachineBasicBlock *PredMBB) {
    for (PHINode &Phi : Succ->phis()) {
      ValueRef Dst = Values[&Phi];
      Value *Inc = Phi.getIncomingValueForBlock(Pred);
      ValueRef Src = getVal(Inc);
      if (Dst.Is64) {
        if (!Src.Is64)
          fail("64-bit PHI incoming value type mismatch in kernel '" +
               MF->getFunction().getName() + "'");
        Register Lo = asGPRVal(Src);
        Register Hi = Src.Hi;
        if (Hi == KGPU::RZ) {
          Register Saved = GuardReg;
          int64_t SavedInv = GuardInv;
          GuardReg = KGPU::PT;
          GuardInv = 0;
          Hi = materializeConst(0);
          GuardReg = Saved;
          GuardInv = SavedInv;
        }
        PhiIncoming[&Phi].push_back(
            {PredMBB, ValueRef{Lo, false, Hi, true, 64}});
      } else {
        Register G = asGPRVal(Src);
        PhiIncoming[&Phi].push_back(
            {PredMBB, ValueRef{G, false, Register(), false, Dst.Bits}});
      }
    }
  };

  auto AddMachinePHI = [&](MachineBasicBlock *B, Register Dst,
                           ArrayRef<std::pair<MachineBasicBlock *, Register>>
                               Incoming) {
    MachineInstrBuilder MIB =
        BuildMI(*B, B->begin(), DebugLoc(), TII->get(TargetOpcode::PHI));
    MIB.addReg(Dst, RegState::Define);
    for (const auto &Entry : Incoming) {
      MIB.addReg(Entry.second);
      MIB.addMBB(Entry.first);
    }
  };

  // Pre-materialize all constants in the entry block so cached values
  // dominate every use in the complex CFG.
  BasicBlock *EntryIR = &F.getEntryBlock();
  startMBB(BBM[EntryIR]);
  GuardReg = KGPU::PT;
  GuardInv = 0;
  {
    SmallPtrSet<const Value *, 32> Cached;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        for (Use &Op : I.operands()) {
          const Value *V = Op.get();
          if (!Cached.insert(V).second)
            continue;
          if (isa<ConstantInt>(V) || isa<ConstantFP>(V) ||
              isa<ConstantPointerNull>(V) || isa<UndefValue>(V) ||
              isa<PoisonValue>(V))
            getVal(V);
        }
      }
    }
  }
  for (BasicBlock *BB : RPO) {
    if (BB == EntryIR)
      MBB = BBM[BB];
    else
      startMBB(BBM[BB]);
    GuardReg = KGPU::PT;
    GuardInv = 0;
    for (Instruction &I : *BB) {
      if (isa<PHINode>(I))
        continue;
      if (I.isTerminator())
        break;
      if (auto *Cmp = dyn_cast<ICmpInst>(&I)) {
        PredRef P = getPred(Cmp);
        Register G = predicateToGPR(P);
        Values[Cmp] = ValueRef{G, false, Register(), false, 1};
        continue;
      }
      if (auto *Cmp = dyn_cast<FCmpInst>(&I)) {
        PredRef P = getPred(Cmp);
        Register G = predicateToGPR(P);
        Values[Cmp] = ValueRef{G, false, Register(), false, 1};
        continue;
      }
      selectInstruction(I);
    }
    Instruction *T = BB->getTerminator();
    if (auto *RI = dyn_cast<ReturnInst>(T)) {
      if (RI->getReturnValue())
        fail("non-void return is not supported in kernel '" +
             MF->getFunction().getName() + "'");
      emitExit();
      continue;
    }
    auto *BI = dyn_cast<BranchInst>(T);
    if (!BI)
      fail("unsupported terminator in kernel '" + MF->getFunction().getName() +
           "'");
    if (BI->isUnconditional()) {
      BasicBlock *S = BI->getSuccessor(0);
      CaptureIncoming(BB, S, BBM[BB]);
      emitUncondBRA(BBM[S]);
      continue;
    }
    BasicBlock *ThenBB = BI->getSuccessor(0);
    BasicBlock *ElseBB = BI->getSuccessor(1);
    if (ThenBB == ElseBB) {
      CaptureIncoming(BB, ThenBB, BBM[BB]);
      emitUncondBRA(BBM[ThenBB]);
      continue;
    }
    PredRef P = getPred(BI->getCondition());
    if (P.Reg == KGPU::PT) {
      BasicBlock *Taken = P.Neg ? ElseBB : ThenBB;
      CaptureIncoming(BB, Taken, BBM[BB]);
      emitUncondBRA(BBM[Taken]);
      continue;
    }
    Register Guard;
    bool Inv = false;
    if (P.Uniform) {
      Guard = P.Reg;
      Inv = P.Neg;
    } else {
      Guard = emitVoteU(P, 0);
    }
    MachineBasicBlock *EdgeF = createMBB();
    MachineBasicBlock *EdgeT = createMBB();
    GuardReg = KGPU::PT;
    GuardInv = 0;
    CaptureIncoming(BB, ElseBB, EdgeF);
    CaptureIncoming(BB, ThenBB, EdgeT);
    emitCondBRA(Guard, Inv, EdgeT, EdgeF);
    MBB = EdgeF;
    LayoutOrder.push_back(EdgeF);
    GuardReg = KGPU::PT;
    GuardInv = 0;
    emitUncondBRA(BBM[ElseBB]);
    MBB = EdgeT;
    LayoutOrder.push_back(EdgeT);
    GuardReg = KGPU::PT;
    GuardInv = 0;
    emitUncondBRA(BBM[ThenBB]);
  }

  for (BasicBlock *BB : RPO) {
    for (PHINode &Phi : BB->phis()) {
      ValueRef Dst = Values[&Phi];
      SmallVector<std::pair<MachineBasicBlock *, Register>, 4> LoIns;
      SmallVector<std::pair<MachineBasicBlock *, Register>, 4> HiIns;
      for (const auto &In : PhiIncoming[&Phi]) {
        if (Dst.Is64) {
          LoIns.push_back({In.first, In.second.Reg});
          HiIns.push_back({In.first, In.second.Hi});
        } else {
          LoIns.push_back({In.first, In.second.Reg});
        }
      }
      if (LoIns.empty())
        continue;
      AddMachinePHI(BBM[BB], Dst.Reg, LoIns);
      if (Dst.Is64)
        AddMachinePHI(BBM[BB], Dst.Hi, HiIns);
    }
  }
}

void KGPUISel::selectStateMachine(Function &F) {
  DenseMap<const PHINode *, ValueRef> PhiHeaders;
  for (BasicBlock &BB : F) {
    for (PHINode &Phi : BB.phis()) {
      Type *Ty = Phi.getType();
      unsigned Bits = Ty->isIntegerTy() ? Ty->getIntegerBitWidth() : 32;
      ValueRef H;
      if (Bits == 64) {
        Register Lo = newGPR();
        Register Hi = newGPR();
        H = ValueRef{Lo, false, Hi, true, 64};
      } else {
        Register G = newGPR();
        H = ValueRef{G, false, Register(), false, Bits};
      }
      PhiHeaders[&Phi] = H;
      Values[&Phi] = H;
    }
  }

  SmallVector<BasicBlock *, 16> RPO;
  SmallPtrSet<BasicBlock *, 16> Seen;
  std::function<void(BasicBlock *)> Dfs = [&](BasicBlock *B) {
    if (!Seen.insert(B).second)
      return;
    for (BasicBlock *S : successors(B))
      Dfs(S);
    RPO.push_back(B);
  };
  Dfs(&F.getEntryBlock());
  std::reverse(RPO.begin(), RPO.end());
  DenseMap<const BasicBlock *, unsigned> BBId;
  for (unsigned i = 0; i < RPO.size(); ++i)
    BBId[RPO[i]] = i + 1;
  unsigned EntryId = BBId[&F.getEntryBlock()];

  // Values defined in one IR block and used in another block must survive
  // arbitrary iterations and lane masks; give each such value a loop-carried
  // header PHI and update it with a full-lane SEL at its definition block.
  SmallPtrSet<const Instruction *, 32> Persistent;
  for (BasicBlock *B : RPO) {
    for (Instruction &I : *B) {
      if (I.getType()->isVoidTy() || isa<PHINode>(I) || I.isTerminator())
        continue;
      bool Cross = false;
      for (User *U : I.users()) {
        if (auto *UI = dyn_cast<Instruction>(U)) {
          if (UI->getParent() != B || isa<PHINode>(UI)) {
            Cross = true;
            break;
          }
        }
      }
      if (Cross)
        Persistent.insert(&I);
    }
  }
  DenseMap<const Instruction *, ValueRef> PersistHeaders;
  DenseMap<const Instruction *, ValueRef> PersistInits;
  for (const Instruction *I : Persistent) {
    Type *Ty = I->getType();
    unsigned Bits = Ty->isIntegerTy() ? Ty->getIntegerBitWidth() : 32;
    ValueRef H;
    if (Bits == 64) {
      Register Lo = newGPR();
      Register Hi = newGPR();
      H = ValueRef{Lo, false, Hi, true, 64};
    } else {
      Register G = newGPR();
      H = ValueRef{G, false, Register(), false, Bits};
    }
    PersistHeaders[I] = H;
  }

  MachineBasicBlock *EntryMBB = MBB;
  MachineBasicBlock *LoopMBB = createMBB();
  MachineBasicBlock *BackMBB = createMBB();
  MachineBasicBlock *ExitMBB = createMBB();

  auto AddMachinePHI = [&](MachineBasicBlock *B, Register Dst,
                           ArrayRef<std::pair<MachineBasicBlock *, Register>>
                               Incoming) {
    MachineInstrBuilder MIB =
        BuildMI(*B, B->begin(), DebugLoc(), TII->get(TargetOpcode::PHI));
    MIB.addReg(Dst, RegState::Define);
    for (const auto &Entry : Incoming) {
      MIB.addReg(Entry.second);
      MIB.addMBB(Entry.first);
    }
  };

  startMBB(EntryMBB);
  GuardReg = KGPU::PT;
  GuardInv = 0;

  // Pre-materialize all constants outside the dispatch loop.
  {
    SmallPtrSet<const Value *, 32> Cached;
    for (BasicBlock *BB : RPO) {
      for (Instruction &I : *BB) {
        for (Use &Op : I.operands()) {
          const Value *V = Op.get();
          if (!Cached.insert(V).second)
            continue;
          if (isa<ConstantInt>(V) || isa<ConstantFP>(V) ||
              isa<ConstantPointerNull>(V) || isa<UndefValue>(V) ||
              isa<PoisonValue>(V))
            getVal(V);
        }
      }
    }
  }

  Register StateInit = newGPR();
  emitMOVImm(StateInit, EntryId, /*ZExt=*/false);
  DenseMap<const PHINode *, ValueRef> PhiInits;
  for (BasicBlock *BB : RPO) {
    for (PHINode &Phi : BB->phis()) {
      ValueRef H = PhiHeaders[&Phi];
      ValueRef Init;
      if (H.Is64) {
        Register Lo = newGPR();
        Register Hi = newGPR();
        emitMOVImm(Lo, 0, false);
        emitMOVImm(Hi, 0, false);
        Init = ValueRef{Lo, false, Hi, true, 64};
      } else {
        Register G = newGPR();
        emitMOVImm(G, 0, false);
        Init = ValueRef{G, false, Register(), false, H.Bits};
      }
      PhiInits[&Phi] = Init;
    }
  }
  for (const Instruction *I : Persistent) {
    ValueRef H = PersistHeaders[I];
    ValueRef Init;
    if (H.Is64) {
      Register Lo = newGPR();
      Register Hi = newGPR();
      emitMOVImm(Lo, 0, false);
      emitMOVImm(Hi, 0, false);
      Init = ValueRef{Lo, false, Hi, true, 64};
    } else {
      Register G = newGPR();
      emitMOVImm(G, 0, false);
      Init = ValueRef{G, false, Register(), false, H.Bits};
    }
    PersistInits[I] = Init;
  }
  emitUncondBRA(LoopMBB);

  MBB = LoopMBB;
  LayoutOrder.push_back(LoopMBB);
  GuardReg = KGPU::PT;
  GuardInv = 0;
  Register StateHeader = newGPR();
  StateReg = StateHeader;

  auto EmitSEL = [&](Register A, Register B, const PredRef &P) {
    Register SavedGuard = GuardReg;
    int64_t SavedInv = GuardInv;
    GuardReg = KGPU::PT;
    GuardInv = 0;
    Register D = emitSel(A, B, false, P);
    GuardReg = SavedGuard;
    GuardInv = SavedInv;
    return D;
  };

  auto UpdatePHIs = [&](BasicBlock *From, BasicBlock *To, const PredRef &Pedge) {
    for (PHINode &Phi : To->phis()) {
      ValueRef Dst = Values[&Phi];
      Value *Inc = Phi.getIncomingValueForBlock(From);
      ValueRef Src = getVal(Inc);
      if (Dst.Is64) {
        if (!Src.Is64)
          fail("64-bit PHI incoming value type mismatch in kernel '" +
               MF->getFunction().getName() + "'");
        GuardReg = KGPU::PT;
        GuardInv = 0;
        Register Lo = asGPRVal(Src);
        Register Hi = Src.Hi;
        if (Hi == KGPU::RZ)
          Hi = materializeConst(0);
        Register Nlo = EmitSEL(Lo, Dst.Reg, Pedge);
        Register Nhi = EmitSEL(Hi, Dst.Hi, Pedge);
        Values[&Phi] = ValueRef{Nlo, false, Nhi, true, 64};
      } else {
        GuardReg = KGPU::PT;
        GuardInv = 0;
        Register S = asGPRVal(Src);
        Register N = EmitSEL(S, Dst.Reg, Pedge);
        Values[&Phi] = ValueRef{N, false, Register(), false, Dst.Bits};
      }
    }
  };

  auto UpdateEdge = [&](BasicBlock *From, BasicBlock *To, const PredRef &Pedge,
                        unsigned TargetState) {
    GuardReg = KGPU::PT;
    GuardInv = 0;
    Register TId = materializeConst(TargetState);
    Register NewState = EmitSEL(TId, StateReg, Pedge);
    StateReg = NewState;
    if (To)
      UpdatePHIs(From, To, Pedge);
  };

  bool SavedNoDefer = ForceNoDefer;
  ForceNoDefer = true;
  for (BasicBlock *B : RPO) {
    GuardReg = KGPU::PT;
    GuardInv = 0;
    PredRef PBlock = emitSetpImm(StateReg, static_cast<int64_t>(BBId[B]), 2,
                                 false);
    GuardReg = PBlock.Reg;
    GuardInv = 0;
    for (Instruction &I : *B) {
      if (isa<PHINode>(I))
        continue;
      if (I.isTerminator())
        break;
      if (auto *Cmp = dyn_cast<ICmpInst>(&I)) {
        PredRef P = getPred(Cmp);
        Register G = predicateToGPR(P);
        Preds.erase(Cmp);
        Values[Cmp] = ValueRef{G, false, Register(), false, 1};
      } else if (auto *Cmp = dyn_cast<FCmpInst>(&I)) {
        PredRef P = getPred(Cmp);
        Register G = predicateToGPR(P);
        Preds.erase(Cmp);
        Values[Cmp] = ValueRef{G, false, Register(), false, 1};
      } else {
        selectInstruction(I);
        if (I.getType()->isIntegerTy(1) && !Values.count(&I)) {
          PredRef P = getPred(&I);
          Register G = predicateToGPR(P);
          Preds.erase(&I);
          Values[&I] = ValueRef{G, false, Register(), false, 1};
        }
      }
      if (Persistent.contains(&I)) {
        ValueRef Local = getVal(&I);
        ValueRef Cur = PersistHeaders[&I];
        if (Local.Is64) {
          GuardReg = KGPU::PT;
          GuardInv = 0;
          Register Nlo = emitSel(Local.Reg, Cur.Reg, false, PBlock);
          Register Nhi = emitSel(Local.Hi, Cur.Hi, false, PBlock);
          Values[&I] = ValueRef{Nlo, false, Nhi, true, 64};
        } else {
          GuardReg = KGPU::PT;
          GuardInv = 0;
          Register G = asGPRVal(Local);
          Register N = emitSel(G, Cur.Reg, false, PBlock);
          Values[&I] = ValueRef{N, false, Register(), false, Local.Bits};
        }
        GuardReg = PBlock.Reg;
        GuardInv = 0;
      }
    }
    Instruction *T = B->getTerminator();
    if (auto *RI = dyn_cast<ReturnInst>(T)) {
      if (RI->getReturnValue())
        fail("non-void return is not supported in kernel '" +
             MF->getFunction().getName() + "'");
      UpdateEdge(B, nullptr, PBlock, 0);
      continue;
    }
    auto *BI = dyn_cast<BranchInst>(T);
    if (!BI)
      fail("unsupported terminator in kernel '" + MF->getFunction().getName() +
           "'");
    if (BI->isUnconditional()) {
      BasicBlock *S = BI->getSuccessor(0);
      UpdateEdge(B, S, PBlock, BBId[S]);
      continue;
    }
    BasicBlock *TBB = BI->getSuccessor(0);
    BasicBlock *FBB = BI->getSuccessor(1);
    if (TBB == FBB) {
      UpdateEdge(B, TBB, PBlock, BBId[TBB]);
      continue;
    }
    GuardReg = PBlock.Reg;
    GuardInv = 0;
    PredRef Pcond = getPred(BI->getCondition());
    if (Pcond.Reg == KGPU::PT) {
      BasicBlock *Taken = Pcond.Neg ? FBB : TBB;
      UpdateEdge(B, Taken, PBlock, BBId[Taken]);
      continue;
    }
    GuardReg = KGPU::PT;
    GuardInv = 0;
    PredRef PedgeT = combinePreds(PBlock, Pcond, 0);
    PredRef PcondInv = Pcond;
    PcondInv.Neg = !PcondInv.Neg;
    PredRef PedgeF = combinePreds(PBlock, PcondInv, 0);
    UpdateEdge(B, TBB, PedgeT, BBId[TBB]);
    UpdateEdge(B, FBB, PedgeF, BBId[FBB]);
  }
  ForceNoDefer = SavedNoDefer;

  GuardReg = KGPU::PT;
  GuardInv = 0;
  PredRef PDone = emitSetpImm(StateReg, 0, 2, false);
  Register UpDone = emitVoteU(PDone, 1);
  emitCondBRA(UpDone, true, BackMBB, ExitMBB);

  MBB = ExitMBB;
  LayoutOrder.push_back(ExitMBB);
  GuardReg = KGPU::PT;
  GuardInv = 0;
  emitExit();

  MBB = BackMBB;
  LayoutOrder.push_back(BackMBB);
  GuardReg = KGPU::PT;
  GuardInv = 0;
  emitUncondBRA(LoopMBB);

  AddMachinePHI(LoopMBB, StateHeader,
                {{EntryMBB, StateInit}, {BackMBB, StateReg}});
  for (BasicBlock *BB : RPO) {
    for (PHINode &Phi : BB->phis()) {
      ValueRef H = PhiHeaders[&Phi];
      ValueRef I = PhiInits[&Phi];
      ValueRef L = Values[&Phi];
      AddMachinePHI(LoopMBB, H.Reg,
                    {{EntryMBB, I.Reg}, {BackMBB, L.Reg}});
      if (H.Is64)
        AddMachinePHI(LoopMBB, H.Hi,
                      {{EntryMBB, I.Hi}, {BackMBB, L.Hi}});
    }
  }
  for (const Instruction *I : Persistent) {
    ValueRef H = PersistHeaders[I];
    ValueRef Init = PersistInits[I];
    ValueRef L = Values[I];
    AddMachinePHI(LoopMBB, H.Reg,
                  {{EntryMBB, Init.Reg}, {BackMBB, L.Reg}});
    if (H.Is64)
      AddMachinePHI(LoopMBB, H.Hi,
                    {{EntryMBB, Init.Hi}, {BackMBB, L.Hi}});
  }
}

void KGPUISel::selectComplexKernel(Function &F) {
  for (BasicBlock &BB : F) {
    if (BB.empty() || !BB.getTerminator())
      fail("malformed basic block in kernel '" + F.getName() + "'");
    if (isa<SwitchInst>(BB.getTerminator()))
      fail("switch is not lowered before KGPU selection in kernel '" +
           F.getName() + "'");
  }
  CFGMode = isUniformCFG(F) ? CFGUniform : CFGState;
  if (CFGMode == CFGUniform)
    selectUniformCFG(F);
  else
    selectStateMachine(F);
  finishLayout();
}

void KGPUISel::selectKernel(Function &F) {
  if (!canUseSimpleCFG(F)) {
    selectComplexKernel(F);
    return;
  }
  BasicBlock &Entry = F.getEntryBlock();
  for (BasicBlock &BB : F) {
    if (BB.empty() || !BB.getTerminator())
      fail("malformed basic block in kernel '" + F.getName() + "'");
    if (isa<PHINode>(*BB.begin()))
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
  PredRef CondP = getPred(BI->getCondition());
  GuardReg = CondP.Reg;
  GuardInv = (CondP.Neg ? 1 : 0) ^ (Invert ? 1 : 0);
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
  ForceNoDefer = false;
  StrictFP = false;
  if (NamedMDNode *NM = F.getParent()->getNamedMetadata("kgpu.fp_mode")) {
    if (NM->getNumOperands() > 0) {
      if (MDNode *N = NM->getOperand(0)) {
        for (Metadata *MD : N->operands()) {
          if (auto *S = dyn_cast<MDString>(MD))
            if (S->getString() == "strict")
              StrictFP = true;
        }
      }
    }
  }
  Values.clear();
  Preds.clear();
  Addrs.clear();
  VecComponents.clear();
  computeSharedLayout(*F.getParent());
  selectKernel(F);
  return true;
}

} // namespace llvm

char KGPUISel::ID = 0;
INITIALIZE_PASS(KGPUISel, "kgpu-isel", "KGPU instruction selection", false,
                false)
