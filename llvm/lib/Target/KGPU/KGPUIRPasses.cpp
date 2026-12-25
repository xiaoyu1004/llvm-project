//===-- KGPUIRPasses.cpp - KGPU device IR passes --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUIRPasses.h"
#include "KGPUUtils.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/InlineCost.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Dominators.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#include "llvm/IR/IntrinsicsKGPU.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/DCE.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/IndVarSimplify.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LowerSwitch.h"
#include "llvm/Transforms/Utils/Mem2Reg.h"
#include "llvm/Transforms/Utils/SimplifyCFGOptions.h"

#include <algorithm>
#include <map>

using namespace llvm;

namespace {

constexpr const char *KGPUDataLayout =
    "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-"
    "n32-S64";

constexpr unsigned KGPUMaxParamBytes = 4080;
constexpr unsigned KGPUMaxParamWords = 1020;
constexpr unsigned KGPUMaxWindowWord = 1023;

struct KGPUArgInfo {
  unsigned Ordinal = 0;
  std::string Kind;
  unsigned ByteOffset = 0;
  unsigned ByteSize = 0;
  unsigned Align = 0;
  unsigned AddressSpace = 0;
};

struct KGPUKernelInfo {
  MDNode *Node = nullptr;
  Function *F = nullptr;
  std::string SourceName;
  unsigned ArgCount = 0;
  unsigned ParamBytes = 0;
  SmallVector<KGPUArgInfo, 8> Args;
};

bool kgpuError(Module &M, const Twine &Msg) {
  M.getContext().emitError(Twine("KGPU: ") + Msg);
  return false;
}

bool kgpuError(Module &M, const Instruction *I, const Twine &Msg) {
  M.getContext().emitError(I, Twine("KGPU: ") + Msg);
  return false;
}

bool kgpuError(Module &M, const Instruction &I, const Twine &Msg) {
  return kgpuError(M, &I, Msg);
}

std::optional<unsigned> getI32MD(Metadata *MD) {
  auto *CAM = dyn_cast<ConstantAsMetadata>(MD);
  if (!CAM)
    return std::nullopt;
  auto *CI = dyn_cast<ConstantInt>(CAM->getValue());
  if (!CI || CI->getBitWidth() > 64)
    return std::nullopt;
  uint64_t V = CI->getZExtValue();
  if (V > 0xffffffffu)
    return std::nullopt;
  return static_cast<unsigned>(V);
}

Function *getFunctionMD(Metadata *MD) {
  auto *VAM = dyn_cast<ValueAsMetadata>(MD);
  if (!VAM)
    return nullptr;
  return dyn_cast<Function>(VAM->getValue());
}

StringRef getMDString(Metadata *MD) {
  if (auto *S = dyn_cast<MDString>(MD))
    return S->getString();
  return StringRef();
}

bool replaceValueUses(Module &M, Value *Old, Value *New) {
  if (Old->getType() == New->getType()) {
    Old->replaceAllUsesWith(New);
  } else {
    SmallVector<Use *, 8> Uses;
    for (Use &U : Old->uses())
      Uses.push_back(&U);
    for (Use *U : Uses)
      U->set(New);
  }
  for (Function &F : M) {
    for (Instruction &I : instructions(F)) {
      auto *DVI = dyn_cast<DbgVariableIntrinsic>(&I);
      if (!DVI)
        continue;
      bool UsesOld = false;
      for (Value *Loc : DVI->location_ops()) {
        if (Loc == Old) {
          UsesOld = true;
          break;
        }
      }
      if (UsesOld)
        DVI->replaceVariableLocationOp(Old, New);
    }
  }
  return true;
}

unsigned paramCIdx(unsigned WordIndex) {
  return WordIndex < 8 ? WordIndex : WordIndex + 4;
}

bool isLegalKGPUAddressSpace(unsigned AS) {
  return AS == 0 || AS == 1 || AS == 3 || AS == 4 || AS == 5;
}

bool validateModuleTarget(Module &M, std::string &Reason) {
  Triple TT(M.getTargetTriple());
  if (TT.getArch() != Triple::kgpu) {
    Reason = "target triple must be kgpu-*, got '" + M.getTargetTriple() + "'";
    return false;
  }
  if (M.getDataLayoutStr() != KGPUDataLayout) {
    Reason = ("target datalayout must be '" + StringRef(KGPUDataLayout) +
              "', got '" + M.getDataLayoutStr() + "'")
                 .str();
    return false;
  }
  return true;
}

bool validatePointerTypes(Module &M, std::string &Reason) {
  SmallPtrSet<Type *, 32> Visited;
  std::function<bool(Type *)> Check = [&](Type *T) -> bool {
    if (!T || !Visited.insert(T).second)
      return true;
    if (auto *PT = dyn_cast<PointerType>(T)) {
      if (!isLegalKGPUAddressSpace(PT->getAddressSpace())) {
        Reason = ("unsupported pointer address space " +
                  Twine(PT->getAddressSpace()))
                     .str();
        return false;
      }
      return true;
    }
    if (auto *AT = dyn_cast<ArrayType>(T))
      return Check(AT->getElementType());
    if (auto *ST = dyn_cast<StructType>(T)) {
      for (Type *Elem : ST->elements())
        if (!Check(Elem))
          return false;
      return true;
    }
    if (auto *FT = dyn_cast<FunctionType>(T)) {
      if (!Check(FT->getReturnType()))
        return false;
      for (Type *P : FT->params())
        if (!Check(P))
          return false;
    }
    return true;
  };
  for (GlobalVariable &GV : M.globals()) {
    if (!isLegalKGPUAddressSpace(GV.getAddressSpace())) {
      Reason = ("unsupported global variable address space " +
                Twine(GV.getAddressSpace()))
                   .str();
      return false;
    }
    if (!Check(GV.getValueType()))
      return false;
  }
  for (Function &F : M) {
    if (!isLegalKGPUAddressSpace(F.getAddressSpace())) {
      Reason = ("unsupported function address space " +
                Twine(F.getAddressSpace()))
                   .str();
      return false;
    }
    if (!Check(F.getFunctionType()))
      return false;
    for (Instruction &I : instructions(F)) {
      if (I.getType()->isPointerTy() && !Check(I.getType()))
        return false;
      for (Value *Op : I.operands())
        if (Op->getType()->isPointerTy() && !Check(Op->getType()))
          return false;
    }
  }
  return true;
}

bool validateKernelMetadata(Module &M, SmallVectorImpl<KGPUKernelInfo> &Kernels,
                            bool RequireLowered) {
  Kernels.clear();
  DenseSet<Function *> SeenFunctions;
  DenseSet<StringRef> SeenNames;
  NamedMDNode *NM = M.getNamedMetadata("kgpu.kernels");
  if (NM) {
    for (MDNode *N : NM->operands()) {
      if (!N || N->getNumOperands() < 5) {
        return kgpuError(M, "malformed !kgpu.kernels entry: expected at least 5 "
                            "operands");
      }
      if (getMDString(N->getOperand(0)) != "kgpu.kernel.v1")
        return kgpuError(M, "unsupported !kgpu.kernels metadata version; "
                            "expected kgpu.kernel.v1");
      StringRef SourceName = getMDString(N->getOperand(1));
      if (SourceName.empty())
        return kgpuError(M, "malformed !kgpu.kernels entry: missing source "
                            "kernel name");
      Function *F = getFunctionMD(N->getOperand(2));
      if (!F)
        return kgpuError(M, "malformed !kgpu.kernels entry '" + SourceName +
                                "': function symbol operand is not a function");
      if (!SeenFunctions.insert(F).second)
        return kgpuError(M, "duplicate !kgpu.kernels entry for function '" +
                                F->getName() + "'");
      if (!SeenNames.insert(SourceName).second)
        return kgpuError(M, "duplicate !kgpu.kernels source name '" +
                                SourceName + "'");
      auto ArgCountOpt = getI32MD(N->getOperand(3));
      auto ParamBytesOpt = getI32MD(N->getOperand(4));
      if (!ArgCountOpt || !ParamBytesOpt)
        return kgpuError(M, "malformed !kgpu.kernels entry '" + SourceName +
                                "': arg_count and param_bytes must be i32 "
                                "constants");
      unsigned ArgCount = *ArgCountOpt;
      unsigned ParamBytes = *ParamBytesOpt;
      if (N->getNumOperands() != 5 + ArgCount)
        return kgpuError(M, "malformed !kgpu.kernels entry '" + SourceName +
                                "': arg_count does not match metadata operand "
                                "count");
      if (ParamBytes > KGPUMaxParamBytes) {
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' parameter block is " +
                                Twine(ParamBytes) +
                                " bytes, exceeding the 4080 byte (1020 word) "
                                "limit");
      }
      if (ParamBytes % 4 != 0)
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' param_bytes must be 4-byte aligned, got " +
                                Twine(ParamBytes));
      if (ParamBytes / 4 > KGPUMaxParamWords)
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' parameter block uses " +
                                Twine(ParamBytes / 4) +
                                " words, exceeding the 1020 word limit");
      if (F->arg_size() != 0 && F->arg_size() != ArgCount)
        return kgpuError(M, "KGPU kernel '" + F->getName() + "' has " +
                                Twine(F->arg_size()) + " IR arguments but "
                                "metadata declares " + Twine(ArgCount));
      if (RequireLowered && F->arg_size() != 0)
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' still has formal parameters; run "
                                "kgpu-lower-kernel-args first");
      if (!F->hasFnAttribute("kgpu-kernel"))
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' is listed in !kgpu.kernels but lacks the "
                                "kgpu-kernel attribute");
      if (F->isDeclaration())
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' must be a definition");
      if (!F->getReturnType()->isVoidTy())
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' must return void");
      if (F->isVarArg())
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' must not be variadic");
      if (F->getCallingConv() != CallingConv::C)
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' must use the C calling convention");
      if (!F->hasExternalLinkage())
        return kgpuError(M, "KGPU kernel '" + F->getName() +
                                "' must have external linkage");

      KGPUKernelInfo Info;
      Info.Node = N;
      Info.F = F;
      Info.SourceName = SourceName.str();
      Info.ArgCount = ArgCount;
      Info.ParamBytes = ParamBytes;
      SmallVector<std::pair<unsigned, unsigned>, 8> Ranges;
      for (unsigned I = 0; I != ArgCount; ++I) {
        MDNode *AN = dyn_cast_or_null<MDNode>(N->getOperand(5 + I));
        if (!AN || AN->getNumOperands() != 6)
          return kgpuError(M, "malformed argument " + Twine(I) +
                                  " metadata for KGPU kernel '" +
                                  SourceName + "'");
        auto Ordinal = getI32MD(AN->getOperand(0));
        StringRef Kind = getMDString(AN->getOperand(1));
        auto ByteOffset = getI32MD(AN->getOperand(2));
        auto ByteSize = getI32MD(AN->getOperand(3));
        auto Align = getI32MD(AN->getOperand(4));
        auto AddressSpace = getI32MD(AN->getOperand(5));
        if (!Ordinal || Kind.empty() || !ByteOffset || !ByteSize || !Align ||
            !AddressSpace)
          return kgpuError(M, "malformed argument " + Twine(I) +
                                  " metadata for KGPU kernel '" +
                                  SourceName + "'");
        if (*Ordinal != I)
          return kgpuError(M, "argument " + Twine(I) +
                                  " metadata for KGPU kernel '" + SourceName +
                                  "' has ordinal " + Twine(*Ordinal));
        if (*ByteSize == 0 || *ByteSize % 4 != 0)
          return kgpuError(M, "argument " + Twine(I) + " of KGPU kernel '" +
                                  SourceName + "' has unsupported byte size " +
                                  Twine(*ByteSize));
        if (*Align == 0 || *Align > 16)
          return kgpuError(M, "argument " + Twine(I) + " of KGPU kernel '" +
                                  SourceName + "' has invalid alignment " +
                                  Twine(*Align));
        if (*ByteOffset % 4 != 0)
          return kgpuError(M, "argument " + Twine(I) + " of KGPU kernel '" +
                                  SourceName +
                                  "' has unaligned byte offset " +
                                  Twine(*ByteOffset));
        if (*ByteOffset % *Align != 0)
          return kgpuError(M, "argument " + Twine(I) + " of KGPU kernel '" +
                                  SourceName + "' byte offset " +
                                  Twine(*ByteOffset) + " is not aligned to " +
                                  Twine(*Align));
        if (!isLegalKGPUAddressSpace(*AddressSpace))
          return kgpuError(M, "argument " + Twine(I) + " of KGPU kernel '" +
                                  SourceName +
                                  "' has unsupported address space " +
                                  Twine(*AddressSpace));
        if (Kind == "ptr") {
          if (*AddressSpace == 0)
            return kgpuError(M, "pointer argument " + Twine(I) +
                                    " of KGPU kernel '" + SourceName +
                                    "' must have a concrete address space");
          if (*ByteSize != 4)
            return kgpuError(M, "pointer argument " + Twine(I) +
                                    " of KGPU kernel '" + SourceName +
                                    "' must be 4 bytes");
        } else if (*AddressSpace != 0) {
          return kgpuError(M, "scalar argument " + Twine(I) +
                                  " of KGPU kernel '" + SourceName +
                                  "' must use address space 0");
        }
        uint64_t End = uint64_t(*ByteOffset) + uint64_t(*ByteSize);
        if (End > ParamBytes)
          return kgpuError(M, "argument " + Twine(I) + " of KGPU kernel '" +
                                  SourceName +
                                  "' extends past param_bytes " +
                                  Twine(ParamBytes));
        unsigned FirstWord = *ByteOffset / 4;
        unsigned LastWord = static_cast<unsigned>((End + 3) / 4);
        if (LastWord > KGPUMaxParamWords)
          return kgpuError(M, "argument " + Twine(I) + " of KGPU kernel '" +
                                  SourceName +
                                  "' exceeds the 1020 word parameter window");
        for (unsigned W = FirstWord; W != LastWord; ++W) {
          if (paramCIdx(W) > KGPUMaxWindowWord)
            return kgpuError(M, "argument " + Twine(I) +
                                    " of KGPU kernel '" + SourceName +
                                    "' maps to out-of-range constant window "
                                    "index c[" +
                                    Twine(paramCIdx(W)) + "]");
        }
        for (auto &R : Ranges) {
          if (*ByteOffset < R.second && R.first < End)
            return kgpuError(M, "arguments of KGPU kernel '" + SourceName +
                                    "' have overlapping parameter bytes");
        }
        Ranges.push_back({*ByteOffset, static_cast<unsigned>(End)});

        if (F->arg_size() != 0) {
          Argument *Arg = F->getArg(I);
          Type *ArgTy = Arg->getType();
          if (Kind == "ptr") {
            if (!ArgTy->isPointerTy())
              return kgpuError(M, "pointer argument " + Twine(I) +
                                      " of KGPU kernel '" + SourceName +
                                      "' does not match IR argument type");
            unsigned FormalAS = ArgTy->getPointerAddressSpace();
            if (FormalAS != 0 && FormalAS != *AddressSpace)
              return kgpuError(M, "argument " + Twine(I) +
                                      " of KGPU kernel '" + SourceName +
                                      "' metadata address space " +
                                      Twine(*AddressSpace) +
                                      " does not match IR pointer address "
                                      "space " +
                                      Twine(FormalAS));
            if (*ByteSize != 4)
              return kgpuError(M, "pointer argument " + Twine(I) +
                                      " of KGPU kernel '" + SourceName +
                                      "' must occupy one 32-bit word");
          } else {
            if (ArgTy->isPointerTy())
              return kgpuError(M, "scalar argument " + Twine(I) +
                                      " of KGPU kernel '" + SourceName +
                                      "' does not match pointer IR type");
            TypeSize TS = M.getDataLayout().getTypeStoreSize(ArgTy);
            if (TS.isScalable() || TS.getFixedValue() != *ByteSize)
              return kgpuError(M, "argument " + Twine(I) + " of KGPU kernel '" +
                                      SourceName + "' metadata byte size " +
                                      Twine(*ByteSize) +
                                      " does not match IR argument type size");
          }
        }
        KGPUArgInfo AI;
        AI.Ordinal = *Ordinal;
        AI.Kind = Kind.str();
        AI.ByteOffset = *ByteOffset;
        AI.ByteSize = *ByteSize;
        AI.Align = *Align;
        AI.AddressSpace = *AddressSpace;
        Info.Args.push_back(std::move(AI));
      }
      if (ArgCount == 0 && ParamBytes != 0)
        return kgpuError(M, "KGPU kernel '" + SourceName +
                                "' has param_bytes " + Twine(ParamBytes) +
                                " but declares zero arguments");
      Kernels.push_back(std::move(Info));
    }
  }
  for (Function &F : M) {
    if (F.hasFnAttribute("kgpu-kernel") && !SeenFunctions.count(&F))
      return kgpuError(M, "function '" + F.getName() +
                              "' has the kgpu-kernel attribute but no "
                              "!kgpu.kernels metadata entry");
  }
  return true;
}

bool validateParamLoads(Module &M, ArrayRef<KGPUKernelInfo> Kernels) {
  DenseMap<Function *, DenseSet<unsigned>> Covered;
  for (const KGPUKernelInfo &KI : Kernels) {
    Covered[KI.F];
    for (const KGPUArgInfo &AI : KI.Args) {
      unsigned FirstWord = AI.ByteOffset / 4;
      unsigned LastWord = (AI.ByteOffset + AI.ByteSize + 3) / 4;
      for (unsigned W = FirstWord; W != LastWord; ++W)
        Covered[KI.F].insert(W);
    }
    if (KI.F->hasFnAttribute("kgpu.uses.module.base")) {
      unsigned HiddenWord = KI.ParamBytes / 4;
      if (HiddenWord < KGPUMaxParamWords)
        Covered[KI.F].insert(HiddenWord);
    }
  }
  for (Function &F : M) {
    for (Instruction &I : instructions(F)) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB || CB->getIntrinsicID() != Intrinsic::kgpu_param_load_i32)
        continue;
      auto *CI = dyn_cast<ConstantInt>(CB->getArgOperand(0));
      if (!CI)
        return kgpuError(M, I, "llvm.kgpu.param.load.i32 index must be a "
                               "constant in KGPU function '" +
                                   F.getName() + "'");
      uint64_t CIdx = CI->getZExtValue();
      if (CIdx > KGPUMaxWindowWord)
        return kgpuError(M, I, "llvm.kgpu.param.load.i32 index c[" +
                                   Twine(CIdx) + "] is out of range");
      unsigned CIDX = static_cast<unsigned>(CIdx);
      if (CIDX >= 8 && CIDX <= 11)
        return kgpuError(M, I, "llvm.kgpu.param.load.i32 must not read "
                               "reserved constant slot c[" +
                                   Twine(CIDX) +
                                   "]; param word mapping skips c[8..11]");
      unsigned Word = CIDX < 8 ? CIDX : CIDX - 4;
      if (Word >= KGPUMaxParamWords)
        return kgpuError(M, I, "llvm.kgpu.param.load.i32 maps to invalid "
                               "logical param word " + Twine(Word));
      auto It = Covered.find(&F);
      if (It == Covered.end())
        return kgpuError(M, I, "llvm.kgpu.param.load.i32 is only allowed in "
                               "KGPU kernel entries");
      if (!It->second.count(Word))
        return kgpuError(M, I, "llvm.kgpu.param.load.i32 reads undeclared "
                               "logical param word " +
                                   Twine(Word) + " in KGPU kernel '" +
                                   F.getName() + "'");
    }
  }
  return true;
}

bool checkFunctionCallable(Module &M, Function &F, bool InKernel,
                           bool RequireResolvedInKernel,
                           bool RejectExternalCalls) {
  for (Instruction &I : instructions(F)) {
    if (isa<InvokeInst>(&I) || isa<LandingPadInst>(&I) ||
        isa<ResumeInst>(&I) || isa<CatchSwitchInst>(&I) ||
        isa<CatchPadInst>(&I) || isa<CleanupPadInst>(&I) ||
        isa<CatchReturnInst>(&I) || isa<CleanupReturnInst>(&I))
      return kgpuError(M, I, "unsupported exception handling or funclets in "
                             "KGPU IR");
    auto *CB = dyn_cast<CallBase>(&I);
    if (!CB)
      continue;
    if (CB->isInlineAsm())
      return kgpuError(M, I, "inline assembly is not supported in KGPU IR");
    if (CB->getCallingConv() == CallingConv::PTX_Kernel ||
        CB->getCallingConv() == CallingConv::PTX_Device)
      return kgpuError(M, I, "PTX calling convention is not supported in KGPU "
                             "IR");
    if (CB->isIndirectCall())
      return kgpuError(M, I, "indirect calls are not supported in KGPU IR");
    if (CB->getFunctionType()->isVarArg())
      return kgpuError(M, I, "variadic calls are not supported in KGPU IR");
    Function *Callee = CB->getCalledFunction();
    if (!Callee)
      return kgpuError(M, I, "unsupported non-function call in KGPU IR");
    StringRef Name = Callee->getName();
    if (Name.starts_with("llvm.nvvm.") || Name.starts_with("llvm.ptx.") ||
        Name.starts_with("llvm.amdgcn."))
      return kgpuError(M, I, "unsupported target intrinsic '" + Name + "'");
    if (Name.starts_with("__nv_") || Name.starts_with("cuda"))
      return kgpuError(M, I, "unsupported NVIDIA CUDA symbol '" + Name + "'");
    if (Callee->isIntrinsic()) {
      if (Callee->isTargetIntrinsic() && !Name.starts_with("llvm.kgpu."))
        return kgpuError(M, I, "unsupported target intrinsic '" + Name + "'");
      if (Name.starts_with("llvm.eh."))
        return kgpuError(M, I, "unsupported exception intrinsic '" + Name +
                                   "'");
      if (Name.starts_with("llvm.kgpu.")) {
        if (Callee->getIntrinsicID() == Intrinsic::not_intrinsic)
          return kgpuError(M, I, "unknown KGPU intrinsic '" + Name + "'");
      }
      continue;
    }
    if (Callee->isDeclaration()) {
      if (RequireResolvedInKernel)
        return kgpuError(M, I, "unresolved call to '" + Name +
                                   "' in KGPU function '" + F.getName() + "'");
      if (RejectExternalCalls)
        return kgpuError(M, I, "unresolved external call to '" + Name +
                                   "' in KGPU function '" + F.getName() + "'");
      continue;
    }
    if (RequireResolvedInKernel && InKernel)
      return kgpuError(M, I, "unresolved device call to '" + Name +
                                 "' in KGPU kernel '" + F.getName() + "'");
    if (Callee->hasFnAttribute("kgpu-kernel"))
      return kgpuError(M, I, "calling a KGPU kernel entry '" + Name +
                                 "' is not supported");
  }
  return true;
}

bool runVerifyInput(Module &M) {
  std::string Reason;
  if (!validateModuleTarget(M, Reason))
    return kgpuError(M, StringRef(Reason));
  if (!validatePointerTypes(M, Reason))
    return kgpuError(M, StringRef(Reason));
  SmallVector<KGPUKernelInfo, 4> Kernels;
  if (!validateKernelMetadata(M, Kernels, /*RequireLowered=*/false))
    return false;
  if (!validateParamLoads(M, Kernels))
    return false;

  for (Function &F : M) {
    if (F.getName().starts_with("llvm.nvvm.") ||
        F.getName().starts_with("__nv_"))
      return kgpuError(M, "forbidden NVIDIA symbol '" + F.getName() + "'");
    if (F.getCallingConv() == CallingConv::PTX_Kernel ||
        F.getCallingConv() == CallingConv::PTX_Device)
      return kgpuError(M, "function '" + F.getName() +
                              "' uses a forbidden PTX calling convention");
    if (F.isVarArg())
      return kgpuError(M, "variadic function '" + F.getName() +
                              "' is not supported in KGPU IR");
    if (F.hasPersonalityFn())
      return kgpuError(M, "personality functions are not supported in KGPU "
                          "IR");
    bool InKernel = F.hasFnAttribute("kgpu-kernel");
    if (!checkFunctionCallable(M, F, InKernel,
                               /*RequireResolvedInKernel=*/false,
                               /*RejectExternalCalls=*/true))
      return false;
  }
  for (GlobalVariable &GV : M.globals()) {
    if (GV.getName().starts_with("llvm.nvvm.") ||
        GV.getName().starts_with("__nv_"))
      return kgpuError(M, "forbidden NVIDIA global '" + GV.getName() + "'");
  }
  return true;
}

} // end anonymous namespace

namespace {

bool findRecursiveDeviceCalls(Module &M) {
  DenseMap<Function *, SmallVector<Function *, 4>> Adj;
  for (Function &F : M) {
    if (F.isDeclaration() || F.isIntrinsic())
      continue;
    for (Instruction &I : instructions(F)) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB)
        continue;
      Function *Callee = CB->getCalledFunction();
      if (!Callee || Callee->isIntrinsic() || Callee->isDeclaration())
        continue;
      Adj[&F].push_back(Callee);
    }
  }
  DenseMap<Function *, int> Index, LowLink;
  DenseSet<Function *> OnStack;
  SmallVector<Function *, 16> Stack;
  int NextIndex = 0;
  bool Found = false;
  std::function<void(Function *)> StrongConnect = [&](Function *V) {
    if (Found)
      return;
    Index[V] = LowLink[V] = NextIndex++;
    Stack.push_back(V);
    OnStack.insert(V);
    auto EdgeIt = Adj.find(V);
    if (EdgeIt != Adj.end()) {
      for (Function *W : EdgeIt->second) {
        if (!Index.count(W)) {
          StrongConnect(W);
          LowLink[V] = std::min(LowLink[V], LowLink[W]);
        } else if (OnStack.count(W)) {
          LowLink[V] = std::min(LowLink[V], Index[W]);
        }
      }
    }
    if (LowLink[V] == Index[V]) {
      SmallVector<Function *, 8> SCC;
      while (true) {
        Function *W = Stack.pop_back_val();
        OnStack.erase(W);
        SCC.push_back(W);
        if (W == V)
          break;
      }
      bool SelfEdge = false;
      for (Function *X : SCC) {
        auto It = Adj.find(X);
        if (It == Adj.end())
          continue;
        for (Function *Y : It->second) {
          if (X == Y)
            SelfEdge = true;
        }
      }
      if (SCC.size() > 1 || SelfEdge) {
        std::sort(SCC.begin(), SCC.end(), [](Function *A, Function *B) {
          return A->getName() < B->getName();
        });
        std::string Names;
        for (Function *X : SCC) {
          if (!Names.empty())
            Names += ", ";
          Names += X->getName().str();
        }
        kgpuError(M, "recursive or mutually recursive device call cycle is "
                     "not supported: " + Names);
        Found = true;
        return;
      }
    }
  };
  for (auto &Entry : Adj) {
    if (!Index.count(Entry.first))
      StrongConnect(Entry.first);
    if (Found)
      return false;
  }
  return true;
}

bool runPrepareDeviceLib(Module &M) {
  SmallVector<KGPUKernelInfo, 4> Kernels;
  if (!validateKernelMetadata(M, Kernels, /*RequireLowered=*/false))
    return false;
  if (!findRecursiveDeviceCalls(M))
    return false;

  DenseSet<Function *> KernelSet;
  for (KGPUKernelInfo &KI : Kernels)
    KernelSet.insert(KI.F);

  bool Changed = false;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    if (F.hasFnAttribute(Attribute::OptimizeNone)) {
      F.removeFnAttr(Attribute::OptimizeNone);
      Changed = true;
    }
    if (!KernelSet.count(&F) && F.hasFnAttribute(Attribute::NoInline)) {
      F.removeFnAttr(Attribute::NoInline);
      Changed = true;
    }
  }

  bool DidInline = false;
  do {
    DidInline = false;
    for (Function *Kernel : KernelSet) {
      SmallVector<CallBase *, 16> Calls;
      for (Instruction &I : instructions(*Kernel)) {
        auto *CB = dyn_cast<CallBase>(&I);
        if (!CB)
          continue;
        Function *Callee = CB->getCalledFunction();
        if (!Callee || Callee->isIntrinsic() || Callee->isDeclaration())
          continue;
        Calls.push_back(CB);
      }
      for (CallBase *CB : Calls) {
        Function *Callee = CB->getCalledFunction();
        if (!Callee || Callee == Kernel)
          continue;
        InlineFunctionInfo IFI;
        InlineResult Result = InlineFunction(*CB, IFI);
        if (!Result.isSuccess())
          return kgpuError(M, "failed to force-inline device call to '" +
                                  Callee->getName() + "' in KGPU kernel '" +
                                  Kernel->getName() + "': " +
                                  Result.getFailureReason());
        DidInline = true;
        Changed = true;
      }
    }
  } while (DidInline);

  for (Function *Kernel : KernelSet) {
    for (Instruction &I : instructions(*Kernel)) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB)
        continue;
      if (Function *F = CB->getCalledFunction()) {
        if (F->isIntrinsic())
          continue;
      }
      if (CB->isInlineAsm())
        return kgpuError(M, I, "inline assembly is not supported in KGPU "
                               "kernel '" + Kernel->getName() + "'");
      if (CB->isIndirectCall())
        return kgpuError(M, I, "unresolved indirect call in KGPU kernel '" +
                                   Kernel->getName() + "'");
      Function *Callee = CB->getCalledFunction();
      std::string Name = Callee ? Callee->getName().str() : "<indirect>";
      return kgpuError(M, I, "unresolved non-intrinsic call to '" + Name +
                                 "' remaining in KGPU kernel '" +
                                 Kernel->getName() + "'");
    }
  }
  return Changed;
}

static bool getStrictFPMode(Module &M) {
  if (NamedMDNode *NM = M.getNamedMetadata("kgpu.fp_mode")) {
    if (NM->getNumOperands() > 0) {
      if (MDNode *N = NM->getOperand(0)) {
        for (Metadata *MD : N->operands()) {
          StringRef S = getMDString(MD);
          if (S == "strict")
            return true;
          if (S == "native")
            return false;
        }
      }
    }
  }
  if (NamedMDNode *MF = M.getNamedMetadata("llvm.module.flags")) {
    for (MDNode *N : MF->operands()) {
      if (!N || N->getNumOperands() < 3)
        continue;
      StringRef Key = getMDString(N->getOperand(1));
      if (Key != "kgpu.fp_mode" && Key != "kgpu-fp-mode")
        continue;
      StringRef Val = getMDString(N->getOperand(2));
      if (Val == "strict")
        return true;
      if (Val == "native")
        return false;
      if (auto *CAM = dyn_cast<ConstantAsMetadata>(N->getOperand(2)))
        if (auto *CI = dyn_cast<ConstantInt>(CAM->getValue()))
          return !CI->isZero();
    }
  }
  return false;
}

bool runProtectFP(Module &M) {
  bool ModuleStrict = getStrictFPMode(M);
  bool Changed = false;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    bool Strict = ModuleStrict;
    for (StringRef AttrName : {"kgpu-fp-mode", "kgpu_fp_mode"}) {
      Attribute FA = F.getFnAttribute(AttrName);
      if (FA.isValid() && FA.isStringAttribute()) {
        StringRef Val = FA.getValueAsString();
        if (Val == "strict")
          Strict = true;
        else if (Val == "native")
          Strict = false;
      }
    }
    const char *Denormal =
        Strict ? "ieee,ieee" : "preserve-sign,preserve-sign";
    auto SetAttr = [&](StringRef Name, StringRef Value) {
      Attribute A = F.getFnAttribute(Name);
      if (!A.isValid() || A.getValueAsString() != Value) {
        F.addFnAttr(Name, Value);
        Changed = true;
      }
    };
    SetAttr("no-nans-fp-math", "false");
    SetAttr("no-infs-fp-math", "false");
    SetAttr("unsafe-fp-math", "false");
    SetAttr("denormal-fp-math", Denormal);
    SetAttr("denormal-fp-math-f32", Denormal);
    if (Strict) {
      for (Instruction &I : instructions(F)) {
        auto *FPOp = dyn_cast<FPMathOperator>(&I);
        if (!FPOp)
          continue;
        FastMathFlags FMF = FPOp->getFastMathFlags();
        bool OnlyContract = !FMF.allowReassoc() && !FMF.noSignedZeros() &&
                            !FMF.allowReciprocal() && !FMF.approxFunc() &&
                            !FMF.noNaNs() && !FMF.noInfs();
        if (!OnlyContract)
          return kgpuError(M, I, "strict KGPU FP mode does not allow unsafe "
                                 "fast-math flags");
      }
    }
  }
  return Changed;
}

} // end anonymous namespace

namespace {

struct AddressSpaceInference {
  Module &M;
  DenseMap<Value *, unsigned> PtrAS;
  DenseMap<AllocaInst *, unsigned> AllocaElemAS;
  DenseMap<Value *, unsigned> IntAS;
  SmallVector<AddrSpaceCastInst *, 8> CastsToFold;

  explicit AddressSpaceInference(Module &M) : M(M) {}

  bool getAS(Value *V, unsigned &AS) const {
    auto It = PtrAS.find(V);
    if (It != PtrAS.end()) {
      AS = It->second;
      return true;
    }
    if (auto *CE = dyn_cast<ConstantExpr>(V)) {
      if (CE->getOpcode() == Instruction::AddrSpaceCast ||
          CE->getOpcode() == Instruction::GetElementPtr ||
          CE->getOpcode() == Instruction::BitCast)
        return getAS(CE->getOperand(0), AS);
    }
    if (auto *GV = dyn_cast<GlobalValue>(V)) {
      if (GV->getAddressSpace() != 0) {
        AS = GV->getAddressSpace();
        return true;
      }
    }
    if (V->getType()->isPointerTy()) {
      unsigned TAS = V->getType()->getPointerAddressSpace();
      if (TAS != 0) {
        AS = TAS;
        return true;
      }
    }
    return false;
  }

  bool setAS(Value *V, unsigned AS, bool &Progress) {
    if (AS == 0 || AS > 5)
      return kgpuError(M, "cannot assign unsupported address space " +
                              Twine(AS) + " to value");
    auto It = PtrAS.find(V);
    if (It != PtrAS.end()) {
      if (It->second == AS)
        return true;
      return kgpuError(M, "conflicting address-space provenance for value "
                          "(AS" + Twine(It->second) + " vs AS" + Twine(AS) +
                          ")");
    }
    PtrAS[V] = AS;
    Progress = true;
    return true;
  }

  bool initialize() {
    SmallVector<KGPUKernelInfo, 4> Kernels;
    if (!validateKernelMetadata(M, Kernels, /*RequireLowered=*/false))
      return false;
    for (KGPUKernelInfo &KI : Kernels) {
      if (KI.F->arg_size() == 0)
        continue;
      for (unsigned I = 0; I != KI.ArgCount; ++I) {
        KGPUArgInfo &AI = KI.Args[I];
        Argument *Arg = KI.F->getArg(I);
        if (AI.Kind != "ptr")
          continue;
        if (AI.AddressSpace == 0)
          return kgpuError(M, "pointer argument " + Twine(I) +
                                  " of KGPU kernel '" + KI.SourceName +
                                  "' has no concrete address space");
        bool Progress = false;
        if (!setAS(Arg, AI.AddressSpace, Progress))
          return false;
      }
    }
    for (GlobalVariable &GV : M.globals()) {
      if (GV.getAddressSpace() != 0)
        PtrAS[&GV] = GV.getAddressSpace();
    }
    for (Function &F : M) {
      if (F.getAddressSpace() != 0)
        PtrAS[&F] = F.getAddressSpace();
      for (Argument &A : F.args()) {
        if (A.getType()->isPointerTy() &&
            A.getType()->getPointerAddressSpace() != 0)
          PtrAS[&A] = A.getType()->getPointerAddressSpace();
      }
      for (Instruction &I : instructions(F)) {
        if (I.getType()->isPointerTy() &&
            I.getType()->getPointerAddressSpace() != 0)
          PtrAS[&I] = I.getType()->getPointerAddressSpace();
        if (auto *AI = dyn_cast<AllocaInst>(&I)) {
          PtrAS[AI] = 5;
          if (auto *PT = dyn_cast<PointerType>(AI->getAllocatedType())) {
            if (PT->getAddressSpace() != 0)
              AllocaElemAS[AI] = PT->getAddressSpace();
          }
        }
      }
    }
    return true;
  }

  bool inferFunction(Function &F, bool &ProgressAny) {
    for (Instruction &I : instructions(F)) {
      if (auto *AI = dyn_cast<AllocaInst>(&I)) {
        auto *ElemPT = dyn_cast<PointerType>(AI->getAllocatedType());
        if (!ElemPT)
          continue;
        for (User *U : AI->users()) {
          auto *SI = dyn_cast<StoreInst>(U);
          if (!SI || SI->getPointerOperand() != AI)
            continue;
          Value *V = SI->getValueOperand();
          if (isa<ConstantPointerNull>(V) || isa<UndefValue>(V) ||
              isa<PoisonValue>(V))
            continue;
          unsigned AS = 0;
          if (!getAS(V, AS))
            continue;
          auto It = AllocaElemAS.find(AI);
          if (It == AllocaElemAS.end()) {
            AllocaElemAS[AI] = AS;
            ProgressAny = true;
          } else if (It->second != AS) {
            return kgpuError(M, "conflicting address spaces " +
                                    Twine(It->second) + " and " + Twine(AS) +
                                    " stored into pointer alloca");
          }
        }
        continue;
      }
      if (auto *LI = dyn_cast<LoadInst>(&I)) {
        if (!LI->getType()->isPointerTy())
          continue;
        if (auto *AI = dyn_cast<AllocaInst>(LI->getPointerOperand())) {
          auto It = AllocaElemAS.find(AI);
          if (It != AllocaElemAS.end())
            if (!setAS(LI, It->second, ProgressAny))
              return false;
        }
        continue;
      }
      if (auto *GEP = dyn_cast<GetElementPtrInst>(&I)) {
        unsigned AS = 0;
        if (getAS(GEP->getPointerOperand(), AS))
          if (!setAS(GEP, AS, ProgressAny))
            return false;
        continue;
      }
      if (auto *AC = dyn_cast<AddrSpaceCastInst>(&I)) {
        unsigned SrcAS = 0;
        unsigned DestAS = AC->getType()->getPointerAddressSpace();
        if (getAS(AC->getOperand(0), SrcAS)) {
          if (DestAS != 0 && DestAS != SrcAS)
            return kgpuError(M,
                             "unsupported address-space cast from AS" +
                                 Twine(SrcAS) + " to AS" + Twine(DestAS));
          if (!setAS(AC, SrcAS, ProgressAny))
            return false;
        }
        continue;
      }
      if (auto *Phi = dyn_cast<PHINode>(&I)) {
        if (!Phi->getType()->isPointerTy())
          continue;
        unsigned Common = 0;
        for (Value *In : Phi->incoming_values()) {
          unsigned AS = 0;
          if (isa<ConstantPointerNull>(In) || isa<UndefValue>(In) ||
              isa<PoisonValue>(In))
            continue;
          if (!getAS(In, AS)) {
            Common = 0;
            break;
          }
          if (Common && Common != AS) {
            Common = 0;
            break;
          }
          Common = AS;
        }
        if (Common && !setAS(Phi, Common, ProgressAny))
          return false;
        continue;
      }
      if (auto *SI = dyn_cast<SelectInst>(&I)) {
        if (!SI->getType()->isPointerTy())
          continue;
        unsigned T = 0, F = 0;
        bool HasT = getAS(SI->getTrueValue(), T);
        bool HasF = getAS(SI->getFalseValue(), F);
        if (HasT && HasF && T != F)
          return kgpuError(M, "select combines conflicting address spaces AS" +
                                  Twine(T) + " and AS" + Twine(F));
        unsigned AS = HasT ? T : (HasF ? F : 0);
        if (AS && !setAS(SI, AS, ProgressAny))
          return false;
        continue;
      }
      if (auto *BC = dyn_cast<BitCastInst>(&I)) {
        if (BC->getType()->isPointerTy()) {
          unsigned AS = 0;
          if (getAS(BC->getOperand(0), AS))
            if (!setAS(BC, AS, ProgressAny))
              return false;
        } else if (BC->getType()->isIntegerTy()) {
          auto It = IntAS.find(BC->getOperand(0));
          if (It != IntAS.end() && !IntAS.count(BC)) {
            IntAS[BC] = It->second;
            ProgressAny = true;
          }
        }
        continue;
      }
      if (auto *SI = dyn_cast<SelectInst>(&I)) {
        if (!SI->getType()->isPointerTy())
          continue;
        unsigned AS0 = 0, AS1 = 0;
        bool K0 = getAS(SI->getTrueValue(), AS0);
        bool K1 = getAS(SI->getFalseValue(), AS1);
        bool Null0 = isa<ConstantPointerNull>(SI->getTrueValue());
        bool Null1 = isa<ConstantPointerNull>(SI->getFalseValue());
        if (K0 && K1) {
          if (AS0 != AS1)
            return kgpuError(M, SI, "mixed address-space select (AS" +
                                        Twine(AS0) + " vs AS" + Twine(AS1) +
                                        ")");
          if (!setAS(SI, AS0, ProgressAny))
            return false;
        } else if (K0 && Null1) {
          if (!setAS(SI, AS0, ProgressAny))
            return false;
        } else if (K1 && Null0) {
          if (!setAS(SI, AS1, ProgressAny))
            return false;
        }
        continue;
      }
      if (auto *PN = dyn_cast<PHINode>(&I)) {
        if (!PN->getType()->isPointerTy())
          continue;
        unsigned FoundAS = 0;
        bool HasFound = false;
        for (Value *V : PN->incoming_values()) {
          if (isa<ConstantPointerNull>(V) || isa<UndefValue>(V) ||
              isa<PoisonValue>(V))
            continue;
          unsigned AS = 0;
          if (!getAS(V, AS))
            continue;
          if (!HasFound) {
            FoundAS = AS;
            HasFound = true;
          } else if (FoundAS != AS) {
            return kgpuError(M, PN, "mixed address-space PHI (AS" +
                                        Twine(FoundAS) + " vs AS" + Twine(AS) +
                                        "); path splitting is required");
          }
        }
        if (HasFound && !setAS(PN, FoundAS, ProgressAny))
          return false;
        continue;
      }
      if (auto *ITP = dyn_cast<IntToPtrInst>(&I)) {
        Type *DestTy = ITP->getType();
        unsigned DestAS = DestTy->getPointerAddressSpace();
        unsigned SrcAS = 0;
        bool HasSrc = false;
        auto It = IntAS.find(ITP->getOperand(0));
        if (It != IntAS.end()) {
          SrcAS = It->second;
          HasSrc = true;
        }
        if (DestAS != 0) {
          if (HasSrc && SrcAS != DestAS)
            return kgpuError(M, ITP, "conflicting address-space provenance "
                                     "in inttoptr: source is AS" +
                                         Twine(SrcAS) + ", destination is AS" +
                                         Twine(DestAS));
          if (!setAS(ITP, DestAS, ProgressAny))
            return false;
        } else if (HasSrc) {
          if (!setAS(ITP, SrcAS, ProgressAny))
            return false;
        }
        continue;
      }
      if (auto *PTI = dyn_cast<PtrToIntInst>(&I)) {
        unsigned SrcAS = 0;
        if (!getAS(PTI->getPointerOperand(), SrcAS))
          continue;
        unsigned PtrBits =
            M.getDataLayout().getPointerSizeInBits(PTI->getPointerAddressSpace());
        unsigned IntBits = PTI->getType()->getIntegerBitWidth();
        if (IntBits != PtrBits)
          return kgpuError(M, PTI, "ptrtoint width mismatch: pointer is " +
                                       Twine(PtrBits) + " bits, result is " +
                                       Twine(IntBits) + " bits");
        auto It = IntAS.find(PTI);
        if (It == IntAS.end()) {
          IntAS[PTI] = SrcAS;
          ProgressAny = true;
        } else if (It->second != SrcAS) {
          return kgpuError(M, PTI, "conflicting ptrtoint provenance");
        }
        continue;
      }
      if (auto *SI = dyn_cast<SelectInst>(&I)) {
        if (!SI->getType()->isIntegerTy())
          continue;
        auto I0 = IntAS.find(SI->getTrueValue());
        auto I1 = IntAS.find(SI->getFalseValue());
        if (I0 != IntAS.end() && I1 != IntAS.end() && I0->second != I1->second)
          return kgpuError(M, SI, "integer select merges pointer provenance "
                                  "from different address spaces");
        continue;
      }
      if (auto *PN = dyn_cast<PHINode>(&I)) {
        if (!PN->getType()->isIntegerTy())
          continue;
        bool Has = false;
        unsigned AS = 0;
        for (Value *V : PN->incoming_values()) {
          auto It = IntAS.find(V);
          if (It == IntAS.end())
            continue;
          if (!Has) {
            Has = true;
            AS = It->second;
          } else if (AS != It->second) {
            return kgpuError(M, PN, "integer PHI merges pointer provenance from "
                                    "different address spaces");
          }
        }
        continue;
      }
    }
    return true;
  }

  bool validate(ArrayRef<KGPUKernelInfo> Kernels) {
    // Kernels is read-only here; all updates happen during apply().
    for (Function &F : M) {
      for (Instruction &I : instructions(F)) {
        if (auto *SI = dyn_cast<SelectInst>(&I)) {
          if (!SI->getType()->isPointerTy())
            continue;
          unsigned A0 = 0, A1 = 0;
          bool K0 = getAS(SI->getTrueValue(), A0);
          bool K1 = getAS(SI->getFalseValue(), A1);
          bool N0 = isa<ConstantPointerNull>(SI->getTrueValue()) ||
                    isa<UndefValue>(SI->getTrueValue()) ||
                    isa<PoisonValue>(SI->getTrueValue());
          bool N1 = isa<ConstantPointerNull>(SI->getFalseValue()) ||
                    isa<UndefValue>(SI->getFalseValue()) ||
                    isa<PoisonValue>(SI->getFalseValue());
          if ((K0 && !K1 && !N1) || (K1 && !K0 && !N0))
            return kgpuError(M, SI, "cannot prove a single address space for "
                                    "select operand");
          if (K0 && K1 && A0 != A1)
            return kgpuError(M, SI, "mixed address-space select");
        }
        if (auto *PN = dyn_cast<PHINode>(&I)) {
          if (!PN->getType()->isPointerTy())
            continue;
          unsigned ResAS = 0;
          bool HasRes = getAS(PN, ResAS);
          for (Value *V : PN->incoming_values()) {
            if (isa<ConstantPointerNull>(V) || isa<UndefValue>(V) ||
                isa<PoisonValue>(V))
              continue;
            unsigned AS = 0;
            if (!getAS(V, AS)) {
              if (HasRes)
                return kgpuError(M, PN, "cannot prove address space for PHI "
                                        "incoming value");
              continue;
            }
            if (HasRes && AS != ResAS)
              return kgpuError(M, PN, "mixed address-space PHI; path splitting "
                                      "is required");
            if (!HasRes) {
              HasRes = true;
              ResAS = AS;
            }
          }
          if (!HasRes)
            return kgpuError(M, PN, "cannot prove a single address space for "
                                    "pointer PHI");
        }
        if (auto *CI = dyn_cast<AddrSpaceCastInst>(&I)) {
          unsigned SrcAS = 0;
          unsigned DestAS = CI->getType()->getPointerAddressSpace();
          if (!getAS(CI->getOperand(0), SrcAS))
            return kgpuError(M, CI, "addrspacecast from unknown generic "
                                    "pointer (AS0 provenance not proven)");
          if (DestAS != 0 && DestAS != SrcAS)
            return kgpuError(M, CI, "illegal addrspacecast from AS" +
                                        Twine(SrcAS) + " to AS" +
                                        Twine(DestAS));
          if (DestAS == 0 && SrcAS == 0)
            return kgpuError(M, CI, "illegal addrspacecast between generic "
                                    "address spaces");
          CastsToFold.push_back(CI);
        }
      }
    }
    for (AddrSpaceCastInst *CI : CastsToFold) {
      unsigned SrcAS = 0;
      getAS(CI->getOperand(0), SrcAS);
      if (auto *PT = dyn_cast<PointerType>(CI->getOperand(0)->getType())) {
        if (PT->getAddressSpace() == 0)
          PtrAS[CI] = SrcAS;
        else
          PtrAS[CI] = PT->getAddressSpace();
      }
    }

    auto CheckMemoryPtr = [&](Instruction &I, Value *V, StringRef What) -> bool {
      unsigned AS = 0;
      if (!getAS(V, AS) || AS == 0)
        return kgpuError(M, I, "memory access through " + What +
                                   " pointer has unknown address space (AS0 "
                                   "generic pointer without proven provenance)");
      if (AS != 1 && AS != 3 && AS != 4 && AS != 5)
        return kgpuError(M, I, "memory access through " + What +
                                   " pointer uses unsupported address space AS" +
                                   Twine(AS));
      return true;
    };
    for (Function &F : M) {
      for (Instruction &I : instructions(F)) {
        if (auto *LI = dyn_cast<LoadInst>(&I)) {
          if (!CheckMemoryPtr(I, LI->getPointerOperand(), "load"))
            return false;
        } else if (auto *SI = dyn_cast<StoreInst>(&I)) {
          if (!CheckMemoryPtr(I, SI->getPointerOperand(), "store"))
            return false;
        } else if (auto *RMW = dyn_cast<AtomicRMWInst>(&I)) {
          if (!CheckMemoryPtr(I, RMW->getPointerOperand(), "atomicrmw"))
            return false;
        } else if (auto *CX = dyn_cast<AtomicCmpXchgInst>(&I)) {
          if (!CheckMemoryPtr(I, CX->getPointerOperand(), "cmpxchg"))
            return false;
        } else if (auto *MI = dyn_cast<MemIntrinsic>(&I)) {
          if (!CheckMemoryPtr(I, MI->getRawDest(), "memory intrinsic"))
            return false;
          if (auto *MTI = dyn_cast<MemTransferInst>(MI))
            if (!CheckMemoryPtr(I, MTI->getRawSource(), "memory intrinsic"))
              return false;
        }
      }
    }
    for (const KGPUKernelInfo &KI : Kernels) {
      if (KI.F->arg_size() == 0)
        continue;
      for (unsigned I = 0; I != KI.ArgCount; ++I) {
        if (KI.Args[I].Kind != "ptr")
          continue;
        Argument *Arg = KI.F->getArg(I);
        unsigned AS = 0;
        if (!getAS(Arg, AS))
          continue;
        if (AS != KI.Args[I].AddressSpace)
          return kgpuError(M, "inferred address space AS" + Twine(AS) +
                                  " for argument " + Twine(I) +
                                  " of KGPU kernel '" + KI.SourceName +
                                  "' conflicts with metadata AS" +
                                  Twine(KI.Args[I].AddressSpace));
      }
    }
    return true;
  }

  bool apply() {
    bool Changed = false;
    SmallVector<Instruction *, 8> LifetimeCalls;
    for (Function &F : M) {
      for (Instruction &I : instructions(F)) {
        auto *II = dyn_cast<IntrinsicInst>(&I);
        if (!II)
          continue;
        if (II->getIntrinsicID() != Intrinsic::lifetime_start &&
            II->getIntrinsicID() != Intrinsic::lifetime_end)
          continue;
        Value *Ptr = II->getArgOperand(1);
        auto *AI = dyn_cast<AllocaInst>(Ptr->stripPointerCasts());
        if (!AI)
          continue;
        auto It = PtrAS.find(AI);
        if (It != PtrAS.end() && It->second == 5 &&
            AI->getType()->getPointerAddressSpace() != 5)
          LifetimeCalls.push_back(II);
      }
    }
    for (Instruction *I : LifetimeCalls) {
      I->eraseFromParent();
      Changed = true;
    }
    if (!CastsToFold.empty()) {
      SmallPtrSet<AddrSpaceCastInst *, 8> FoldSet(CastsToFold.begin(),
                                                   CastsToFold.end());
      for (AddrSpaceCastInst *CI : CastsToFold) {
        Value *Src = CI->getOperand(0);
        if (CI->getType() != Src->getType())
          CI->mutateType(Src->getType());
        CI->replaceAllUsesWith(Src);
        CI->eraseFromParent();
        Changed = true;
      }
      CastsToFold.clear();
    }

    auto NewPtrTy = [&](unsigned AS) {
      return PointerType::get(M.getContext(), AS);
    };

    // Rebuild kernel functions whose formal pointer argument types change.
    SmallVector<KGPUKernelInfo, 4> Kernels;
    if (!validateKernelMetadata(M, Kernels, /*RequireLowered=*/false))
      return false;
    for (KGPUKernelInfo &KI : Kernels) {
      Function *F = KI.F;
      if (F->arg_size() == 0)
        continue;
      bool NeedRebuild = false;
      SmallVector<Type *, 8> NewParamTypes;
      NewParamTypes.reserve(F->arg_size());
      for (unsigned I = 0; I != F->arg_size(); ++I) {
        Argument *Arg = F->getArg(I);
        unsigned AS = 0;
        if (Arg->getType()->isPointerTy() && getAS(Arg, AS) &&
            Arg->getType()->getPointerAddressSpace() != AS) {
          NewParamTypes.push_back(NewPtrTy(AS));
          NeedRebuild = true;
        } else {
          NewParamTypes.push_back(Arg->getType());
        }
      }
      if (!NeedRebuild)
        continue;
      std::string OrigName = F->getName().str();
      auto *NewFT = FunctionType::get(F->getReturnType(), NewParamTypes,
                                      F->isVarArg());
      Function *NewF = Function::Create(
          NewFT, F->getLinkage(), F->getAddressSpace(), "", F->getParent());
      NewF->setCallingConv(F->getCallingConv());
      NewF->setVisibility(F->getVisibility());
      NewF->setDLLStorageClass(F->getDLLStorageClass());
      NewF->setDSOLocal(F->isDSOLocal());
      NewF->setUnnamedAddr(F->getUnnamedAddr());
      NewF->setAlignment(F->getAlign());
      NewF->setComdat(F->getComdat());
      NewF->setAttributes(AttributeList::get(
          M.getContext(), F->getAttributes().getFnAttrs(), AttributeSet(),
          ArrayRef<AttributeSet>()));
      NewF->copyMetadata(F, 0);
      if (DISubprogram *SP = F->getSubprogram()) {
        F->setSubprogram(nullptr);
        NewF->setSubprogram(SP);
      }
      NewF->splice(NewF->end(), F);
      for (unsigned I = 0; I != F->arg_size(); ++I) {
        Argument *OldArg = F->getArg(I);
        Argument *NewArg = NewF->getArg(I);
        replaceValueUses(M, OldArg, NewArg);
      }
      F->replaceAllUsesWith(NewF);
      F->eraseFromParent();
      NewF->setName(OrigName);
      KI.F = NewF;
      Changed = true;
    }

    for (Function &F : M) {
      for (Instruction &I : instructions(F)) {
        if (!I.getType()->isPointerTy())
          continue;
        auto It = PtrAS.find(&I);
        if (It == PtrAS.end())
          continue;
        unsigned AS = It->second;
        if (AS == 0 || I.getType()->getPointerAddressSpace() == AS)
          continue;
        if (auto *AI = dyn_cast<AllocaInst>(&I)) {
          AI->mutateType(NewPtrTy(AS));
          if (AI->getAllocatedType()->isPointerTy()) {
            auto ElemIt = AllocaElemAS.find(AI);
            if (ElemIt != AllocaElemAS.end())
              AI->setAllocatedType(NewPtrTy(ElemIt->second));
          }
          Changed = true;
          continue;
        }
        I.mutateType(NewPtrTy(AS));
        Changed = true;
      }
    }

    // Fold generic addrspacecast/getelementptr constant expressions that
    // feed proven GEP/load/store operands after the concrete address space
    // was inferred. Constant expression GEPs must be rebuilt with concrete
    // pointer types so the IR verifier accepts the mutated instruction.
    std::function<Value *(Value *, unsigned)> FoldConstPtr =
        [&](Value *V, unsigned AS) -> Value * {
      auto *CE = dyn_cast<ConstantExpr>(V);
      if (!CE || AS == 0)
        return V;
      unsigned Opc = CE->getOpcode();
      if (Opc == Instruction::AddrSpaceCast ||
          Opc == Instruction::BitCast) {
        Value *Nested = FoldConstPtr(CE->getOperand(0), AS);
        if (Nested->getType()->isPointerTy() &&
            Nested->getType()->getPointerAddressSpace() == AS)
          return Nested;
        return V;
      }
      if (Opc == Instruction::GetElementPtr) {
        auto *GOP = cast<GEPOperator>(CE);
        Value *Base = FoldConstPtr(GOP->getPointerOperand(), AS);
        if (Base != GOP->getPointerOperand() && Base->getType()->isPointerTy() &&
            Base->getType()->getPointerAddressSpace() == AS) {
          SmallVector<Constant *, 8> Idx;
          for (unsigned I = 1; I < CE->getNumOperands(); ++I)
            Idx.push_back(cast<Constant>(CE->getOperand(I)));
          return ConstantExpr::getGetElementPtr(GOP->getSourceElementType(),
                                                cast<Constant>(Base), Idx,
                                                GOP->isInBounds());
        }
      }
      return V;
    };
    for (Function &F : M) {
      for (Instruction &I : instructions(F)) {
        Value *PtrOp = nullptr;
        unsigned TargetAS = 0;
        if (auto *GEP = dyn_cast<GetElementPtrInst>(&I)) {
          PtrOp = GEP->getPointerOperand();
          getAS(GEP, TargetAS);
        } else if (auto *LI = dyn_cast<LoadInst>(&I)) {
          PtrOp = LI->getPointerOperand();
          getAS(PtrOp, TargetAS);
        } else if (auto *SI = dyn_cast<StoreInst>(&I)) {
          PtrOp = SI->getPointerOperand();
          getAS(PtrOp, TargetAS);
          if (auto *AI = dyn_cast<AllocaInst>(SI->getPointerOperand())) {
            Type *ATy = AI->getAllocatedType();
            if (ATy->isPointerTy() && ATy->getPointerAddressSpace() != 0) {
              Value *NV = FoldConstPtr(SI->getValueOperand(),
                                       ATy->getPointerAddressSpace());
              if (NV != SI->getValueOperand() && NV->getType()->isPointerTy() &&
                  NV->getType()->getPointerAddressSpace() ==
                      ATy->getPointerAddressSpace()) {
                SI->setOperand(0, NV);
                Changed = true;
              }
            }
          }
        }
        if (!PtrOp || TargetAS == 0)
          continue;
        Value *NP = FoldConstPtr(PtrOp, TargetAS);
        if (NP != PtrOp && NP->getType()->isPointerTy() &&
            NP->getType()->getPointerAddressSpace() == TargetAS) {
          I.replaceUsesOfWith(PtrOp, NP);
          Changed = true;
        }
      }
    }

    // Adapt null/undef pointer constants to the now-concrete pointer type.
    for (Function &F : M) {
      for (Instruction &I : instructions(F)) {
        auto AdaptUse = [&](Use &U, Type *ExpectedTy) {
          if (!ExpectedTy || !ExpectedTy->isPointerTy())
            return;
          Value *V = U.get();
          if (isa<ConstantPointerNull>(V) || isa<UndefValue>(V)) {
            if (V->getType() != ExpectedTy) {
              if (isa<ConstantPointerNull>(V))
                U.set(ConstantPointerNull::get(cast<PointerType>(ExpectedTy)));
              else if (isa<PoisonValue>(V))
                U.set(PoisonValue::get(ExpectedTy));
              else
                U.set(UndefValue::get(ExpectedTy));
              Changed = true;
            }
          }
        };
        if (auto *SI = dyn_cast<StoreInst>(&I)) {
          if (auto *AI = dyn_cast<AllocaInst>(SI->getPointerOperand())) {
            AdaptUse(SI->getOperandUse(0), AI->getAllocatedType());
          } else if (SI->getPointerOperand()->getType()->isPointerTy()) {
            // Store value type is not forced by opaque pointer; only adapt if
            // both values are pointers and the destination is private storage.
            (void)SI;
          }
        } else if (auto *SI = dyn_cast<SelectInst>(&I)) {
          if (SI->getType()->isPointerTy()) {
            AdaptUse(SI->getOperandUse(1), SI->getType());
            AdaptUse(SI->getOperandUse(2), SI->getType());
          }
        } else if (auto *PN = dyn_cast<PHINode>(&I)) {
          if (PN->getType()->isPointerTy()) {
            for (unsigned Idx = 0; Idx != PN->getNumIncomingValues(); ++Idx)
              AdaptUse(PN->getOperandUse(Idx), PN->getType());
          }
        } else if (auto *IC = dyn_cast<ICmpInst>(&I)) {
          if (IC->getOperand(0)->getType()->isPointerTy()) {
            Type *T0 = IC->getOperand(0)->getType();
            Type *T1 = IC->getOperand(1)->getType();
            if (T0 == T1)
              continue;
            if (T0->getPointerAddressSpace() != 0)
              AdaptUse(IC->getOperandUse(1), T0);
            else
              AdaptUse(IC->getOperandUse(0), T1);
          }
        }
      }
    }
    return Changed;
  }
};

bool inferAddressSpacesCore(Module &M) {
  AddressSpaceInference Inference(M);
  if (!Inference.initialize())
    return false;
  bool Progress = true;
  unsigned Iterations = 0;
  while (Progress && Iterations++ < 64) {
    Progress = false;
    for (Function &F : M) {
      if (!Inference.inferFunction(F, Progress))
        return false;
    }
  }
  if (Iterations >= 64)
    return kgpuError(M, "address-space inference did not converge");
  SmallVector<KGPUKernelInfo, 4> Kernels;
  if (!validateKernelMetadata(M, Kernels, /*RequireLowered=*/false))
    return false;
  if (!Inference.validate(Kernels))
    return false;
  return Inference.apply();
}

} // end anonymous namespace

namespace {

bool readFixedBlockShape(Module &M, uint32_t &BX, uint32_t &BY, uint32_t &BZ) {
  NamedMDNode *NM = M.getNamedMetadata("kgpu.block_shape");
  if (!NM || NM->getNumOperands() == 0)
    return false;
  bool Have = false;
  uint32_t Dims[3] = {0, 0, 0};
  for (MDNode *N : NM->operands()) {
    if (!N || N->getNumOperands() != 3 ||
        !isa<ConstantAsMetadata>(N->getOperand(0)) ||
        !isa<ConstantAsMetadata>(N->getOperand(1)) ||
        !isa<ConstantAsMetadata>(N->getOperand(2))) {
      kgpuError(M, "malformed !kgpu.block_shape metadata");
      return false;
    }
    uint32_t Cur[3];
    for (unsigned I = 0; I != 3; ++I) {
      auto *CI = dyn_cast<ConstantInt>(
          cast<ConstantAsMetadata>(N->getOperand(I))->getValue());
      if (!CI || CI->getBitWidth() != 32 || CI->getZExtValue() < 1 ||
          CI->getZExtValue() > 256) {
        kgpuError(M, "invalid !kgpu.block_shape dimension");
        return false;
      }
      Cur[I] = static_cast<uint32_t>(CI->getZExtValue());
    }
    if (uint64_t{Cur[0]} * Cur[1] * Cur[2] > 256) {
      kgpuError(M, "!kgpu.block_shape product exceeds 256 threads per CTA");
      return false;
    }
    if (!Have) {
      Dims[0] = Cur[0];
      Dims[1] = Cur[1];
      Dims[2] = Cur[2];
      Have = true;
    } else if (Dims[0] != Cur[0] || Dims[1] != Cur[1] ||
               Dims[2] != Cur[2]) {
      kgpuError(M, "conflicting !kgpu.block_shape metadata in module");
      return false;
    }
  }
  BX = Dims[0];
  BY = Dims[1];
  BZ = Dims[2];
  return Have;
}

bool lowerBlockShape(Module &M) {
  uint32_t BX = 0, BY = 0, BZ = 0;
  if (!readFixedBlockShape(M, BX, BY, BZ))
    return false;
  Function *PhysFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::kgpu_read_tid_x);
  Type *I32 = Type::getInt32Ty(M.getContext());
  bool Changed = false;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    SmallVector<CallInst *, 16> Calls;
    for (Instruction &I : instructions(F)) {
      auto *CI = dyn_cast<CallInst>(&I);
      if (!CI)
        continue;
      Function *Callee = CI->getCalledFunction();
      if (!Callee)
        continue;
      StringRef N = Callee->getName();
      if (N == "llvm.kgpu.read.tid.x" || N == "llvm.kgpu.read.tid.y" ||
          N == "llvm.kgpu.read.tid.z" || N == "llvm.kgpu.read.ntid.x" ||
          N == "llvm.kgpu.read.ntid.y" || N == "llvm.kgpu.read.ntid.z")
        Calls.push_back(CI);
    }
    if (Calls.empty())
      continue;
    IRBuilder<> PB(&*F.getEntryBlock().getFirstInsertionPt());
    CallInst *Phys = PB.CreateCall(PhysFn, {}, "kgpu.tid.phys");
    auto Const = [&](uint32_t V) { return ConstantInt::get(I32, V); };
    for (CallInst *Call : Calls) {
      StringRef N = Call->getCalledFunction()->getName();
      IRBuilder<> B(Call);
      Value *Repl = nullptr;
      if (N == "llvm.kgpu.read.tid.x") {
        Repl = BX == 1 ? Const(0) : B.CreateURem(Phys, Const(BX));
      } else if (N == "llvm.kgpu.read.tid.y") {
        if (BY == 1) {
          Repl = Const(0);
        } else {
          Value *Base = BX == 1 ? Phys : B.CreateUDiv(Phys, Const(BX));
          Repl = B.CreateURem(Base, Const(BY));
        }
      } else if (N == "llvm.kgpu.read.tid.z") {
        if (BZ == 1) {
          Repl = Const(0);
        } else {
          uint32_t XY = BX * BY;
          Repl = XY == 1 ? static_cast<Value *>(Phys)
                         : B.CreateUDiv(Phys, Const(XY));
        }
      } else if (N == "llvm.kgpu.read.ntid.x") {
        Repl = Const(BX);
      } else if (N == "llvm.kgpu.read.ntid.y") {
        Repl = Const(BY);
      } else if (N == "llvm.kgpu.read.ntid.z") {
        Repl = Const(BZ);
      }
      if (!Repl)
        continue;
      Call->replaceAllUsesWith(Repl);
      Call->eraseFromParent();
      Changed = true;
    }
  }
  return Changed;
}

bool runLowerKernelArgs(Module &M) {
  SmallVector<KGPUKernelInfo, 4> Kernels;
  if (!validateKernelMetadata(M, Kernels, /*RequireLowered=*/false))
    return false;

  bool NeedInfer = false;
  for (KGPUKernelInfo &KI : Kernels) {
    if (KI.F->arg_size() == 0)
      continue;
    for (unsigned I = 0; I != KI.ArgCount; ++I) {
      Argument *Arg = KI.F->getArg(I);
      if (KI.Args[I].Kind == "ptr" && Arg->getType()->isPointerTy() &&
          Arg->getType()->getPointerAddressSpace() == 0 &&
          KI.Args[I].AddressSpace != 0)
        NeedInfer = true;
    }
  }
  if (NeedInfer) {
    if (!inferAddressSpacesCore(M))
      return false;
    Kernels.clear();
    if (!validateKernelMetadata(M, Kernels, /*RequireLowered=*/false))
      return false;
  }

  bool Changed = false;
  Function *ParamLoadFn = nullptr;
  for (KGPUKernelInfo &KI : Kernels) {
    Function *F = KI.F;
    F->addFnAttr("kgpu.param.words", std::to_string(KI.ParamBytes / 4));
    if (F->arg_size() == 0)
      continue;
    if (!ParamLoadFn)
      ParamLoadFn =
          Intrinsic::getOrInsertDeclaration(&M, Intrinsic::kgpu_param_load_i32);
    if (F->arg_size() != KI.ArgCount)
      return kgpuError(M, "KGPU kernel '" + F->getName() +
                              "' argument count does not match metadata");
    for (Instruction &I : instructions(*F)) {
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        if (CB->getCalledFunction() == F)
          return kgpuError(M, I, "calling a KGPU kernel entry is not "
                                 "supported");
      }
    }

    std::string OrigName = F->getName().str();
    auto *NewFT = FunctionType::get(F->getReturnType(), false);
    Function *NewF = Function::Create(
        NewFT, F->getLinkage(), F->getAddressSpace(), "", F->getParent());
    NewF->setCallingConv(F->getCallingConv());
    NewF->setVisibility(F->getVisibility());
    NewF->setDLLStorageClass(F->getDLLStorageClass());
    NewF->setDSOLocal(F->isDSOLocal());
    NewF->setUnnamedAddr(F->getUnnamedAddr());
    NewF->setAlignment(F->getAlign());
    NewF->setComdat(F->getComdat());
    NewF->setAttributes(AttributeList::get(
        M.getContext(), F->getAttributes().getFnAttrs(), AttributeSet(),
        ArrayRef<AttributeSet>()));
    NewF->copyMetadata(F, 0);
    NewF->addFnAttr("kgpu.param.words", std::to_string(KI.ParamBytes / 4));
    if (DISubprogram *SP = F->getSubprogram()) {
      F->setSubprogram(nullptr);
      NewF->setSubprogram(SP);
    }
    NewF->splice(NewF->end(), F);

    IRBuilder<> B(&*NewF->getEntryBlock().getFirstInsertionPt());
    if (Instruction *First = &NewF->getEntryBlock().front())
      B.SetCurrentDebugLocation(First->getDebugLoc());

    auto EmitWordLoad = [&](unsigned WordIndex) -> Value * {
      if (WordIndex >= KGPUMaxParamWords)
        return nullptr;
      unsigned CIDX = paramCIdx(WordIndex);
      if (CIDX > KGPUMaxWindowWord)
        return nullptr;
      CallInst *CI =
          B.CreateCall(ParamLoadFn, {B.getInt32(CIDX)}, "kgpu.param");
      return CI;
    };

    SmallVector<Argument *, 8> OldArgs(F->arg_size());
    for (unsigned I = 0; I != F->arg_size(); ++I)
      OldArgs[I] = F->getArg(I);

    for (unsigned I = 0; I != OldArgs.size(); ++I) {
      Argument *Arg = OldArgs[I];
      KGPUArgInfo &AI = KI.Args[I];
      if (Arg->use_empty())
        continue;
      Type *ArgTy = Arg->getType();
      unsigned WordOffset = AI.ByteOffset / 4;
      Value *Replacement = nullptr;

      if (ArgTy->isPointerTy()) {
        unsigned AS = ArgTy->getPointerAddressSpace();
        if (AS == 0)
          AS = AI.AddressSpace;
        if (AS == 0)
          return kgpuError(M, "cannot lower pointer argument " + Twine(I) +
                                  " of KGPU kernel '" + F->getName() +
                                  "' without a concrete address space");
        if (ArgTy->getPointerAddressSpace() != 0 &&
            ArgTy->getPointerAddressSpace() != AS)
          return kgpuError(M, "pointer argument " + Twine(I) +
                                  " address space mismatch during lowering");
        if (AI.ByteSize != 4)
          return kgpuError(M, "pointer argument " + Twine(I) +
                                  " must occupy one word");
        Value *W = EmitWordLoad(WordOffset);
        if (!W)
          return kgpuError(M, "parameter word index out of range during "
                              "lowering");
        Replacement = B.CreateIntToPtr(
            W, PointerType::get(M.getContext(), AS), "kgpu.arg.ptr");
      } else if (ArgTy->isFloatTy()) {
        if (AI.ByteSize != 4)
          return kgpuError(M, "f32 argument " + Twine(I) +
                                  " must occupy one word");
        Value *W = EmitWordLoad(WordOffset);
        if (!W)
          return kgpuError(M, "parameter word index out of range during "
                              "lowering");
        Replacement = B.CreateBitCast(W, ArgTy, "kgpu.arg.f32");
      } else if (ArgTy->isDoubleTy()) {
        if (AI.ByteSize != 8)
          return kgpuError(M, "f64 argument " + Twine(I) +
                                  " must occupy two words");
        Value *Lo = EmitWordLoad(WordOffset);
        Value *Hi = EmitWordLoad(WordOffset + 1);
        if (!Lo || !Hi)
          return kgpuError(M, "parameter word index out of range during "
                              "lowering");
        Type *I64Ty = Type::getInt64Ty(M.getContext());
        Value *Lo64 = B.CreateZExt(Lo, I64Ty);
        Value *Hi64 = B.CreateZExt(Hi, I64Ty);
        Hi64 = B.CreateShl(Hi64, 32);
        Value *Bits = B.CreateOr(Lo64, Hi64);
        Replacement = B.CreateBitCast(Bits, ArgTy, "kgpu.arg.f64");
      } else if (auto *IT = dyn_cast<IntegerType>(ArgTy)) {
        unsigned Bits = IT->getBitWidth();
        if (Bits == 32) {
          if (AI.ByteSize != 4)
            return kgpuError(M, "i32 argument " + Twine(I) +
                                    " must occupy one word");
          Replacement = EmitWordLoad(WordOffset);
        } else if (Bits == 64) {
          if (AI.ByteSize != 8)
            return kgpuError(M, "i64 argument " + Twine(I) +
                                    " must occupy two words");
          Value *Lo = EmitWordLoad(WordOffset);
          Value *Hi = EmitWordLoad(WordOffset + 1);
          if (!Lo || !Hi)
            return kgpuError(M, "parameter word index out of range during "
                                "lowering");
          Value *Lo64 = B.CreateZExt(Lo, ArgTy);
          Value *Hi64 = B.CreateZExt(Hi, ArgTy);
          Hi64 = B.CreateShl(Hi64, 32);
          Replacement = B.CreateOr(Lo64, Hi64);
        } else if (Bits < 32) {
          Value *W = EmitWordLoad(WordOffset);
          if (!W)
            return kgpuError(M, "parameter word index out of range during "
                                "lowering");
          Replacement = B.CreateTrunc(W, ArgTy);
        } else {
          return kgpuError(M, "unsupported integer kernel parameter type");
        }
        if (!Replacement)
          return kgpuError(M, "parameter word index out of range during "
                              "lowering");
      } else {
        return kgpuError(M, "unsupported kernel parameter type during "
                            "lowering");
      }
      replaceValueUses(M, Arg, Replacement);
    }

    F->replaceAllUsesWith(NewF);
    F->eraseFromParent();
    NewF->setName(OrigName);
    Changed = true;
  }
  return Changed;
}

bool isValidModuleGlobal(const GlobalVariable *GV) {
  if (!GV || GV->isDeclaration())
    return false;
  unsigned AS = GV->getAddressSpace();
  if (AS != 1 && AS != 4)
    return false;
  StringRef Name = GV->getName();
  if (Name.empty() || Name.starts_with("llvm."))
    return false;
  if (GV->getSection() == "llvm.metadata")
    return false;
  if (Name == "threadIdx")
    return false;
  return true;
}

bool getMetadataU64(Metadata *MD, uint64_t &Out) {
  auto *CAM = dyn_cast<ConstantAsMetadata>(MD);
  if (!CAM)
    return false;
  auto *CI = dyn_cast<ConstantInt>(CAM->getValue());
  if (!CI)
    return false;
  Out = CI->getZExtValue();
  return true;
}

uint64_t getModuleGlobalAlignment(const GlobalVariable *GV,
                                  const DataLayout &DL) {
  if (GV->getAlign())
    return GV->getAlign()->value();
  uint64_t A = DL.getABITypeAlign(GV->getValueType()).value();
  return A == 0 ? 1 : A;
}

bool readGlobalOffsetMetadata(
    Module &M, DenseMap<const GlobalVariable *, uint64_t> &Offsets) {
  NamedMDNode *NM = M.getNamedMetadata("kgpu.global.offsets");
  if (!NM)
    return false;
  for (MDNode *N : NM->operands()) {
    if (!N || N->getNumOperands() != 2)
      continue;
    auto *Name = dyn_cast<MDString>(N->getOperand(0));
    uint64_t Off = 0;
    if (!Name || !getMetadataU64(N->getOperand(1), Off))
      continue;
    if (GlobalVariable *GV = M.getGlobalVariable(Name->getString(), true))
      if (isValidModuleGlobal(GV))
        Offsets[GV] = Off;
  }
  return !Offsets.empty();
}

void computeGlobalOffsets(Module &M,
                          DenseMap<const GlobalVariable *, uint64_t> &Offsets) {
  const DataLayout &DL = M.getDataLayout();
  SmallVector<GlobalVariable *, 16> GVs;
  for (GlobalVariable &GV : M.globals())
    if (isValidModuleGlobal(&GV))
      GVs.push_back(&GV);
  llvm::sort(GVs, [](const GlobalVariable *A, const GlobalVariable *B) {
    return A->getName() < B->getName();
  });
  uint64_t Cursor = 0;
  for (GlobalVariable *GV : GVs) {
    uint64_t Align = getModuleGlobalAlignment(GV, DL);
    Cursor = ((Cursor + Align - 1) / Align) * Align;
    Offsets[GV] = Cursor;
    Cursor += DL.getTypeAllocSize(GV->getValueType()).getFixedValue();
  }
}

bool analyzeModuleGlobalConstant(
    const DataLayout &DL, Constant *C,
    const DenseMap<const GlobalVariable *, uint64_t> &Offsets,
    GlobalVariable *&GV, uint64_t &Off, unsigned &AS, std::string &Err) {
  if (auto *G = dyn_cast<GlobalVariable>(C)) {
    StringRef Name = G->getName();
    if (G->isDeclaration()) {
      unsigned GAS = G->getAddressSpace();
      if ((GAS == 1 || GAS == 4) && !Name.starts_with("llvm.") &&
          Name != "threadIdx")
        Err = ("external module global '" + Name + "' has no definition")
                  .str();
      return false;
    }
    if (!isValidModuleGlobal(G))
      return false;
    auto It = Offsets.find(G);
    if (It == Offsets.end()) {
      Err = ("module global '" + Name + "' has no data layout offset").str();
      return false;
    }
    GV = G;
    Off = It->second;
    AS = G->getAddressSpace();
    return true;
  }
  auto *CE = dyn_cast<ConstantExpr>(C);
  if (!CE || !CE->getType()->isPointerTy())
    return false;
  unsigned Opc = CE->getOpcode();
  if (Opc == Instruction::AddrSpaceCast || Opc == Instruction::BitCast) {
    auto *OC = dyn_cast<Constant>(CE->getOperand(0));
    if (!OC || !OC->getType()->isPointerTy())
      return false;
    if (!analyzeModuleGlobalConstant(DL, OC, Offsets, GV, Off, AS, Err))
      return false;
    unsigned ResultAS = CE->getType()->getPointerAddressSpace();
    if (ResultAS == 0) {
      Err = ("generic address-space use of module global '" +
             GV->getName() + "' must be inferred before codegen")
                .str();
      return false;
    }
    if (ResultAS != AS) {
      Err = ("address-space cast of module global '" + GV->getName() +
             "' to AS" + Twine(ResultAS) + " is unsupported")
                .str();
      return false;
    }
    return true;
  }
  if (Opc == Instruction::GetElementPtr) {
    auto *GO = cast<GEPOperator>(CE);
    auto *Base = dyn_cast<Constant>(GO->getPointerOperand());
    if (!Base || !Base->getType()->isPointerTy())
      return false;
    if (!analyzeModuleGlobalConstant(DL, Base, Offsets, GV, Off, AS, Err))
      return false;
    APInt Delta(64, 0);
    if (!GO->accumulateConstantOffset(DL, Delta)) {
      Err = ("non-constant GEP offset on module global '" + GV->getName() +
             "' is unsupported")
                .str();
      return false;
    }
    Off += Delta.getZExtValue();
    return true;
  }
  return false;
}

bool runLowerModuleGlobals(Module &M) {
  DenseMap<const GlobalVariable *, uint64_t> Offsets;
  bool UseMetadata = readGlobalOffsetMetadata(M, Offsets);
  if (UseMetadata) {
    bool Complete = true;
    for (GlobalVariable &GV : M.globals())
      if (isValidModuleGlobal(&GV) && !Offsets.count(&GV))
        Complete = false;
    if (!Complete) {
      Offsets.clear();
      computeGlobalOffsets(M, Offsets);
    }
  } else {
    computeGlobalOffsets(M, Offsets);
  }
  if (Offsets.empty())
    return false;

  struct PendingUse {
    Instruction *I = nullptr;
    unsigned OpIdx = 0;
    uint64_t Off = 0;
    unsigned AS = 0;
  };
  bool Changed = false;
  Function *ParamLoadFn = nullptr;
  for (Function &F : M) {
    if (F.isDeclaration() || !F.hasFnAttribute("kgpu-kernel"))
      continue;
    SmallVector<PendingUse, 8> Uses;
    for (Instruction &I : instructions(F)) {
      for (unsigned Op = 0; Op < I.getNumOperands(); ++Op) {
        Value *V = I.getOperand(Op);
        if (!V->getType()->isPointerTy())
          continue;
        auto *C = dyn_cast<Constant>(V);
        if (!C)
          continue;
        GlobalVariable *GV = nullptr;
        uint64_t Off = 0;
        unsigned AS = 0;
        std::string Err;
        if (!analyzeModuleGlobalConstant(M.getDataLayout(), C, Offsets, GV,
                                         Off, AS, Err)) {
          if (!Err.empty())
            return kgpuError(M, I, Err);
          continue;
        }
        Uses.push_back({&I, Op, Off, AS});
      }
    }
    if (Uses.empty())
      continue;

    unsigned ParamWords = 0;
    Attribute PW = F.getFnAttribute("kgpu.param.words");
    if (!PW.isValid() || !PW.isStringAttribute() ||
        PW.getValueAsString().getAsInteger(10, ParamWords))
      return kgpuError(M, "kernel '" + F.getName() +
                              "' is missing kgpu.param.words before module "
                              "global lowering");
    if (ParamWords >= KGPUMaxParamWords)
      return kgpuError(M, "kernel '" + F.getName() +
                              "' has no room for the hidden module_base "
                              "parameter word");
    unsigned CIdx = paramCIdx(ParamWords);
    if (CIdx > KGPUMaxWindowWord)
      return kgpuError(M, "hidden module_base constant window index c[" +
                              Twine(CIdx) + "] is out of range");

    if (!ParamLoadFn)
      ParamLoadFn =
          Intrinsic::getOrInsertDeclaration(&M, Intrinsic::kgpu_param_load_i32);
    BasicBlock &Entry = F.getEntryBlock();
    IRBuilder<> B(&*Entry.getFirstInsertionPt());
    CallInst *BaseWord = B.CreateCall(ParamLoadFn, {B.getInt32(CIdx)},
                                      "kgpu.module.base.word");
    DenseMap<unsigned, Value *> BasePtrs;
    std::map<std::pair<unsigned, uint64_t>, Value *> GepCache;
    SmallVector<Value *, 8> Replacements;
    for (const PendingUse &U : Uses) {
      auto BIt = BasePtrs.find(U.AS);
      Value *Base = nullptr;
      if (BIt == BasePtrs.end()) {
        Base = B.CreateIntToPtr(BaseWord,
                                PointerType::get(M.getContext(), U.AS),
                                "kgpu.module.base");
        BasePtrs[U.AS] = Base;
      } else {
        Base = BIt->second;
      }
      Value *Ptr = Base;
      if (U.Off != 0) {
        if (U.Off > 0xFFFFFFFFull)
          return kgpuError(M, "module global offset exceeds 32-bit address space");
        auto Key = std::make_pair(U.AS, U.Off);
        auto GIt = GepCache.find(Key);
        if (GIt != GepCache.end()) {
          Ptr = GIt->second;
        } else {
          Ptr = B.CreateGEP(B.getInt8Ty(), Base,
                            {B.getInt32(static_cast<uint32_t>(U.Off))},
                            "kgpu.global.ptr");
          GepCache[Key] = Ptr;
        }
      }
      Replacements.push_back(Ptr);
    }
    for (size_t I = 0, E = Uses.size(); I != E; ++I)
      Uses[I].I->setOperand(Uses[I].OpIdx, Replacements[I]);
    F.addFnAttr("kgpu.uses.module.base", "1");
    Changed = true;
  }
  return Changed;
}

bool runVerifyIR(Module &M) {
  std::string Reason;
  if (!validateModuleTarget(M, Reason))
    return kgpuError(M, StringRef(Reason));
  if (!validatePointerTypes(M, Reason))
    return kgpuError(M, StringRef(Reason));
  SmallVector<KGPUKernelInfo, 4> Kernels;
  if (!validateKernelMetadata(M, Kernels, /*RequireLowered=*/true))
    return false;

  if (!validateParamLoads(M, Kernels))
    return false;
  DenseSet<Function *> KernelSet;
  for (KGPUKernelInfo &KI : Kernels)
    KernelSet.insert(KI.F);

  for (Function &F : M) {
    bool InKernel = KernelSet.count(&F) != 0;
    if (F.getName().starts_with("llvm.nvvm.") ||
        F.getName().starts_with("__nv_"))
      return kgpuError(M, "forbidden NVIDIA symbol '" + F.getName() + "'");
    if (F.getCallingConv() == CallingConv::PTX_Kernel ||
        F.getCallingConv() == CallingConv::PTX_Device)
      return kgpuError(M, "function '" + F.getName() +
                              "' uses a forbidden PTX calling convention");
    if (F.isVarArg())
      return kgpuError(M, "variadic function '" + F.getName() +
                              "' is not supported in KGPU IR");
    if (F.hasPersonalityFn())
      return kgpuError(M, "personality functions are not supported in KGPU "
                          "IR");
    if (InKernel) {
      if (!F.hasFnAttribute("kgpu-kernel"))
        return kgpuError(M, "KGPU kernel '" + F.getName() +
                                "' is missing kgpu-kernel attribute");
      if (F.getCallingConv() != CallingConv::C)
        return kgpuError(M, "KGPU kernel '" + F.getName() +
                                "' must use C calling convention");
      if (!F.getReturnType()->isVoidTy() || F.isVarArg() ||
          !F.hasExternalLinkage())
        return kgpuError(M, "KGPU kernel '" + F.getName() +
                                "' has an unsupported entry signature");
    }
    if (!checkFunctionCallable(M, F, InKernel,
                               /*RequireResolvedInKernel=*/true,
                               /*RejectExternalCalls=*/true))
      return false;
    for (Instruction &I : instructions(F)) {
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        Function *Callee = CB->getCalledFunction();
        if (!Callee || !Callee->isIntrinsic())
          continue;
        if (Callee->getIntrinsicID() == Intrinsic::kgpu_param_load_i32 &&
            !InKernel)
          return kgpuError(M, I, "llvm.kgpu.param.load.i32 is only allowed in "
                                 "KGPU kernel entries");
      }
      auto CheckFinalAS = [&](Value *Ptr, StringRef What) -> bool {
        if (!Ptr || !Ptr->getType()->isPointerTy())
          return true;
        unsigned AS = Ptr->getType()->getPointerAddressSpace();
        if (AS != 1 && AS != 3 && AS != 4 && AS != 5)
          return kgpuError(M, I, "final KGPU IR still has " + What +
                                     " pointer in generic AS0 or unsupported "
                                     "address space AS" +
                                     Twine(AS));
        return true;
      };
      if (auto *LI = dyn_cast<LoadInst>(&I)) {
        if (!CheckFinalAS(LI->getPointerOperand(), "load"))
          return false;
      } else if (auto *SI = dyn_cast<StoreInst>(&I)) {
        if (!CheckFinalAS(SI->getPointerOperand(), "store"))
          return false;
      } else if (auto *RMW = dyn_cast<AtomicRMWInst>(&I)) {
        if (!CheckFinalAS(RMW->getPointerOperand(), "atomicrmw"))
          return false;
      } else if (auto *CX = dyn_cast<AtomicCmpXchgInst>(&I)) {
        if (!CheckFinalAS(CX->getPointerOperand(), "cmpxchg"))
          return false;
      } else if (auto *MI = dyn_cast<MemIntrinsic>(&I)) {
        if (!CheckFinalAS(MI->getRawDest(), "memory intrinsic"))
          return false;
        if (auto *MTI = dyn_cast<MemTransferInst>(MI))
          if (!CheckFinalAS(MTI->getRawSource(), "memory intrinsic"))
            return false;
      } else if (auto *AI = dyn_cast<AllocaInst>(&I)) {
        if (AI->getAddressSpace() != 5)
          return kgpuError(M, I, "local alloca must be in private address "
                                 "space AS5");
      }
    }
  }

  if (GlobalVariable *Used = M.getGlobalVariable("llvm.used")) {
    if (Constant *Init = Used->getInitializer()) {
      SmallPtrSet<Function *, 8> UsedFns;
      std::function<void(Constant *)> Collect = [&](Constant *C) {
        if (auto *F = dyn_cast<Function>(C)) {
          UsedFns.insert(F);
          return;
        }
        if (auto *CA = dyn_cast<ConstantArray>(C))
          for (Use &Op : CA->operands())
            Collect(cast<Constant>(Op.get()));
        else if (auto *CE = dyn_cast<ConstantExpr>(C))
          for (Use &Op : CE->operands())
            Collect(cast<Constant>(Op.get()));
      };
      Collect(Init);
      for (KGPUKernelInfo &KI : Kernels) {
        if (!UsedFns.count(KI.F))
          return kgpuError(M, "KGPU kernel '" + KI.F->getName() +
                                  "' is missing from @llvm.used");
      }
    }
  }

  std::string VerifyMsg;
  raw_string_ostream OS(VerifyMsg);
  if (verifyModule(M, &OS)) {
    OS.flush();
    return kgpuError(M, "KGPU IR verification failed: " + VerifyMsg);
  }
  return true;
}

} // end anonymous namespace

namespace llvm {

PreservedAnalyses KGPUVerifyInputPass::run(Module &M,
                                           ModuleAnalysisManager &) {
  if (!runVerifyInput(M))
    return PreservedAnalyses::all();
  return PreservedAnalyses::all();
}

PreservedAnalyses KGPUPrepareDeviceLibPass::run(Module &M,
                                                ModuleAnalysisManager &) {
  bool Changed = runPrepareDeviceLib(M);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses KGPUProtectFPPass::run(Module &M,
                                         ModuleAnalysisManager &) {
  bool Changed = runProtectFP(M);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses KGPUInferAddressSpacesPass::run(Module &M,
                                                  ModuleAnalysisManager &) {
  bool Changed = inferAddressSpacesCore(M);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

static bool normalizeAllocaBitcastAccesses(Module &M) {
  bool Changed = false;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    SmallVector<AllocaInst *, 16> Allocas;
    for (Instruction &I : instructions(F))
      if (auto *AI = dyn_cast<AllocaInst>(&I))
        Allocas.push_back(AI);
    for (AllocaInst *AI : Allocas) {
      Type *AT = AI->getAllocatedType();
      if (!AT->isSized())
        continue;
      unsigned Bits = M.getDataLayout().getTypeStoreSize(AT) * 8;
      SmallVector<LoadInst *, 8> BadLoads;
      SmallVector<StoreInst *, 8> BadStores;
      for (User *U : AI->users()) {
        if (auto *LI = dyn_cast<LoadInst>(U)) {
          if (LI->getType() != AT &&
              M.getDataLayout().getTypeStoreSize(LI->getType()) * 8 == Bits)
            BadLoads.push_back(LI);
        } else if (auto *SI = dyn_cast<StoreInst>(U)) {
          if (SI->getPointerOperand() == AI && SI->getValueOperand()->getType() != AT &&
              M.getDataLayout().getTypeStoreSize(SI->getValueOperand()->getType()) * 8 == Bits)
            BadStores.push_back(SI);
        }
      }
      for (LoadInst *LI : BadLoads) {
        IRBuilder<> B(LI);
        LoadInst *NewL = B.CreateAlignedLoad(AT, AI, LI->getAlign(), LI->isVolatile());
        NewL->copyMetadata(*LI);
        Value *Cast = B.CreateBitCast(NewL, LI->getType());
        LI->replaceAllUsesWith(Cast);
        LI->eraseFromParent();
        Changed = true;
      }
      for (StoreInst *SI : BadStores) {
        IRBuilder<> B(SI);
        Value *Cast = B.CreateBitCast(SI->getValueOperand(), AT);
        StoreInst *NewS = B.CreateAlignedStore(Cast, AI, SI->getAlign(), SI->isVolatile());
        NewS->copyMetadata(*SI);
        SI->eraseFromParent();
        Changed = true;
      }
    }
  }
  return Changed;
}

static bool runLowerAtomicsAndFences(Module &M) {
  LLVMContext &Ctx = M.getContext();
  bool Normalized = normalizeAllocaBitcastAccesses(M);
  SyncScope::ID AgentID = Ctx.getOrInsertSyncScopeID("agent");
  SyncScope::ID WorkgroupID = Ctx.getOrInsertSyncScopeID("workgroup");
  Function *MembarGPU =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::kgpu_membar_gpu);
  Function *MembarCTA =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::kgpu_membar_cta);
  bool Changed = Normalized;

  auto Fail = [&](Twine Msg) {
    report_fatal_error("KGPU: " + Msg, false);
    return false;
  };

  auto ScopeName = [&](SyncScope::ID ID) -> std::string {
    if (ID == SyncScope::System)
      return "system";
    if (auto Name = Ctx.getSyncScopeName(ID))
      return Name->str();
    return "unknown";
  };
  auto IsSystemScope = [&](SyncScope::ID ID) -> bool {
    return ID == SyncScope::System || ScopeName(ID) == "system";
  };

  auto CheckCachePolicy = [&](Instruction &I, bool IsLoad, unsigned AS) {
    MDNode *MD = I.getMetadata("kgpu.cache");
    std::string Policy;
    if (MD) {
      if (MD->getNumOperands() != 1 || !isa<MDString>(MD->getOperand(0))) {
        Fail("malformed !kgpu.cache metadata");
        return;
      }
      Policy = cast<MDString>(MD->getOperand(0))->getString().str();
      if (Policy != "cg" && Policy != "wt") {
        Fail("unsupported kgpu.cache policy '" + Twine(Policy) + "'");
        return;
      }
      if (AS != 1) {
        Fail("kgpu.cache policy is only supported on global AS1 memory");
        return;
      }
      if (IsLoad && Policy != "cg") {
        Fail("unsupported cache policy 'wt' on load");
        return;
      }
      if (!IsLoad && Policy != "wt") {
        Fail("unsupported cache policy 'cg' on store");
        return;
      }
    }
    (void)I;
  };

  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    for (BasicBlock &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        Instruction &I = *It++;
        if (isa<AtomicCmpXchgInst>(&I))
          return Fail("cmpxchg is not supported in function '" + F.getName() +
                      "'");
        if (auto *LI = dyn_cast<LoadInst>(&I)) {
          if (LI->isAtomic())
            return Fail("atomic load is not supported in function '" +
                        F.getName() + "'; use atomicrmw or fence");
          CheckCachePolicy(*LI, /*IsLoad=*/true, LI->getPointerAddressSpace());
          if (LI->isVolatile() && LI->getPointerAddressSpace() != 1 &&
              LI->getPointerAddressSpace() != 3)
            return Fail("volatile load address space is not supported in "
                        "function '" + F.getName() + "'");
          continue;
        }
        if (auto *SI = dyn_cast<StoreInst>(&I)) {
          if (SI->isAtomic())
            return Fail("atomic store is not supported in function '" +
                        F.getName() + "'; use atomicrmw or fence");
          CheckCachePolicy(*SI, /*IsLoad=*/false, SI->getPointerAddressSpace());
          if (SI->isVolatile() && SI->getPointerAddressSpace() != 1 &&
              SI->getPointerAddressSpace() != 3)
            return Fail("volatile store address space is not supported in "
                        "function '" + F.getName() + "'");
          continue;
        }
        if (auto *Fence = dyn_cast<FenceInst>(&I)) {
          SyncScope::ID SSID = Fence->getSyncScopeID();
          if (IsSystemScope(SSID))
            return Fail("system-scope fence is not supported in function '" +
                        F.getName() + "'");
          if (SSID != AgentID && SSID != WorkgroupID)
            return Fail("unsupported fence scope '" + Twine(ScopeName(SSID)) +
                        "' in function '" + F.getName() + "'");
          AtomicOrdering Ord = Fence->getOrdering();
          if (Ord == AtomicOrdering::SequentiallyConsistent)
            return Fail("seq_cst fence is not supported in function '" +
                        F.getName() + "'");
          if (Ord != AtomicOrdering::Acquire &&
              Ord != AtomicOrdering::Release &&
              Ord != AtomicOrdering::AcquireRelease)
            return Fail("unsupported fence ordering in function '" +
                        F.getName() + "'");
          Function *Membar = SSID == AgentID ? MembarGPU : MembarCTA;
          IRBuilder<> FB(Fence);
          FB.CreateCall(Membar);
          Fence->eraseFromParent();
          Changed = true;
          continue;
        }
        auto *RMW = dyn_cast<AtomicRMWInst>(&I);
        if (!RMW)
          continue;
        if (RMW->isVolatile())
          return Fail("volatile atomicrmw is not supported in function '" +
                      F.getName() + "'");
        unsigned AS = RMW->getPointerAddressSpace();
        if (AS == 3)
          return Fail("shared-memory atomicrmw is not supported in function '" +
                      F.getName() + "'");
        if (AS != 1)
          return Fail("atomicrmw requires global AS1 memory in function '" +
                      F.getName() + "'");
        if (RMW->getAlign().value() < 4)
          return Fail("atomicrmw requires 4-byte alignment in function '" +
                      F.getName() + "'");
        SyncScope::ID SSID = RMW->getSyncScopeID();
        if (IsSystemScope(SSID))
          return Fail("system-scope atomicrmw is not supported in function '" +
                      F.getName() + "'");
        if (SSID != AgentID)
          return Fail("unsupported atomicrmw scope '" + Twine(ScopeName(SSID)) +
                      "' in function '" + F.getName() + "'");
        AtomicOrdering Ord = RMW->getOrdering();
        if (Ord == AtomicOrdering::SequentiallyConsistent)
          return Fail("seq_cst atomicrmw is not supported in function '" +
                      F.getName() + "'");
        if (Ord != AtomicOrdering::Monotonic &&
            Ord != AtomicOrdering::Acquire &&
            Ord != AtomicOrdering::Release &&
            Ord != AtomicOrdering::AcquireRelease)
          return Fail("unsupported atomicrmw ordering in function '" +
                      F.getName() + "'");
        Type *Ty = RMW->getValOperand()->getType();
        AtomicRMWInst::BinOp Op = RMW->getOperation();
        bool Ok = false;
        if (Ty->isIntegerTy(32))
          Ok = Op == AtomicRMWInst::Add || Op == AtomicRMWInst::Min ||
               Op == AtomicRMWInst::Max || Op == AtomicRMWInst::UMin ||
               Op == AtomicRMWInst::UMax || Op == AtomicRMWInst::Xchg;
        else if (Ty->isFloatTy())
          Ok = Op == AtomicRMWInst::FAdd || Op == AtomicRMWInst::Xchg;
        if (!Ok)
          return Fail("unsupported atomicrmw operation '" +
                      Twine(AtomicRMWInst::getOperationName(Op)) + "' in "
                      "function '" + F.getName() + "'");
        bool NeedBefore = Ord == AtomicOrdering::Release ||
                          Ord == AtomicOrdering::AcquireRelease;
        bool NeedAfter = Ord == AtomicOrdering::Acquire ||
                         Ord == AtomicOrdering::AcquireRelease;
        if (NeedBefore) {
          IRBuilder<> B(RMW);
          B.CreateCall(MembarGPU);
          Changed = true;
        }
        if (NeedAfter) {
          IRBuilder<> B(RMW->getNextNode());
          B.CreateCall(MembarGPU);
          Changed = true;
        }
        if (Ord != AtomicOrdering::Monotonic) {
          RMW->setOrdering(AtomicOrdering::Monotonic);
          Changed = true;
        }
      }
    }
  }
  return Changed;
}

PreservedAnalyses KGPULowerAtomicsAndFencesPass::run(Module &M,
                                                     ModuleAnalysisManager &) {
  bool Changed = runLowerAtomicsAndFences(M);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

static bool verifyAsyncProtocol(Module &M) {
  for (Function &F : M) {
    if (!F.hasFnAttribute("kgpu-kernel") || F.isDeclaration())
      continue;
    DenseSet<uint64_t> Inited;
    struct Pending {
      uint64_t Mbar;
      uint64_t Base;
      uint64_t Span;
      bool Write;
    };
    SmallVector<Pending, 8> PendingOps;
    bool UnsyncedUMMA = false;
    // UMMA completion notifications also prove that the shared-memory regions
    // read by that UMMA are free. Pre-scan the notified regions so a producer
    // waiting on an empty mbarrier can release matching TMA transfers.
    DenseMap<uint64_t, SmallVector<std::pair<uint64_t, uint64_t>, 8>>
        ReleasedRegions;
    for (Instruction &I : instructions(F)) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB || CB->getIntrinsicID() != Intrinsic::kgpu_umma)
        continue;
      auto *RowA = dyn_cast<ConstantInt>(CB->getArgOperand(1));
      auto *RowB = dyn_cast<ConstantInt>(CB->getArgOperand(2));
      auto *Mbar = dyn_cast<ConstantInt>(CB->getArgOperand(3));
      auto *Flags = dyn_cast<ConstantInt>(CB->getArgOperand(4));
      if (!RowA || !RowB || !Mbar || !Flags)
        continue;
      uint64_t FV = Flags->getZExtValue();
      uint64_t MB = Mbar->getZExtValue();
      if (!(FV & 1u) || MB > 7)
        continue;
      uint64_t Span = (FV & 4u) ? 32u : 64u;  // in 32-byte units
      ReleasedRegions[MB].push_back({RowA->getZExtValue() * 2u, Span});
      ReleasedRegions[MB].push_back({RowB->getZExtValue() * 2u, Span});
    }
    for (Instruction &I : instructions(F)) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB)
        continue;
      auto GetConst = [&](unsigned N) -> const ConstantInt * {
        return dyn_cast<ConstantInt>(CB->getArgOperand(N));
      };
      switch (CB->getIntrinsicID()) {
      default:
        continue;
      case Intrinsic::kgpu_mbar_init: {
        const ConstantInt *Id = GetConst(0);
        const ConstantInt *Cnt = GetConst(1);
        if (!Id || !Cnt)
          return kgpuError(M, I, "KGPU MBAR.INIT requires constant id/count");
        uint64_t ID = Id->getZExtValue();
        if (ID > 7)
          return kgpuError(M, I, "KGPU MBAR.INIT id out of range");
        if (Cnt->getZExtValue() == 0 || Cnt->getZExtValue() > 511)
          return kgpuError(M, I, "KGPU MBAR.INIT count out of range");
        if (!Inited.insert(ID).second)
          return kgpuError(M, I, "KGPU duplicate MBAR.INIT for barrier " +
                                     Twine(ID) + " in kernel '" + F.getName() +
                                     "'");
        break;
      }
      case Intrinsic::kgpu_mbar_arrive: {
        const ConstantInt *Id = GetConst(0);
        if (!Id || Id->getZExtValue() > 7 ||
            !Inited.count(Id->getZExtValue()))
          return kgpuError(M, I, "KGPU MBAR.ARRIVE references uninitialized "
                                 "barrier in kernel '" + F.getName() + "'");
        break;
      }
      case Intrinsic::kgpu_mbar_wait: {
        const ConstantInt *Id = GetConst(0);
        if (!Id || Id->getZExtValue() > 7 ||
            !Inited.count(Id->getZExtValue()))
          return kgpuError(M, I, "KGPU MBAR.WAIT references uninitialized "
                                 "barrier in kernel '" + F.getName() + "'");
        uint64_t ID = Id->getZExtValue();
        auto RegionIt = ReleasedRegions.find(ID);
        PendingOps.erase(
            std::remove_if(PendingOps.begin(), PendingOps.end(),
                           [&](const Pending &P) {
                             if (P.Mbar == ID || P.Mbar == UINT64_MAX)
                               return true;
                             if (P.Span == 0 ||
                                 RegionIt == ReleasedRegions.end())
                               return false;
                             for (const auto &R : RegionIt->second)
                               if (!(P.Base + P.Span <= R.first ||
                                     R.first + R.second <= P.Base))
                                 return true;
                             return false;
                           }),
            PendingOps.end());
        UnsyncedUMMA = false;
        break;
      }
      case Intrinsic::kgpu_tma_load:
      case Intrinsic::kgpu_tma_store: {
        bool IsLoad = CB->getIntrinsicID() == Intrinsic::kgpu_tma_load;
        const ConstantInt *Base = GetConst(0);
        const ConstantInt *Box = GetConst(3);
        if (!Base || !Box)
          return kgpuError(M, I, "KGPU UTMA requires constant smemBase and "
                                 "box descriptor in kernel '" +
                                     F.getName() + "'");
        uint64_t BV = Base->getZExtValue();
        uint32_t BoxV = static_cast<uint32_t>(Box->getZExtValue());
        uint64_t Mbar = (BoxV >> 29) & 7u;
        uint64_t Valid = (BoxV >> 20) & 0x1ffu;
        uint64_t Rows = ((BoxV >> 12) & 0xffu) + 1u;
        uint64_t Chunks = ((BoxV >> 6) & 0x3fu) + 1u;
        bool Pack = (BoxV >> 1) & 1u;
        bool Notify = BoxV & 1u;
        if (BV > 2047)
          return kgpuError(M, I, "KGPU UTMA smemBase out of range");
        if (Valid > Rows)
          return kgpuError(M, I, "KGPU UTMA validRows exceeds numRows in "
                                 "kernel '" + F.getName() + "'");
        if (Pack && Rows > 64)
          return kgpuError(M, I, "KGPU packed UTMA descriptor allows at most "
                                 "64 rows");
        uint64_t BaseHalf = BV * 2;
        uint64_t Span = Pack ? Chunks * 64 : Rows * Chunks;
        if (BaseHalf + Span > 4096)
          return kgpuError(M, I, "KGPU UTMA descriptor accesses shared memory "
                                 "beyond 128KB in kernel '" +
                                     F.getName() + "'");
        if (!Inited.count(Mbar))
          return kgpuError(M, I, "KGPU UTMA references uninitialized MBAR in "
                                 "kernel '" + F.getName() + "'");
        for (const Pending &P : PendingOps) {
          bool Overlap = !(BaseHalf + Span <= P.Base ||
                           P.Base + P.Span <= BaseHalf);
          if (Overlap && P.Span != 0)
            return kgpuError(M, I, "KGPU UTMA reuses shared memory before "
                                   "waiting for the previous transfer in "
                                   "kernel '" +
                                       F.getName() + "'");
        }
        PendingOps.push_back(
            Pending{(!IsLoad && !Notify) ? UINT64_MAX : Mbar, BaseHalf, Span,
                    IsLoad});
        break;
      }
      case Intrinsic::kgpu_umma: {
        const ConstantInt *Tmem = GetConst(0);
        const ConstantInt *RowA = GetConst(1);
        const ConstantInt *RowB = GetConst(2);
        const ConstantInt *Mbar = GetConst(3);
        const ConstantInt *Flags = GetConst(4);
        if (!Tmem || !RowA || !RowB || !Mbar || !Flags)
          return kgpuError(M, I, "KGPU UMMA requires constant operands in "
                                 "kernel '" + F.getName() + "'");
        bool IsInt8 = (Flags->getZExtValue() & 4u) != 0;
        uint64_t Rows = IsInt8 ? 32u : 64u;
        if (RowA->getZExtValue() + Rows > 2048 ||
            RowB->getZExtValue() + Rows > 2048)
          return kgpuError(M, I, "KGPU UMMA operand rows exceed shared memory "
                                 "in kernel '" + F.getName() + "'");
        UnsyncedUMMA = true;
        if (Flags->getZExtValue() & 1u) {
          uint64_t MB = Mbar->getZExtValue();
          if (MB > 7 || !Inited.count(MB))
            return kgpuError(M, I, "KGPU UMMA notification references "
                                   "uninitialized MBAR in kernel '" +
                                       F.getName() + "'");
          PendingOps.push_back(Pending{MB, 0, 0, false});
        }
        break;
      }
      case Intrinsic::kgpu_tmem_load32:
      case Intrinsic::kgpu_tmem_load128: {
        if (UnsyncedUMMA)
          return kgpuError(M, I, "KGPU TMEM read before UMMA completion wait "
                                 "in kernel '" + F.getName() + "'");
        break;
      }
      }
    }
    if (UnsyncedUMMA)
      return kgpuError(M, "KGPU UMMA result is never awaited in kernel '" +
                              F.getName() + "'");
    bool HasUnwaited = false;
    for (const Pending &P : PendingOps)
      if (P.Mbar != UINT64_MAX)
        HasUnwaited = true;
    if (HasUnwaited)
      return kgpuError(M, "KGPU asynchronous operation is never awaited in "
                          "kernel '" + F.getName() + "'");
  }
  return true;
}

PreservedAnalyses KGPULowerKernelArgsPass::run(Module &M,
                                               ModuleAnalysisManager &) {
  if (!verifyAsyncProtocol(M))
    return PreservedAnalyses::all();
  bool Changed = lowerBlockShape(M);
  Changed |= runLowerKernelArgs(M);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses KGPUVerifyIRPass::run(Module &M, ModuleAnalysisManager &) {
  if (!runVerifyIR(M))
    return PreservedAnalyses::all();
  return PreservedAnalyses::all();
}

namespace {

// Conservative warp-uniformity lattice used by the mandatory SIMT passes.
// This mirrors the selector's uniformity proof: parameters, grid/block
// geometry and blockIdx are warp-uniform; threadIdx / dynamic loads are
// varying. PHIs are uniform only when every incoming value is uniform.
bool isWarpUniformValue(const Value *V,
                        SmallPtrSetImpl<const Value *> &Vis) {
  if (isa<Constant>(V) || isa<Argument>(V))
    return true;
  if (const auto *Phi = dyn_cast<PHINode>(V)) {
    if (Vis.contains(Phi))
      return true;
    Vis.insert(Phi);
    bool Ok = true;
    for (const Value *In : Phi->incoming_values()) {
      if (!isWarpUniformValue(In, Vis)) {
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
      // threadIdx and any dynamic/unrecognized intrinsic are varying.
      return false;
    }
    return false;
  }
  if (const auto *BO = dyn_cast<BinaryOperator>(V))
    return isWarpUniformValue(BO->getOperand(0), Vis) &&
           isWarpUniformValue(BO->getOperand(1), Vis);
  if (const auto *Cmp = dyn_cast<ICmpInst>(V))
    return isWarpUniformValue(Cmp->getOperand(0), Vis) &&
           isWarpUniformValue(Cmp->getOperand(1), Vis);
  if (const auto *Cast = dyn_cast<CastInst>(V))
    return isWarpUniformValue(Cast->getOperand(0), Vis);
  if (const auto *Sel = dyn_cast<SelectInst>(V))
    return isWarpUniformValue(Sel->getCondition(), Vis) &&
           isWarpUniformValue(Sel->getTrueValue(), Vis) &&
           isWarpUniformValue(Sel->getFalseValue(), Vis);
  if (const auto *GEP = dyn_cast<GetElementPtrInst>(V)) {
    for (const Use &Op : GEP->operands())
      if (!isWarpUniformValue(Op.get(), Vis))
        return false;
    return true;
  }
  if (const auto *LI = dyn_cast<LoadInst>(V)) {
    (void)LI;
    return false;
  }
  return false;
}

bool computeUniformCFG(Function &F, unsigned &UniformBranches,
                       unsigned &DivergentBranches) {
  UniformBranches = 0;
  DivergentBranches = 0;
  for (BasicBlock &BB : F) {
    Instruction *T = BB.getTerminator();
    if (!T)
      continue;
    if (auto *BI = dyn_cast<BranchInst>(T)) {
      if (!BI->isConditional())
        continue;
      SmallPtrSet<const Value *, 16> Vis;
      if (isWarpUniformValue(BI->getCondition(), Vis))
        ++UniformBranches;
      else
        ++DivergentBranches;
    }
  }
  return DivergentBranches == 0;
}

// A reducible CFG has at most one entry node into every nontrivial SCC.
bool hasIrreducibleMultiEntrySCC(Function &F) {
  if (F.isDeclaration())
    return false;
  BasicBlock *Entry = &F.getEntryBlock();
  SmallVector<BasicBlock *, 32> Reach;
  SmallPtrSet<BasicBlock *, 32> Seen;
  std::function<void(BasicBlock *)> Dfs = [&](BasicBlock *B) {
    if (!Seen.insert(B).second)
      return;
    Reach.push_back(B);
    for (BasicBlock *S : successors(B))
      Dfs(S);
  };
  Dfs(Entry);
  DenseMap<BasicBlock *, int> Idx;
  for (unsigned i = 0; i < Reach.size(); ++i)
    Idx[Reach[i]] = static_cast<int>(i);

  SmallVector<int> Index(Reach.size(), -1), Low(Reach.size(), 0);
  SmallVector<bool> OnStack(Reach.size(), false);
  SmallVector<int> Stack;
  int Next = 0;
  bool Irreducible = false;
  std::function<void(int)> Tarjan = [&](int V) {
    Index[V] = Low[V] = Next++;
    Stack.push_back(V);
    OnStack[V] = true;
    for (BasicBlock *S : successors(Reach[V])) {
      auto It = Idx.find(S);
      if (It == Idx.end())
        continue;
      int W = It->second;
      if (Index[W] < 0) {
        Tarjan(W);
        Low[V] = std::min(Low[V], Low[W]);
      } else if (OnStack[W]) {
        Low[V] = std::min(Low[V], Index[W]);
      }
    }
    if (Low[V] != Index[V])
      return;
    SmallVector<int> Comp;
    while (true) {
      int W = Stack.back();
      Stack.pop_back();
      OnStack[W] = false;
      Comp.push_back(W);
      if (W == V)
        break;
    }
    if (Comp.size() <= 1)
      return;
    SmallPtrSet<BasicBlock *, 32> InComp;
    for (int C : Comp)
      InComp.insert(Reach[C]);
    SmallPtrSet<BasicBlock *, 32> Entries;
    for (int C : Comp) {
      BasicBlock *B = Reach[C];
      for (BasicBlock *P : predecessors(B)) {
        if (!Idx.count(P))
          continue;
        if (!InComp.count(P))
          Entries.insert(B);
      }
    }
    if (Entries.size() > 1)
      Irreducible = true;
  };
  for (unsigned V = 0; V < Reach.size() && !Irreducible; ++V)
    if (Index[V] < 0)
      Tarjan(static_cast<int>(V));
  return Irreducible;
}

bool isBarrierLikeCall(const CallBase *CB) {
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return false;
  StringRef N = Callee->getName();
  return N.contains("syncthreads") || N.contains("barrier") ||
         N.contains("threadfence") || N.contains("syncwarp");
}

void validateSIMTModule(Module &M) {
  if (computeKGPUStaticSharedBytes(M) == UINT64_MAX)
    report_fatal_error("KGPU: shared memory allocation exceeds the 128 KiB "
                       "limit in module '" + M.getName() + "'",
                       false);
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    if (hasIrreducibleMultiEntrySCC(F))
      report_fatal_error("KGPU: irreducible multi-entry CFG in function '" +
                             F.getName() +
                             "' is not supported by the SIMT pipeline",
                         false);
    unsigned UniformBranches = 0;
    unsigned DivergentBranches = 0;
    bool UniformCFG = computeUniformCFG(F, UniformBranches, DivergentBranches);
    DenseMap<const BasicBlock *, bool> BlockUniform;
    BlockUniform[&F.getEntryBlock()] = true;
    bool BChanged = true;
    while (BChanged) {
      BChanged = false;
      for (BasicBlock &BB : F) {
        if (&BB == &F.getEntryBlock() || BlockUniform.lookup(&BB))
          continue;
        bool AllUniform = true;
        bool HasPred = false;
        for (BasicBlock *Pred : predecessors(&BB)) {
          HasPred = true;
          if (!BlockUniform.lookup(Pred)) {
            AllUniform = false;
            break;
          }
          auto *BI = dyn_cast<BranchInst>(Pred->getTerminator());
          if (!BI) {
            AllUniform = false;
            break;
          }
          if (BI->isConditional()) {
            SmallPtrSet<const Value *, 16> Vis;
            if (!isWarpUniformValue(BI->getCondition(), Vis)) {
              AllUniform = false;
              break;
            }
          }
        }
        if (HasPred && AllUniform) {
          BlockUniform[&BB] = true;
          BChanged = true;
        }
      }
    }
    for (BasicBlock &BB : F) {
      Instruction *T = BB.getTerminator();
      if (!T)
        continue;
      if (isa<InvokeInst>(T) || isa<IndirectBrInst>(T) ||
          isa<ResumeInst>(T) || isa<CleanupReturnInst>(T) ||
          isa<CatchSwitchInst>(T) || isa<CatchReturnInst>(T) ||
          isa<UnreachableInst>(T))
        report_fatal_error("KGPU: unsupported control-flow terminator in "
                           "function '" +
                               F.getName() + "'",
                           false);
      if (isa<SwitchInst>(T))
        report_fatal_error("KGPU: switch must be lowered before "
                           "KGPUPrepareSIMT in function '" +
                               F.getName() + "'",
                           false);
    }
    for (Instruction &I : instructions(F)) {
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        Function *Callee = CB->getCalledFunction();
        StringRef N = Callee ? Callee->getName() : StringRef();
        if (isBarrierLikeCall(CB)) {
          if (!UniformCFG)
            report_fatal_error(
                "KGPU: unsafe synchronization call '" + N +
                    "' in divergent control flow of function '" + F.getName() +
                    "'",
                false);
          if (N != "llvm.kgpu.barrier")
            report_fatal_error(
                "KGPU: synchronization call '" + N +
                    "' is not supported in uniform control flow of function '" +
                    F.getName() + "'",
                false);
        }
        if (Callee && (N.starts_with("llvm.kgpu.vote.") ||
                       N.starts_with("llvm.kgpu.shfl") ||
                       N == "llvm.kgpu.syncwarp")) {
          if (N == "llvm.kgpu.syncwarp")
            report_fatal_error(
                "KGPU: __syncwarp is not supported in C09 (function '" +
                    F.getName() + "')",
                false);
          if (!UniformCFG && !BlockUniform.lookup(I.getParent()))
            report_fatal_error(
                "KGPU: warp intrinsic '" + N +
                    "' in divergent control flow of function '" + F.getName() +
                    "' is not supported",
                false);
          if (CB->arg_size() < 2)
            report_fatal_error("KGPU: malformed warp intrinsic in function '" +
                                   F.getName() + "'",
                               false);
          auto *MaskC = dyn_cast<ConstantInt>(CB->getArgOperand(0));
          if (!MaskC)
            report_fatal_error(
                "KGPU: non-constant warp mask in function '" + F.getName() +
                    "' is not supported",
                false);
          uint64_t Mask = MaskC->getZExtValue();
          bool AllOnes = (Mask == 0xFFFFFFFFULL);
          bool Contiguous = (Mask != 0) && ((Mask & (Mask + 1)) == 0);
          if (!Mask || (!AllOnes && !Contiguous))
            report_fatal_error(
                "KGPU: unsupported warp mask 0x" + Twine::utohexstr(Mask) +
                    " in function '" + F.getName() + "'",
                false);
          if (N.starts_with("llvm.kgpu.shfl")) {
            auto *WidthC = dyn_cast<ConstantInt>(CB->getArgOperand(3));
            auto *ModeC = dyn_cast<ConstantInt>(CB->getArgOperand(4));
            if (!WidthC || !ModeC)
              report_fatal_error(
                  "KGPU: non-constant shfl width or mode in function '" +
                      F.getName() + "' is not supported",
                  false);
            uint64_t Width = WidthC->getZExtValue();
            uint64_t Mode = ModeC->getZExtValue();
            if (Width < 2 || Width > 32 || (Width & (Width - 1)) || Mode > 3)
              report_fatal_error(
                  "KGPU: unsupported shfl width/mode in function '" +
                      F.getName() + "'",
                  false);
          }
        }
      }
    }
  }
}

} // end anonymous namespace

PreservedAnalyses KGPUUniformityAnalysisPass::run(Module &M,
                                                  ModuleAnalysisManager &) {
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    bool HasWarpOp = false;
    for (Instruction &I : instructions(F)) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB)
        continue;
      Function *Callee = CB->getCalledFunction();
      if (!Callee)
        continue;
      StringRef N = Callee->getName();
      if (N == "llvm.kgpu.barrier" || N.starts_with("llvm.kgpu.vote.") ||
          N.starts_with("llvm.kgpu.shfl")) {
        HasWarpOp = true;
        break;
      }
    }
    if (!HasWarpOp)
      continue;
    SmallVector<AllocaInst *, 16> Allocas;
    for (Instruction &I : F.getEntryBlock()) {
      if (auto *AI = dyn_cast<AllocaInst>(&I)) {
        if (isAllocaPromotable(AI))
          Allocas.push_back(AI);
      }
    }
    if (!Allocas.empty()) {
      DominatorTree DT(F);
      PromoteMemToReg(Allocas, DT);
    }
  }
  if (auto *MD = M.getNamedMetadata("kgpu.uniformity"))
    M.eraseNamedMetadata(MD);
  NamedMDNode *MD = M.getOrInsertNamedMetadata("kgpu.uniformity");
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    unsigned UB = 0, DB = 0;
    bool Uniform = computeUniformCFG(F, UB, DB);
    std::string S = (F.getName() + ":uniform=" + (Uniform ? "1" : "0") +
                     ":uniform_cond=" + std::to_string(UB) +
                     ":divergent_cond=" + std::to_string(DB))
                        .str();
    MD->addOperand(MDNode::get(M.getContext(),
                               {MDString::get(M.getContext(), S)}));
    F.addFnAttr("kgpu.uniformity", Uniform ? "warp-uniform" : "varying");
  }
  return PreservedAnalyses::none();
}

static ConstantInt *resolveTrivialConstOperand(Value *V, unsigned Depth = 0) {
  if (auto *C = dyn_cast<ConstantInt>(V))
    return C;
  if (Depth > 8)
    return nullptr;
  auto *LI = dyn_cast<LoadInst>(V);
  if (!LI)
    return nullptr;
  auto *AI = dyn_cast<AllocaInst>(LI->getPointerOperand());
  if (!AI)
    return nullptr;
  ConstantInt *Found = nullptr;
  for (User *U : AI->users()) {
    auto *SI = dyn_cast<StoreInst>(U);
    if (!SI || SI->getPointerOperand() != AI)
      continue;
    auto *C = resolveTrivialConstOperand(SI->getValueOperand(), Depth + 1);
    if (!C)
      return nullptr;
    if (Found && Found->getValue() != C->getValue())
      return nullptr;
    Found = C;
  }
  return Found;
}

PreservedAnalyses KGPUPrepareSIMTPass::run(Module &M, ModuleAnalysisManager &) {
  bool Changed = false;
  for (Function &F : M) {
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        auto *CB = dyn_cast<CallBase>(&I);
        if (!CB)
          continue;
        Function *Callee = CB->getCalledFunction();
        if (!Callee)
          continue;
        StringRef N = Callee->getName();
        if (!N.starts_with("llvm.kgpu.vote.") && !N.starts_with("llvm.kgpu.shfl"))
          continue;
        for (unsigned Idx : {0u, 3u, 4u}) {
          if (Idx >= CB->arg_size())
            continue;
          if (auto *C = resolveTrivialConstOperand(CB->getArgOperand(Idx))) {
            if (CB->getArgOperand(Idx) != C) {
              CB->setArgOperand(Idx, C);
              Changed = true;
            }
          }
        }
      }
    }
  }
  validateSIMTModule(M);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses KGPULowerModuleGlobalsPass::run(Module &M,
                                                  ModuleAnalysisManager &) {
  bool Changed = runLowerModuleGlobals(M);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses KGPULowerDivergencePass::run(Module &M,
                                               ModuleAnalysisManager &) {
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    unsigned UB = 0, DB = 0;
    bool Uniform = computeUniformCFG(F, UB, DB);
    F.addFnAttr("kgpu.divergence",
                Uniform ? "uniform-branch" : "per-lane-state-machine");
  }
  return PreservedAnalyses::all();
}


namespace {

template <typename PassT>
class KGPULegacyModulePass : public ModulePass {
  StringRef Name;

public:
  KGPULegacyModulePass(char &ID, StringRef Name)
      : ModulePass(ID), Name(Name) {}
  StringRef getPassName() const override { return Name; }
  bool runOnModule(Module &M) override;
};

template <>
bool KGPULegacyModulePass<KGPUVerifyInputPass>::runOnModule(Module &M) {
  runVerifyInput(M);
  return false;
}

template <>
bool KGPULegacyModulePass<KGPUPrepareDeviceLibPass>::runOnModule(Module &M) {
  return runPrepareDeviceLib(M);
}

template <>
bool KGPULegacyModulePass<KGPUProtectFPPass>::runOnModule(Module &M) {
  return runProtectFP(M);
}

template <>
bool KGPULegacyModulePass<KGPUInferAddressSpacesPass>::runOnModule(Module &M) {
  return inferAddressSpacesCore(M);
}

template <>
bool KGPULegacyModulePass<KGPULowerAtomicsAndFencesPass>::runOnModule(
    Module &M) {
  return runLowerAtomicsAndFences(M);
}

template <>
bool KGPULegacyModulePass<KGPULowerKernelArgsPass>::runOnModule(Module &M) {
  return runLowerKernelArgs(M);
}

template <>
bool KGPULegacyModulePass<KGPULowerModuleGlobalsPass>::runOnModule(Module &M) {
  return runLowerModuleGlobals(M);
}

template <>
bool KGPULegacyModulePass<KGPUVerifyIRPass>::runOnModule(Module &M) {
  runVerifyIR(M);
  return false;
}

template <>
bool KGPULegacyModulePass<KGPUUniformityAnalysisPass>::runOnModule(Module &M) {
  ModuleAnalysisManager AM;
  KGPUUniformityAnalysisPass Pass;
  Pass.run(M, AM);
  return false;
}

template <>
bool KGPULegacyModulePass<KGPUPrepareSIMTPass>::runOnModule(Module &M) {
  ModuleAnalysisManager AM;
  KGPUPrepareSIMTPass Pass;
  Pass.run(M, AM);
  return false;
}

template <>
bool KGPULegacyModulePass<KGPULowerDivergencePass>::runOnModule(Module &M) {
  ModuleAnalysisManager AM;
  KGPULowerDivergencePass Pass;
  Pass.run(M, AM);
  return false;
}

char KGPUVerifyInputLegacyID = 0;
char KGPUPrepareDeviceLibLegacyID = 0;
char KGPUProtectFPLegacyID = 0;
char KGPUInferAddressSpacesLegacyID = 0;
char KGPULowerAtomicsAndFencesLegacyID = 0;
char KGPULowerKernelArgsLegacyID = 0;
char KGPULowerModuleGlobalsLegacyID = 0;
char KGPUVerifyIRLegacyID = 0;
char KGPUUniformityAnalysisLegacyID = 0;
char KGPUPrepareSIMTLegacyID = 0;
char KGPULowerDivergenceLegacyID = 0;

} // end anonymous namespace

ModulePass *createKGPUVerifyInputLegacyPass() {
  return new KGPULegacyModulePass<KGPUVerifyInputPass>(
      KGPUVerifyInputLegacyID, "KGPU Verify Input");
}

ModulePass *createKGPUPrepareDeviceLibLegacyPass() {
  return new KGPULegacyModulePass<KGPUPrepareDeviceLibPass>(
      KGPUPrepareDeviceLibLegacyID, "KGPU Prepare Device Library");
}

ModulePass *createKGPUProtectFPLegacyPass() {
  return new KGPULegacyModulePass<KGPUProtectFPPass>(
      KGPUProtectFPLegacyID, "KGPU Protect Floating Point");
}

ModulePass *createKGPUInferAddressSpacesLegacyPass() {
  return new KGPULegacyModulePass<KGPUInferAddressSpacesPass>(
      KGPUInferAddressSpacesLegacyID, "KGPU Infer Address Spaces");
}

ModulePass *createKGPULowerAtomicsAndFencesLegacyPass() {
  return new KGPULegacyModulePass<KGPULowerAtomicsAndFencesPass>(
      KGPULowerAtomicsAndFencesLegacyID, "KGPU Lower Atomics and Fences");
}

ModulePass *createKGPULowerKernelArgsLegacyPass() {
  return new KGPULegacyModulePass<KGPULowerKernelArgsPass>(
      KGPULowerKernelArgsLegacyID, "KGPU Lower Kernel Arguments");
}

ModulePass *createKGPULowerModuleGlobalsLegacyPass() {
  return new KGPULegacyModulePass<KGPULowerModuleGlobalsPass>(
      KGPULowerModuleGlobalsLegacyID, "KGPU Lower Module Globals");
}

ModulePass *createKGPUVerifyIRLegacyPass() {
  return new KGPULegacyModulePass<KGPUVerifyIRPass>(
      KGPUVerifyIRLegacyID, "KGPU Verify IR");
}

ModulePass *createKGPUUniformityAnalysisLegacyPass() {
  return new KGPULegacyModulePass<KGPUUniformityAnalysisPass>(
      KGPUUniformityAnalysisLegacyID, "KGPU Uniformity Analysis");
}

ModulePass *createKGPUPrepareSIMTLegacyPass() {
  return new KGPULegacyModulePass<KGPUPrepareSIMTPass>(
      KGPUPrepareSIMTLegacyID, "KGPU Prepare SIMT");
}

ModulePass *createKGPULowerDivergenceLegacyPass() {
  return new KGPULegacyModulePass<KGPULowerDivergencePass>(
      KGPULowerDivergenceLegacyID, "KGPU Lower Divergence");
}

void addKGPUDevicePipeline(ModulePassManager &MPM, bool EnableOpt) {
  MPM.addPass(KGPUVerifyInputPass());
  MPM.addPass(KGPUPrepareDeviceLibPass());
  MPM.addPass(KGPUProtectFPPass());
  MPM.addPass(KGPUInferAddressSpacesPass());
  MPM.addPass(KGPULowerAtomicsAndFencesPass());
  MPM.addPass(KGPULowerKernelArgsPass());
  MPM.addPass(KGPULowerModuleGlobalsPass());
  if (EnableOpt) {
    FunctionPassManager FPM;
    FPM.addPass(PromotePass());
    FPM.addPass(SROAPass(SROAOptions::PreserveCFG));
    FPM.addPass(InstCombinePass());
    SimplifyCFGOptions CFGOpts;
    CFGOpts.speculateBlocks(false);
    CFGOpts.speculateUnpredictables(false);
    CFGOpts.hoistLoadsStoresWithCondFaulting(false);
    FPM.addPass(SimplifyCFGPass(CFGOpts));
    FPM.addPass(EarlyCSEPass(false));
    FPM.addPass(InstCombinePass());
    FPM.addPass(DCEPass());
    FPM.addPass(LoopSimplifyPass());
    FPM.addPass(createFunctionToLoopPassAdaptor(
        LICMPass(LICMOptions(100, 100, /*AllowSpeculation=*/false)),
        /*UseMemorySSA=*/true));
    // IndVarSimplify is intentionally omitted until arbitrary-width SCEV
    // expansion is legalized by the KGPU selector.
    FPM.addPass(SimplifyCFGPass(CFGOpts));
    FPM.addPass(DCEPass());
    MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM)));
  }
  {
    FunctionPassManager FPM;
    FPM.addPass(LowerSwitchPass());
    MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM)));
  }
  MPM.addPass(KGPUUniformityAnalysisPass());
  MPM.addPass(KGPUPrepareSIMTPass());
  MPM.addPass(KGPULowerDivergencePass());
  MPM.addPass(KGPUVerifyIRPass());
}

} // namespace llvm
