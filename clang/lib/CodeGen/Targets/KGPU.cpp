//===--- KGPU.cpp - KGPU target code generation -----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ABIInfoImpl.h"
#include "TargetInfo.h"
#include "clang/AST/Decl.h"
#include "clang/AST/Type.h"
#include "clang/Basic/AddressSpaces.h"
#include "clang/CodeGen/CGFunctionInfo.h"
#include "CodeGenModule.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Metadata.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/MathExtras.h"

using namespace clang;
using namespace clang::CodeGen;

namespace {

class KGPUABIInfo : public DefaultABIInfo {
public:
  KGPUABIInfo(CodeGenTypes &CGT) : DefaultABIInfo(CGT) {}

  ABIArgInfo classifyReturnType(QualType Ty) const {
    if (Ty->isVoidType())
      return ABIArgInfo::getIgnore();
    return ABIArgInfo::getDirect();
  }

  ABIArgInfo classifyArgumentType(QualType /*Ty*/) const {
    return ABIArgInfo::getDirect();
  }

  void computeInfo(CGFunctionInfo &FI) const override {
    if (!getCXXABI().classifyReturnType(FI))
      FI.getReturnInfo() = classifyReturnType(FI.getReturnType());
    for (auto &I : FI.arguments())
      I.info = classifyArgumentType(I.type);
  }
};

llvm::Metadata *intMD(llvm::LLVMContext &Ctx, uint64_t V) {
  return llvm::ConstantAsMetadata::get(
      llvm::ConstantInt::get(llvm::Type::getInt32Ty(Ctx), V));
}

llvm::MDNode *buildKernelArgMD(CodeGenModule &CGM, const ParmVarDecl *P,
                               unsigned Ordinal, uint64_t &Offset) {
  ASTContext &AC = CGM.getContext();
  QualType Ty = P->getType();
  uint64_t Size = AC.getTypeSizeInChars(Ty).getQuantity();
  uint64_t Align = AC.getTypeAlignInChars(Ty).getQuantity();
  if (Align == 0)
    Align = 1;
  Offset = llvm::alignTo(Offset, Align);

  StringRef Kind = "scalar";
  uint64_t AS = 0;
  if (const auto *PT = Ty->getAs<PointerType>()) {
    Kind = "ptr";
    QualType Pointee = PT->getPointeeType();
    LangAS RawAS = Pointee.getAddressSpace();
    if (RawAS == LangAS::Default || RawAS == LangAS::cuda_device ||
        RawAS == LangAS::opencl_global)
      AS = 1;
    else if (RawAS == LangAS::cuda_shared || RawAS == LangAS::opencl_local)
      AS = 3;
    else if (RawAS == LangAS::cuda_constant || RawAS == LangAS::opencl_constant)
      AS = 4;
    else if (RawAS == LangAS::opencl_private || RawAS == LangAS::sycl_private)
      AS = 5;
    else
      AS = AC.getTargetInfo().getTargetAddressSpace(RawAS);
  } else if (Ty->isRealFloatingType()) {
    Kind = "f32";
  } else if (Ty->isSignedIntegerType()) {
    Kind = "s32";
  } else if (Ty->isUnsignedIntegerType()) {
    Kind = "u32";
  } else if (Ty->isBooleanType()) {
    Kind = "bool";
  }

  llvm::LLVMContext &Ctx = CGM.getModule().getContext();
  llvm::Metadata *Vals[] = {
      intMD(Ctx, Ordinal),
      llvm::MDString::get(Ctx, Kind),
      intMD(Ctx, Offset),
      intMD(Ctx, Size),
      intMD(Ctx, Align),
      intMD(Ctx, AS),
  };
  Offset += Size;
  return llvm::MDNode::get(Ctx, Vals);
}

void emitKernelMetadata(CodeGenModule &CGM, const FunctionDecl *FD,
                        llvm::Function *F) {
  llvm::Module &M = CGM.getModule();
  llvm::LLVMContext &Ctx = M.getContext();

  llvm::SmallVector<llvm::Metadata *, 16> Vals;
  Vals.push_back(llvm::MDString::get(Ctx, "kgpu.kernel.v1"));
  Vals.push_back(llvm::MDString::get(Ctx, FD->getQualifiedNameAsString()));
  Vals.push_back(llvm::ConstantAsMetadata::get(F));
  Vals.push_back(intMD(Ctx, FD->param_size()));

  uint64_t ParamBytes = 0;
  llvm::SmallVector<llvm::MDNode *, 8> ArgNodes;
  for (unsigned I = 0; I != FD->param_size(); ++I)
    ArgNodes.push_back(
        buildKernelArgMD(CGM, FD->getParamDecl(I), I, ParamBytes));
  Vals.push_back(intMD(Ctx, ParamBytes));
  for (llvm::MDNode *N : ArgNodes)
    Vals.push_back(N);

  llvm::NamedMDNode *Kernels =
      M.getOrInsertNamedMetadata("kgpu.kernels");
  Kernels->addOperand(llvm::MDNode::get(Ctx, Vals));
}

class KGPUTargetCodeGenInfo : public TargetCodeGenInfo {
public:
  explicit KGPUTargetCodeGenInfo(CodeGenTypes &CGT)
      : TargetCodeGenInfo(std::make_unique<KGPUABIInfo>(CGT)) {}

  void setTargetAttributes(const Decl *D, llvm::GlobalValue *GV,
                           CodeGenModule &M) const override {
    const auto *FD = dyn_cast_or_null<FunctionDecl>(D);
    if (!FD || !GV)
      return;
    if (!FD->hasAttr<CUDAGlobalAttr>())
      return;
    auto *F = dyn_cast<llvm::Function>(GV);
    if (!F)
      return;

    F->addFnAttr("kgpu-kernel");
    if (M.getLangOpts().CUDAIsDevice && M.getLangOpts().KGPUBlockX) {
      uint64_t Threads = uint64_t{M.getLangOpts().KGPUBlockX} *
                         M.getLangOpts().KGPUBlockY *
                         M.getLangOpts().KGPUBlockZ;
      unsigned Warps = static_cast<unsigned>((Threads + 31) / 32);
      F->addFnAttr("kgpu-warps", std::to_string(Warps));
      F->addFnAttr("kgpu-max-threads", std::to_string(Threads));
    }
    F->setCallingConv(llvm::CallingConv::C);
    if (!F->isDeclaration())
      M.addUsedGlobal(F);
  }

  void emitTargetMetadata(
      CodeGenModule &CGM,
      const llvm::MapVector<GlobalDecl, StringRef> &MangledDeclNames)
      const override {
    if (CGM.getLangOpts().CUDAIsDevice &&
        CGM.getLangOpts().KGPUBlockX) {
      llvm::LLVMContext &Ctx = CGM.getModule().getContext();
      llvm::Metadata *Vals[] = {
          intMD(Ctx, CGM.getLangOpts().KGPUBlockX),
          intMD(Ctx, CGM.getLangOpts().KGPUBlockY),
          intMD(Ctx, CGM.getLangOpts().KGPUBlockZ),
      };
      CGM.getModule()
          .getOrInsertNamedMetadata("kgpu.block_shape")
          ->addOperand(llvm::MDNode::get(Ctx, Vals));
    }
    if (CGM.getLangOpts().KGPUStrictFP &&
        !CGM.getModule().getNamedMetadata("kgpu.fp_mode")) {
      llvm::LLVMContext &Ctx = CGM.getModule().getContext();
      llvm::MDNode *ModeNode = llvm::MDNode::get(
          Ctx, {llvm::MDString::get(Ctx, "strict")});
      CGM.getModule().getOrInsertNamedMetadata("kgpu.fp_mode")
          ->addOperand(ModeNode);
    }
    for (const auto &Entry : MangledDeclNames) {
      const Decl *D = Entry.first.getDecl();
      const auto *FD = dyn_cast_or_null<FunctionDecl>(D);
      if (!FD || !FD->hasAttr<CUDAGlobalAttr>())
        continue;
      llvm::GlobalValue *GV = CGM.GetGlobalValue(Entry.second);
      auto *F = dyn_cast_or_null<llvm::Function>(GV);
      if (!F || F->isDeclaration())
        continue;
      emitKernelMetadata(CGM, FD, F);
    }
  }
};

} // end anonymous namespace

std::unique_ptr<TargetCodeGenInfo>
CodeGen::createKGPUTargetCodeGenInfo(CodeGenModule &CGM) {
  return std::make_unique<KGPUTargetCodeGenInfo>(CGM.getTypes());
}
