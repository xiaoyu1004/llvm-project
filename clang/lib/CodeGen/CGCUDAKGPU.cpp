//===-- CGCUDAKGPU.cpp - KGPU CUDA runtime code generation ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Host-side CUDA kernel launch stubs for the KGPU runtime ABI.
//
//===----------------------------------------------------------------------===//

#include "CGCUDARuntime.h"
#include "CGCXXABI.h"
#include "CodeGenFunction.h"
#include "CodeGenModule.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/CharUnits.h"
#include "clang/AST/Decl.h"
#include "clang/AST/GlobalDecl.h"
#include "clang/AST/Mangle.h"
#include "clang/AST/Type.h"
#include "clang/Basic/AddressSpaces.h"
#include "clang/Basic/LangOptions.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

using namespace clang;
using namespace clang::CodeGen;

namespace {

constexpr uint32_t KGPUCompilerABIVersion = (1u << 16) | 0u;

constexpr uint32_t ArgU32 = 4;
constexpr uint32_t ArgS32 = 5;
constexpr uint32_t ArgF32 = 8;
constexpr uint32_t ArgPtr = 10;
constexpr uint32_t ArgFlagPointer = 0x1u;

struct KGPUArgDesc {
  uint32_t Kind = 0;
  uint32_t Flags = 0;
  uint32_t HostSize = 0;
  uint32_t DeviceWords = 0;
  uint32_t DeviceWordOffset = 0;
};

std::unique_ptr<MangleContext> createDeviceMangleContext(CodeGenModule &CGM) {
  ASTContext &Ctx = CGM.getContext();
  if (const TargetInfo *Aux = Ctx.getAuxTargetInfo())
    return std::unique_ptr<MangleContext>(Ctx.createMangleContext(Aux));
  return std::unique_ptr<MangleContext>(Ctx.createMangleContext());
}

class CGKGPUCUDARuntime : public CGCUDARuntime {
  llvm::IntegerType *I32Ty;
  llvm::IntegerType *I64Ty;
  llvm::PointerType *PtrTy;
  llvm::StructType *LaunchConfigTy;
  llvm::StructType *ArgLayoutTy;
  llvm::StructType *HostLayoutTy;
  llvm::StructType *EntryKeyTy;
  llvm::DenseMap<StringRef, llvm::GlobalValue *> KernelHandles;
  llvm::DenseMap<llvm::GlobalValue *, llvm::Function *> KernelStubs;
  std::unique_ptr<MangleContext> DeviceMC;

  std::string addPrefixToName(StringRef Name) const {
    return (Name).str();
  }

public:
  explicit CGKGPUCUDARuntime(CodeGenModule &CGM)
      : CGCUDARuntime(CGM), DeviceMC(createDeviceMangleContext(CGM)) {
    llvm::LLVMContext &Ctx = CGM.getLLVMContext();
    I32Ty = llvm::Type::getInt32Ty(Ctx);
    I64Ty = llvm::Type::getInt64Ty(Ctx);
    PtrTy = llvm::PointerType::getUnqual(Ctx);

    llvm::StructType *Dim3Ty = llvm::StructType::create(
        Ctx, {I32Ty, I32Ty, I32Ty}, "kgpu.dim3");
    LaunchConfigTy = llvm::StructType::create(
        Ctx,
        {I32Ty, I32Ty, Dim3Ty, Dim3Ty, I32Ty, I32Ty, I64Ty,
         llvm::ArrayType::get(I32Ty, 4)},
        "kgpu.launch_config");
    ArgLayoutTy = llvm::StructType::create(
        Ctx, {I32Ty, I32Ty, I32Ty, I32Ty, I32Ty, I32Ty, I32Ty, I32Ty},
        "kgpu.arg_layout");
    HostLayoutTy = llvm::StructType::create(
        Ctx, {I32Ty, I32Ty, I32Ty, I32Ty, PtrTy, I32Ty, I32Ty, I32Ty,
              I32Ty},
        "kgpu.host_layout");
    EntryKeyTy = llvm::StructType::create(
        Ctx, {PtrTy, I64Ty, PtrTy, I32Ty, I32Ty, I32Ty, I32Ty},
        "kgpu.entry_key");
  }

  std::string getDeviceSideName(const NamedDecl *ND) override {
    GlobalDecl GD;
    if (const auto *FD = dyn_cast<FunctionDecl>(ND))
      GD = GlobalDecl(FD, KernelReferenceKind::Kernel);
    else
      GD = GlobalDecl(ND);
    MangleContext *MC = CGM.getLangOpts().CUDAIsDevice
                            ? &CGM.getCXXABI().getMangleContext()
                            : DeviceMC.get();
    if (MC->shouldMangleDeclName(ND)) {
      SmallString<256> Buffer;
      llvm::raw_svector_ostream Out(Buffer);
      MC->mangleName(GD, Out);
      return std::string(Out.str());
    }
    if (const IdentifierInfo *II = ND->getIdentifier())
      return std::string(II->getName());
    return std::string();
  }

  llvm::GlobalValue *getKernelHandle(llvm::Function *F,
                                     GlobalDecl GD) override {
    KernelHandles[F->getName()] = F;
    KernelStubs[F] = F;
    return F;
  }

  llvm::Function *getKernelStub(llvm::GlobalValue *Handle) override {
    auto It = KernelStubs.find(Handle);
    if (It != KernelStubs.end())
      return It->second;
    return llvm::dyn_cast<llvm::Function>(Handle);
  }

  void handleVarRegistration(const VarDecl *VD,
                             llvm::GlobalVariable &Var) override {}

  void internalizeDeviceSideVar(const VarDecl *D,
                                llvm::GlobalValue::LinkageTypes &Linkage) override {
    if (CGM.getLangOpts().CUDAIsDevice)
      return;
    if (D->hasAttr<CUDADeviceAttr>() || D->hasAttr<CUDAConstantAttr>() ||
        D->hasAttr<CUDASharedAttr>())
      Linkage = llvm::GlobalValue::InternalLinkage;
  }

  llvm::Function *finalizeModule() override { return nullptr; }

  void emitDeviceStub(CodeGenFunction &CGF, FunctionArgList &Args) override {
    if (CGM.getLangOpts().CUDAIsDevice)
      return;
    const FunctionDecl *FD = dyn_cast<FunctionDecl>(CGF.CurFuncDecl);
    if (!FD)
      return;
    std::string DeviceName = getDeviceSideName(FD);
    if (DeviceName.empty()) {
      CGM.Error(FD->getLocation(), "cannot determine KGPU device symbol name");
      return;
    }

    ASTContext &AC = CGM.getContext();
    llvm::Module &M = CGM.getModule();
    CGBuilderTy &B = CGF.Builder;

    SmallVector<KGPUArgDesc, 8> ArgsDesc;
    uint32_t WordOffset = 0;
    for (const VarDecl *P : Args) {
      QualType T = P->getType();
      KGPUArgDesc D;
      if (T->isPointerType()) {
        QualType Pointee = T->castAs<PointerType>()->getPointeeType();
        if (Pointee->isPointerType() || Pointee->isArrayType() ||
            Pointee->isFunctionType()) {
          CGM.Error(P->getLocation(),
                    "unsupported KGPU kernel pointer parameter");
          return;
        }
        LangAS AS = Pointee.getAddressSpace();
        if (AS != LangAS::Default && AS != LangAS::cuda_device &&
            AS != LangAS::opencl_global) {
          CGM.Error(P->getLocation(),
                    "unsupported KGPU kernel pointer address space");
          return;
        }
        D.Kind = ArgPtr;
        D.Flags = ArgFlagPointer;
        D.HostSize = 8;
        D.DeviceWords = 1;
      } else if (T->isRealFloatingType() &&
                 AC.getTypeSize(T) == 32) {
        D.Kind = ArgF32;
        D.HostSize = 4;
        D.DeviceWords = 1;
      } else if (T->isIntegerType() && AC.getTypeSize(T) == 32) {
        D.Kind = T->isSignedIntegerType() ? ArgS32 : ArgU32;
        D.HostSize = 4;
        D.DeviceWords = 1;
      } else {
        CGM.Error(P->getLocation(),
                  "unsupported KGPU kernel parameter type");
        return;
      }
      D.DeviceWordOffset = WordOffset;
      WordOffset += D.DeviceWords;
      ArgsDesc.push_back(D);
    }
    const uint32_t ArgCount = ArgsDesc.size();

    // Declare the entry key symbol emitted by the device link step.
    std::string KeyName = "__kgpu_entry_key_" + DeviceName;
    llvm::GlobalVariable *KeyGV =
        llvm::cast<llvm::GlobalVariable>(M.getOrInsertGlobal(KeyName, EntryKeyTy));
    KeyGV->setLinkage(llvm::GlobalValue::ExternalLinkage);
    KeyGV->setVisibility(llvm::GlobalValue::HiddenVisibility);
    KeyGV->setConstant(true);
    KeyGV->setAlignment(llvm::Align(8));

    // Build the constant host argument layout descriptors in source order.
    llvm::Constant *LayoutArrayPtr = nullptr;
    if (ArgCount > 0) {
      SmallVector<llvm::Constant *, 8> LayoutElems;
      for (uint32_t I = 0; I < ArgCount; ++I) {
        const KGPUArgDesc &D = ArgsDesc[I];
        SmallVector<llvm::Constant *, 8> Fields;
        Fields.push_back(llvm::ConstantInt::get(I32Ty, I));
        Fields.push_back(llvm::ConstantInt::get(I32Ty, D.Kind));
        Fields.push_back(llvm::ConstantInt::get(I32Ty, D.HostSize));
        Fields.push_back(llvm::ConstantInt::get(I32Ty, D.HostSize));
        Fields.push_back(llvm::ConstantInt::get(I32Ty, 0));
        Fields.push_back(llvm::ConstantInt::get(I32Ty, D.DeviceWordOffset));
        Fields.push_back(llvm::ConstantInt::get(I32Ty, D.DeviceWords));
        Fields.push_back(llvm::ConstantInt::get(I32Ty, 0));
        LayoutElems.push_back(llvm::ConstantStruct::get(ArgLayoutTy, Fields));
      }
      llvm::ArrayType *LayoutArrayTy =
          llvm::ArrayType::get(ArgLayoutTy, ArgCount);
      llvm::Constant *LayoutInit =
          llvm::ConstantArray::get(LayoutArrayTy, LayoutElems);
      std::string LayoutName = "__kgpu_arg_layout_" + KeyName;
      llvm::GlobalVariable *LayoutGV = M.getNamedGlobal(LayoutName);
      if (!LayoutGV) {
        LayoutGV = new llvm::GlobalVariable(
            M, LayoutArrayTy, true, llvm::GlobalValue::PrivateLinkage,
            LayoutInit, LayoutName);
        LayoutGV->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
        LayoutGV->setAlignment(llvm::Align(4));
      }
      LayoutArrayPtr = LayoutGV;
    }

    // Allocate the launch configuration and host layout blocks in the entry.
    Address CfgAddr = CGF.CreateTempAlloca(
        LaunchConfigTy, CharUnits::fromQuantity(8), "kgpu.launch_config");
    Address LayoutAddr = CGF.CreateTempAlloca(
        HostLayoutTy, CharUnits::fromQuantity(8), "kgpu.host_layout");
    llvm::Value *CfgPtr = CfgAddr.emitRawPointer(CGF);
    llvm::Value *LayoutPtr = LayoutAddr.emitRawPointer(CGF);

    llvm::FunctionType *PopFTy =
        llvm::FunctionType::get(I32Ty, {PtrTy}, false);
    llvm::FunctionCallee PopFn = CGM.CreateRuntimeFunction(
        PopFTy, "__kgpuPopCallConfiguration");
    llvm::Value *PopRc = B.CreateCall(PopFn, {CfgPtr});
    llvm::Value *PopOk =
        B.CreateICmpEQ(PopRc, llvm::ConstantInt::get(I32Ty, 0));

    llvm::BasicBlock *ShapeBB =
        CGF.createBasicBlock("kgpu.shape", CGF.CurFn);
    llvm::BasicBlock *RejectBB =
        CGF.createBasicBlock("kgpu.reject", CGF.CurFn);
    llvm::BasicBlock *LaunchBB =
        CGF.createBasicBlock("kgpu.launch", CGF.CurFn);
    llvm::BasicBlock *EndBB = CGF.createBasicBlock("kgpu.end", CGF.CurFn);
    B.CreateCondBr(PopOk, ShapeBB, EndBB);
    B.SetInsertPoint(ShapeBB);
    {
      llvm::StructType *Dim3Ty =
          llvm::StructType::get(I32Ty, I32Ty, I32Ty);
      llvm::Value *BlockPtr = B.CreateStructGEP(LaunchConfigTy, CfgPtr, 3);
      llvm::Value *BX = B.CreateAlignedLoad(
          I32Ty, B.CreateStructGEP(Dim3Ty, BlockPtr, 0),
          CharUnits::fromQuantity(4), "kgpu.block.x");
      llvm::Value *BY = B.CreateAlignedLoad(
          I32Ty, B.CreateStructGEP(Dim3Ty, BlockPtr, 1),
          CharUnits::fromQuantity(4), "kgpu.block.y");
      llvm::Value *BZ = B.CreateAlignedLoad(
          I32Ty, B.CreateStructGEP(Dim3Ty, BlockPtr, 2),
          CharUnits::fromQuantity(4), "kgpu.block.z");
      const LangOptions &LO = CGM.getLangOpts();
      llvm::Value *OK = nullptr;
      if (LO.KGPUBlockX) {
        OK = B.CreateAnd(
            B.CreateAnd(
                B.CreateICmpEQ(BX, llvm::ConstantInt::get(I32Ty, LO.KGPUBlockX)),
                B.CreateICmpEQ(BY, llvm::ConstantInt::get(I32Ty, LO.KGPUBlockY))),
            B.CreateICmpEQ(BZ,
                           llvm::ConstantInt::get(I32Ty, LO.KGPUBlockZ)));
      } else {
        OK = B.CreateAnd(
            B.CreateICmpEQ(BY, llvm::ConstantInt::get(I32Ty, 1)),
            B.CreateICmpEQ(BZ, llvm::ConstantInt::get(I32Ty, 1)));
      }
      B.CreateCondBr(OK, LaunchBB, RejectBB);
    }
    B.SetInsertPoint(RejectBB);
    {
      llvm::FunctionType *RejectFTy =
          llvm::FunctionType::get(I32Ty, {I32Ty}, false);
      llvm::FunctionCallee RejectFn =
          CGM.CreateRuntimeFunction(RejectFTy, "__kgpuRejectLaunch");
      B.CreateCall(RejectFn,
                   {llvm::ConstantInt::get(I32Ty, -20)});
      B.CreateBr(EndBB);
    }
    B.SetInsertPoint(LaunchBB);

    auto StoreField = [&](llvm::StructType *ST, llvm::Value *Base,
                          unsigned Idx, llvm::Value *Val) {
      llvm::Value *P = B.CreateStructGEP(ST, Base, Idx);
      B.CreateDefaultAlignedStore(Val, P);
    };

    llvm::Value *KeyLayoutIdPtr =
        B.CreateStructGEP(EntryKeyTy, KeyGV, 4);
    llvm::Value *KeyLayoutId = B.CreateAlignedLoad(
        I32Ty, KeyLayoutIdPtr, CharUnits::fromQuantity(4), "layout_id");

    uint64_t LayoutSize =
        M.getDataLayout().getTypeAllocSize(HostLayoutTy);
    StoreField(HostLayoutTy, LayoutPtr, 0,
               llvm::ConstantInt::get(I32Ty, LayoutSize));
    StoreField(HostLayoutTy, LayoutPtr, 1,
               llvm::ConstantInt::get(I32Ty, KGPUCompilerABIVersion));
    StoreField(HostLayoutTy, LayoutPtr, 2, KeyLayoutId);
    StoreField(HostLayoutTy, LayoutPtr, 3,
               llvm::ConstantInt::get(I32Ty, ArgCount));
    StoreField(HostLayoutTy, LayoutPtr, 4,
               LayoutArrayPtr
                   ? LayoutArrayPtr
                   : static_cast<llvm::Value *>(
                         llvm::ConstantPointerNull::get(PtrTy)));
    StoreField(HostLayoutTy, LayoutPtr, 5,
               llvm::ConstantInt::get(I32Ty, WordOffset));
    StoreField(HostLayoutTy, LayoutPtr, 6,
               llvm::ConstantInt::get(I32Ty, 0));
    StoreField(HostLayoutTy, LayoutPtr, 7,
               llvm::ConstantInt::get(I32Ty, WordOffset));
    StoreField(HostLayoutTy, LayoutPtr, 8,
               llvm::ConstantInt::get(I32Ty, 0));

    llvm::Value *ArgsArg = nullptr;
    if (ArgCount > 0) {
      llvm::ArrayType *ArgsArrayTy =
          llvm::ArrayType::get(PtrTy, ArgCount);
      Address ArgsAddr = CGF.CreateTempAlloca(
          ArgsArrayTy, CharUnits::fromQuantity(8), "kgpu.args");
      llvm::Value *ArgsBase = ArgsAddr.emitRawPointer(CGF);
      for (uint32_t I = 0; I < ArgCount; ++I) {
        llvm::Value *ParamPtr = CGF.GetAddrOfLocalVar(Args[I])
                                    .emitRawPointer(CGF);
        if (ParamPtr->getType() != PtrTy)
          ParamPtr = B.CreatePointerCast(ParamPtr, PtrTy);
        llvm::Value *Idxs[] = {B.getInt32(0), B.getInt32(I)};
        llvm::Value *ElemPtr =
            B.CreateInBoundsGEP(ArgsArrayTy, ArgsBase, Idxs);
        B.CreateDefaultAlignedStore(ParamPtr, ElemPtr);
      }
      ArgsArg = ArgsBase;
    } else {
      ArgsArg = llvm::ConstantPointerNull::get(PtrTy);
    }

    llvm::FunctionType *LaunchFTy = llvm::FunctionType::get(
        I32Ty, {PtrTy, PtrTy, PtrTy, PtrTy}, false);
    llvm::FunctionCallee LaunchFn =
        CGM.CreateRuntimeFunction(LaunchFTy, "__kgpuLaunchKernel");
    B.CreateCall(LaunchFn, {KeyGV, CfgPtr, LayoutPtr, ArgsArg});
    B.CreateBr(EndBB);
    B.SetInsertPoint(EndBB);
  }
};

} // namespace

CGCUDARuntime *CodeGen::CreateKGPUCUDARuntime(CodeGenModule &CGM) {
  return new CGKGPUCUDARuntime(CGM);
}
