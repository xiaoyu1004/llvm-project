//===--- KGPU.cpp - Implement KGPU target feature support -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements KGPU TargetInfo objects.
//
//===----------------------------------------------------------------------===//

#include "KGPU.h"
#include "Targets.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/MacroBuilder.h"
#include "clang/Basic/TargetBuiltins.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/APFloat.h"

using namespace clang;
using namespace clang::targets;

static constexpr Builtin::Info BuiltinInfo[] = {
#define BUILTIN(ID, TYPE, ATTRS)                                               \
  {#ID, TYPE, ATTRS, nullptr, HeaderDesc::NO_HEADER, ALL_LANGUAGES},
#include "clang/Basic/BuiltinsKGPU.inc"
};

static constexpr llvm::StringLiteral ValidCPUNames[] = {"kgpu-v1"};

KGPUTargetInfo::KGPUTargetInfo(const llvm::Triple &Triple,
                               const TargetOptions &)
    : TargetInfo(Triple) {
  BigEndian = false;
  TLSSupported = false;
  VLASupported = false;
  NoAsmVariants = true;

  PointerWidth = PointerAlign = 32;
  BoolWidth = BoolAlign = 8;
  ShortWidth = ShortAlign = 16;
  IntWidth = IntAlign = 32;
  LongWidth = LongAlign = 32;
  LongLongWidth = LongLongAlign = 64;
  Int128Align = 128;

  HalfWidth = HalfAlign = 16;
  FloatWidth = FloatAlign = 32;
  DoubleWidth = DoubleAlign = 64;
  LongDoubleWidth = LongDoubleAlign = 64;
  LongDoubleFormat = &llvm::APFloat::IEEEdouble();
  Float128Align = 128;
  Ibm128Align = 128;

  SizeType = UnsignedInt;
  PtrDiffType = SignedInt;
  IntPtrType = SignedInt;
  IntMaxType = SignedLongLong;
  Int64Type = SignedLongLong;
  WCharType = SignedInt;
  WIntType = SignedInt;
  Char16Type = UnsignedShort;
  Char32Type = UnsignedInt;
  SigAtomicType = SignedInt;
  ProcessIDType = SignedInt;

  MaxAtomicPromoteWidth = 64;
  MaxAtomicInlineWidth = 64;
  MaxVectorAlign = 128;
  SuitableAlign = 128;

  AddrSpaceMap = &KGPUAddrSpaceMap;
  UseAddrSpaceMapMangling = true;

  BFloat16Width = BFloat16Align = 16;
  BFloat16Format = &llvm::APFloat::BFloat();

  resetDataLayout("e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-"
                  "i64:64-v64:64-v128:128-n32-S64");
}

void KGPUTargetInfo::getTargetDefines(const LangOptions &Opts,
                                      MacroBuilder &Builder) const {
  Builder.defineMacro("__KGPU__");
  Builder.defineMacro("__KGPU_ARCH__", "100");
  if (Opts.KGPUStrictFP)
    Builder.defineMacro("__KGPU_FP_MODE_STRICT__");
  else
    Builder.defineMacro("__KGPU_FP_MODE_NATIVE__");
  if (Opts.CUDAIsDevice)
    Builder.defineMacro("__KGPU_DEVICE__");
}

ArrayRef<Builtin::Info> KGPUTargetInfo::getTargetBuiltins() const {
  return llvm::ArrayRef(BuiltinInfo,
                        clang::KGPU::LastTSBuiltin - Builtin::FirstTSBuiltin);
}

bool KGPUTargetInfo::hasFeature(StringRef Feature) const {
  return llvm::StringSwitch<bool>(Feature)
      .Cases("kgpu", "tma", "tmem", "tcu", "fedp4", "fedp8", true)
      .Default(false);
}

bool KGPUTargetInfo::isValidFeatureName(StringRef Feature) const {
  return hasFeature(Feature);
}

bool KGPUTargetInfo::initFeatureMap(
    llvm::StringMap<bool> &Features, DiagnosticsEngine &Diags, StringRef CPU,
    const std::vector<std::string> &FeaturesVec) const {
  // Default K-ISA v1 feature set.
  Features["tma"] = true;
  Features["tmem"] = true;
  Features["tcu"] = true;
  Features["fedp4"] = true;

  for (const std::string &F : FeaturesVec) {
    StringRef Name = F;
    if (Name.empty())
      continue;
    if (Name[0] == '+' || Name[0] == '-')
      Name = Name.substr(1);
    if (!isValidFeatureName(Name)) {
      Diags.Report(diag::err_kgpu_unsupported_feature) << Name;
      return false;
    }
  }
  return TargetInfo::initFeatureMap(Features, Diags, CPU, FeaturesVec);
}

bool KGPUTargetInfo::isValidCPUName(StringRef Name) const {
  return llvm::is_contained(ValidCPUNames, Name);
}

void KGPUTargetInfo::fillValidCPUList(
    SmallVectorImpl<StringRef> &Values) const {
  Values.append(std::begin(ValidCPUNames), std::end(ValidCPUNames));
}

bool KGPUTargetInfo::setCPU(const std::string &Name) {
  return isValidCPUName(Name);
}

const char *const KGPUTargetInfo::GCCRegNames[] = {nullptr};

ArrayRef<const char *> KGPUTargetInfo::getGCCRegNames() const {
  return llvm::ArrayRef<const char *>();
}
