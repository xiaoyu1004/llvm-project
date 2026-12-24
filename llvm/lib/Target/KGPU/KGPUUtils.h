//===-- KGPUUtils.h - KGPU kernel metadata helpers -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUUTILS_H
#define LLVM_LIB_TARGET_KGPU_KGPUUTILS_H

#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/ErrorHandling.h"

namespace llvm {

// Returns the total static shared-memory byte span for addrspace(3) globals.
// External declarations (for example `extern __shared__`) are dynamic and do
// not consume static bytes. Returns UINT64_MAX when the 128 KiB limit is hit.
inline uint64_t computeKGPUStaticSharedBytes(const Module &M,
                                             uint64_t Limit = 131072) {
  uint64_t Cur = 0;
  const DataLayout &DL = M.getDataLayout();
  for (const GlobalVariable &GV : M.globals()) {
    if (GV.getAddressSpace() != 3 || GV.isDeclaration())
      continue;
    uint64_t Sz = DL.getTypeAllocSize(GV.getValueType()).getFixedValue();
    uint64_t Al = GV.getAlign() ? GV.getAlign()->value() : 1;
    if (Al == 0)
      Al = 1;
    Cur = ((Cur + Al - 1) / Al) * Al;
    if (Cur > Limit || Sz > Limit - Cur)
      return UINT64_MAX;
    Cur += Sz;
  }
  return Cur;
}

inline uint64_t alignUpKGPUShared(uint64_t Value) {
  return ((Value + 63) / 64) * 64;
}

inline const Function *getFirstKGPUFunction(const Module &M) {
  if (const NamedMDNode *NM = M.getNamedMetadata("kgpu.kernels")) {
    if (NM->getNumOperands() > 0) {
      MDNode *Entry = NM->getOperand(0);
      if (Entry && Entry->getNumOperands() > 2) {
        if (auto *VAM =
                dyn_cast<ValueAsMetadata>(Entry->getOperand(2).get()))
          if (auto *F = dyn_cast<Function>(VAM->getValue()))
            return F;
      }
    }
  }
  const Function *FirstAttr = nullptr;
  const Function *FirstDefined = nullptr;
  for (const Function &F : M) {
    if (F.isDeclaration())
      continue;
    if (!FirstDefined)
      FirstDefined = &F;
    if (F.hasFnAttribute("kgpu-kernel")) {
      FirstAttr = &F;
      break;
    }
  }
  return FirstAttr ? FirstAttr : FirstDefined;
}

inline bool isKGPUKernelFunction(const Function &F) {
  if (F.hasFnAttribute("kgpu-kernel"))
    return true;
  if (const Module *M = F.getParent())
    if (const NamedMDNode *NM = M->getNamedMetadata("kgpu.kernels"))
      for (const MDNode *Entry : NM->operands())
        if (Entry && Entry->getNumOperands() > 2)
          if (auto *VAM =
                  dyn_cast<ValueAsMetadata>(Entry->getOperand(2).get()))
            if (VAM->getValue() == &F)
              return true;
  return false;
}

inline StringRef getKGPUKernelSymbol(const Function &F) {
  if (const Module *M = F.getParent()) {
    if (const NamedMDNode *NM = M->getNamedMetadata("kgpu.kernels")) {
      for (const MDNode *Entry : NM->operands()) {
        if (!Entry || Entry->getNumOperands() < 2)
          continue;
        bool Matches = false;
        if (Entry->getNumOperands() > 2)
          if (auto *VAM =
                  dyn_cast<ValueAsMetadata>(Entry->getOperand(2).get()))
            Matches = (VAM->getValue() == &F);
        if (!Matches)
          continue;
        if (auto *Sym = dyn_cast<MDString>(Entry->getOperand(1).get()))
          return Sym->getString();
      }
    }
  }
  return F.getName();
}

inline unsigned parseKGPUPositiveInt(StringRef S, bool &Ok) {
  S = S.trim();
  unsigned Val = 0;
  Ok = !S.empty() && !S.getAsInteger(0, Val) && Val != 0;
  return Val;
}

inline unsigned getKGPUWarps(const Function &F) {
  unsigned Warps = 2; // Default: 64 threads per CTA (two 32-lane warps).
  bool HasExplicit = false;

  auto ReadStringAttr = [&](StringRef Name, unsigned &Out) {
    Attribute A = F.getFnAttribute(Name);
    if (!A.isValid())
      return false;
    std::string S;
    if (A.isStringAttribute())
      S = A.getValueAsString().str();
    else
      return false;
    bool Ok = false;
    unsigned Val = parseKGPUPositiveInt(S, Ok);
    if (!Ok)
      report_fatal_error("KGPU: invalid " + Name + " attribute on kernel '" +
                             F.getName() + "'",
                         false);
    Out = Val;
    return true;
  };

  unsigned Val = 0;
  if (ReadStringAttr("kgpu-warps", Val)) {
    Warps = Val;
    HasExplicit = true;
  } else if (ReadStringAttr("kgpu-max-threads", Val) ||
             ReadStringAttr("kgpu-max-threads-per-block", Val) ||
             ReadStringAttr("max-threads-per-block", Val)) {
    Warps = (Val + 31) / 32;
    HasExplicit = true;
  } else if (ReadStringAttr("kgpu-block", Val)) {
    Warps = (Val + 31) / 32;
    HasExplicit = true;
  }

  if (HasExplicit && (Warps == 0 || Warps > 8))
    report_fatal_error(
        "KGPU: kernel '" + F.getName() +
            "' requests unsupported warp count " + std::to_string(Warps) +
            " (supported range is 1..8)",
        false);
  return Warps;
}

inline unsigned getKGPUDenormalMode(const Function &F) {
  Attribute A = F.getFnAttribute("kgpu-fp-mode");
  if (A.isValid() && A.isStringAttribute() && A.getValueAsString() == "strict")
    return 1;
  if (const Module *M = F.getParent())
    if (const NamedMDNode *NM = M->getNamedMetadata("kgpu.fp_mode"))
      if (NM->getNumOperands() > 0)
        if (const MDNode *N = NM->getOperand(0))
          if (N->getNumOperands() > 0)
            if (auto *S = dyn_cast<MDString>(N->getOperand(0).get()))
              if (S->getString() == "strict")
                return 1;
  return 0;
}

} // namespace llvm

#endif
