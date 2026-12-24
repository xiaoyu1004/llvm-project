//===-- KGPUFixupKinds.h - KGPU Specific Fixup Entries ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_MCTARGETDESC_KGPUFIXUPKINDS_H
#define LLVM_LIB_TARGET_KGPU_MCTARGETDESC_KGPUFIXUPKINDS_H

#include "llvm/MC/MCFixup.h"

namespace llvm {
namespace KGPU {

// This table must be in the same order as the MCFixupKindInfo array in
// KGPUAsmBackend.cpp.
enum Fixups {
  // PC-relative branch/call displacement in units of 8-byte instructions.
  FIXUP_KGPU_PCREL24 = FirstTargetFixupKind,

  // Marker
  LastTargetFixupKind,
  NumTargetFixupKinds = LastTargetFixupKind - FirstTargetFixupKind
};

} // namespace KGPU
} // namespace llvm

#endif // LLVM_LIB_TARGET_KGPU_MCTARGETDESC_KGPUFIXUPKINDS_H
