//===-- KGPUTargetStreamer.h - KGPU target asm streamer --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_MCTARGETDESC_KGPUTARGETSTREAMER_H
#define LLVM_LIB_TARGET_KGPU_MCTARGETDESC_KGPUTARGETSTREAMER_H

#include "llvm/MC/MCStreamer.h"

namespace llvm {

class KGPUTargetStreamer : public MCTargetStreamer {
public:
  explicit KGPUTargetStreamer(MCStreamer &S) : MCTargetStreamer(S) {}
  ~KGPUTargetStreamer() override = default;

  // KASM has no generic object-file section directives.
  void changeSection(const MCSection *CurSection, MCSection *Section,
                     uint32_t SubSection, raw_ostream &OS) override {}
};

} // namespace llvm

#endif
