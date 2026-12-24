//===-- KGPUELFObjectWriter.cpp - KGPU ELF Writer -------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Minimal ELF object writer shell. The MC assembler streamer always creates an
// object writer, even when producing textual assembly, so a writer object must
// exist. No KGPU e_machine number has been assigned yet, and no KGPU ELF
// object emission is supported in C02; EM_NONE is used as a placeholder and
// relocation handling is unimplemented.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/MC/MCELFObjectWriter.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCValue.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

namespace {

class KGPUELFObjectWriter : public MCELFObjectTargetWriter {
public:
  explicit KGPUELFObjectWriter(uint8_t OSABI)
      : MCELFObjectTargetWriter(/*Is64Bit=*/false, OSABI, ELF::EM_NONE,
                                /*HasRelocationAddend=*/true) {}
  ~KGPUELFObjectWriter() override = default;

protected:
  unsigned getRelocType(MCContext &Ctx, const MCValue &Target,
                        const MCFixup &Fixup, bool IsPCRel) const override {
    report_fatal_error(
        "KGPU: ELF object emission is not supported in this build", false);
  }
};

} // end anonymous namespace

std::unique_ptr<MCObjectTargetWriter>
llvm::createKGPUELFObjectWriter(uint8_t OSABI) {
  return std::make_unique<KGPUELFObjectWriter>(OSABI);
}
