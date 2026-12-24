//===-- KGPUMCTargetDesc.cpp - KGPU Target Descriptions -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUMCTargetDesc.h"
#include "KGPUInstPrinter.h"
#include "KGPUMCAsmInfo.h"
#include "KGPUTargetStreamer.h"
#include "TargetInfo/KGPUTargetInfo.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstPrinter.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/TargetParser/Triple.h"
#include <cstdint>
#include <string>

#define GET_INSTRINFO_MC_DESC
#define ENABLE_INSTR_PREDICATE_VERIFIER
#include "KGPUGenInstrInfo.inc"

#define GET_SUBTARGETINFO_MC_DESC
#include "KGPUGenSubtargetInfo.inc"

#define GET_REGINFO_MC_DESC
#include "KGPUGenRegisterInfo.inc"

using namespace llvm;

static MCInstrInfo *createKGPUMCInstrInfo() {
  MCInstrInfo *X = new MCInstrInfo();
  InitKGPUMCInstrInfo(X);
  return X;
}

static MCRegisterInfo *createKGPUMCRegisterInfo(const Triple & /*TT*/) {
  MCRegisterInfo *X = new MCRegisterInfo();
  InitKGPUMCRegisterInfo(X, /*RA=*/0);
  return X;
}

static void validateKGPUCPU(StringRef CPU) {
  if (CPU.empty() || CPU == "kgpu-v1")
    return;
  report_fatal_error("KGPU: unsupported CPU '" + CPU +
                         "', expected 'kgpu-v1'",
                     false);
}

static MCSubtargetInfo *
createKGPUMCSubtargetInfo(const Triple &TT, StringRef CPU, StringRef FS) {
  validateKGPUCPU(CPU);
  std::string CPUName = CPU.empty() ? std::string("kgpu-v1") : CPU.str();
  return createKGPUMCSubtargetInfoImpl(TT, CPUName, /*TuneCPU=*/CPUName, FS);
}

static MCInstPrinter *createKGPUInstPrinter(const Triple & /*T*/,
                                            unsigned SyntaxVariant,
                                            const MCAsmInfo &MAI,
                                            const MCInstrInfo &MII,
                                            const MCRegisterInfo &MRI) {
  if (SyntaxVariant == 0)
    return new KGPUInstPrinter(MAI, MII, MRI);
  return nullptr;
}

extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeKGPUTargetMC() {
  // Register the MC asm info.
  RegisterMCAsmInfo<KGPUMCAsmInfo> X(getTheKGPUTarget());

  // Register the MC instruction info.
  TargetRegistry::RegisterMCInstrInfo(getTheKGPUTarget(),
                                      createKGPUMCInstrInfo);

  // Register the MC register info.
  TargetRegistry::RegisterMCRegInfo(getTheKGPUTarget(),
                                    createKGPUMCRegisterInfo);

  // Register the MC subtarget info.
  TargetRegistry::RegisterMCSubtargetInfo(getTheKGPUTarget(),
                                          createKGPUMCSubtargetInfo);

  // Register the MC code emitter.
  TargetRegistry::RegisterMCCodeEmitter(getTheKGPUTarget(),
                                        createKGPUMCCodeEmitter);

  // Register the MC asm backend.
  TargetRegistry::RegisterMCAsmBackend(getTheKGPUTarget(),
                                       createKGPUAsmBackend);

  // Register the MCInstPrinter.
  TargetRegistry::RegisterMCInstPrinter(getTheKGPUTarget(),
                                        createKGPUInstPrinter);

  // Register the KASM target streamer to suppress generic section directives.
  TargetRegistry::RegisterAsmTargetStreamer(
      getTheKGPUTarget(),
      [](MCStreamer &S, formatted_raw_ostream &,
         MCInstPrinter *) -> MCTargetStreamer * {
        return new KGPUTargetStreamer(S);
      });
}
