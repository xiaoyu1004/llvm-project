//===-- KGPUAsmPrinter.cpp - KGPU KASM assembly printer -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUMCInstLower.h"
#include "KGPUSubtarget.h"
#include "KGPUUtils.h"
#include "MCTargetDesc/KGPUInstPrinter.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "TargetInfo/KGPUTargetInfo.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/CodeGen/AsmPrinter.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include <string>

using namespace llvm;

namespace {

class KGPUAsmPrinter : public AsmPrinter {
  bool EmitCurrentKernel = false;
  unsigned CurrentWarps = 0;
  unsigned CurrentRegs = 0;
  bool EmittedAnyKernel = false;

  void checkAndCollectResources(MachineFunction &MF);
  void writeLine(const Twine &S) { OutStreamer->emitRawText(S + "\n"); }
  std::string regName(Register R) const;
  void emitRawBranchOrVote(const MachineInstr *MI);

public:
  explicit KGPUAsmPrinter(TargetMachine &TM,
                          std::unique_ptr<MCStreamer> Streamer)
      : AsmPrinter(TM, std::move(Streamer)) {}

  StringRef getPassName() const override { return "KGPU Assembly Printer"; }

  bool doInitialization(Module &M) override;
  bool doFinalization(Module &M) override;

  void emitStartOfAsmFile(Module &) override {}
  void emitEndOfAsmFile(Module &) override {}
  void emitGlobalVariable(const GlobalVariable *) override {}
  void emitFunctionHeader() override {
    if (!MF->getSection())
      MF->setSection(TM.getObjFileLowering()->getTextSection());
  }
  void emitFunctionEntryLabel() override {}
  void emitBasicBlockStart(const MachineBasicBlock &MBB) override {
    if (!EmitCurrentKernel || !MF || MF->size() <= 1)
      return;
    writeLine("KBB" + Twine(MBB.getNumber()) + ":");
  }
  void emitBasicBlockEnd(const MachineBasicBlock &) override {}
  void emitFunctionBodyStart() override;
  void emitFunctionBodyEnd() override;
  void emitInstruction(const MachineInstr *MI) override;
};

bool KGPUAsmPrinter::doInitialization(Module &M) {
  return AsmPrinter::doInitialization(M);
}

bool KGPUAsmPrinter::doFinalization(Module &M) {
  OutStreamer->finish();
  return false;
}

void KGPUAsmPrinter::checkAndCollectResources(MachineFunction &MF) {
  const Function &F = MF.getFunction();
  const MCRegisterInfo *MRI = TM.getMCRegisterInfo();
  const TargetRegisterClass &GPRCls = KGPU::GPR32RegClass;
  const TargetRegisterClass &URCls = KGPU::UR32RegClass;
  const TargetRegisterClass &PCls = KGPU::PREDRegClass;
  const TargetRegisterClass &UPCls = KGPU::UPREDRegClass;

  unsigned MaxR = 0;
  bool HasR = false;
  unsigned MaxUR = 0;
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      if (MI.isPseudo() || MI.isCopy())
        report_fatal_error(
            "KGPU: unexpanded pseudo or copy remains after register allocation "
            "in kernel '" +
                F.getName() + "'",
            false);
      switch (MI.getOpcode()) {
      case KGPU::NOP:
      case KGPU::EXIT:
      case KGPU::ULDC:
      case KGPU::S2R:
      case KGPU::S2UR:
      case KGPU::UR2R:
      case KGPU::R2UR:
      case KGPU::MOVI:
      case KGPU::MOVIU:
      case KGPU::MOVHI:
      case KGPU::UMOVI:
      case KGPU::UMOVHI:
      case KGPU::IADD3_R:
      case KGPU::IADD3_UR:
      case KGPU::IADDI:
      case KGPU::IMAD_RR:
      case KGPU::IMAD_UR:
      case KGPU::IMAD_RU:
      case KGPU::IMULI:
      case KGPU::IMNMX_R:
      case KGPU::IMNMX_UR:
      case KGPU::IMNMXI:
      case KGPU::SHF_R:
      case KGPU::SHF_UR:
      case KGPU::SHFI:
      case KGPU::LOP3:
      case KGPU::LOPI:
      case KGPU::PRMT_R:
      case KGPU::PRMT_UR:
      case KGPU::PRMTI:
      case KGPU::BITOP:
      case KGPU::ISETP_R:
      case KGPU::ISETP_UR:
      case KGPU::ISETPI:
      case KGPU::SEL_R:
      case KGPU::SEL_UR:
      case KGPU::UIADD3:
      case KGPU::UIADDI:
      case KGPU::UIMAD:
      case KGPU::UIMULI:
      case KGPU::ULOP3:
      case KGPU::ULOPI:
      case KGPU::UISETP:
      case KGPU::UISETPI:
      case KGPU::VOTEU:
      case KGPU::UMSK:
      case KGPU::BRA:
      case KGPU::VOTEU_R:
      case KGPU::FADD_R:
      case KGPU::FADD_UR:
      case KGPU::LDG:
      case KGPU::LDG_UR:
      case KGPU::STG:
      case KGPU::STG_UR:
        break;
      default:
        report_fatal_error("KGPU: unexpected instruction opcode " +
                               Twine(MI.getOpcode()) + " after selection",
                           false);
      }

      SmallVector<unsigned, 4> VectorSources;
      for (const MachineOperand &MO : MI.operands()) {
        if (MO.isFI())
          report_fatal_error(
              "KGPU: frame index remains after register allocation in kernel '" +
                  F.getName() + "'",
              false);
        if (!MO.isReg())
          continue;
        Register R = MO.getReg();
        if (!R)
          continue;
        if (R.isVirtual())
          report_fatal_error(
              "KGPU: virtual register remains after register allocation in "
              "kernel '" +
                  F.getName() + "'",
              false);
        MCRegister MR = R.asMCReg();
        unsigned Enc = MRI->getEncodingValue(MR);
        bool IsDef = MO.isDef();
        if (GPRCls.contains(MR)) {
          if (MR == KGPU::RZ) {
            if (IsDef)
              report_fatal_error(
                  "KGPU: final code defines reserved register RZ in kernel '" +
                      F.getName() + "'",
                  false);
          } else {
            MaxR = std::max(MaxR, Enc);
            HasR = true;
            if (!IsDef)
              VectorSources.push_back(Enc);
          }
        } else if (URCls.contains(MR)) {
          if (MR == KGPU::URZ) {
            if (IsDef)
              report_fatal_error(
                  "KGPU: final code defines reserved register URZ in kernel '" +
                      F.getName() + "'",
                  false);
          } else {
            MaxUR = std::max(MaxUR, Enc);
          }
        } else if (PCls.contains(MR)) {
          if (MR == KGPU::PT && IsDef)
            report_fatal_error(
                "KGPU: final code defines reserved predicate PT in kernel '" +
                    F.getName() + "'",
                false);
        } else if (UPCls.contains(MR)) {
          if (MR == KGPU::UPT && IsDef)
            report_fatal_error(
                "KGPU: final code defines reserved predicate UPT in kernel '" +
                    F.getName() + "'",
                false);
        } else {
          report_fatal_error("KGPU: unexpected physical register in final code",
                             false);
        }
      }

      // Three distinct vector source operands must not all fall into one
      // 4-bank group (encoding mod 4).
      if (VectorSources.size() >= 3) {
        unsigned BankCounts[4] = {0, 0, 0, 0};
        for (unsigned Enc : VectorSources)
          BankCounts[Enc % 4]++;
        if (BankCounts[0] >= 3 || BankCounts[1] >= 3 ||
            BankCounts[2] >= 3 || BankCounts[3] >= 3)
          report_fatal_error(
              "KGPU: triple-source same-bank register conflict in kernel '" +
                  F.getName() + "'",
              false);
      }
    }
  }

  if (MaxR > 126)
    report_fatal_error("KGPU: physical register R" + Twine(MaxR) +
                           " exceeds the C05 usable range R0..R126 in kernel '" +
                           F.getName() + "'",
                       false);
  if (MaxUR > 30)
    report_fatal_error("KGPU: physical register UR" + Twine(MaxUR) +
                           " exceeds UR0..UR30 in kernel '" + F.getName() + "'",
                       false);

  unsigned NeededRegs = HasR ? (MaxR + 1) : 1;
  CurrentRegs = ((NeededRegs + 7) / 8) * 8;
  if (CurrentRegs < 8)
    CurrentRegs = 8;
  if (CurrentRegs > 128)
    report_fatal_error("KGPU: resource overflow: kernel '" + F.getName() +
                           "' requires " + Twine(CurrentRegs) +
                           " registers (maximum 128 bytes/registers)",
                       false);

  CurrentWarps = getKGPUWarps(F);
  unsigned BlocksPerWarp = CurrentRegs / 8;
  if (CurrentWarps * BlocksPerWarp > 64)
    report_fatal_error(
        "KGPU: resource overflow: kernel '" + F.getName() + "' requests " +
            Twine(CurrentWarps) + " warps with " + Twine(CurrentRegs) +
            " registers/thread, exceeding 64 register blocks",
        false);
}

void KGPUAsmPrinter::emitFunctionBodyStart() {
  EmitCurrentKernel = false;
  MachineFunction &MF = *this->MF;
  const Function &F = MF.getFunction();
  const Function *Selected = getFirstKGPUFunction(*F.getParent());
  if (Selected != &F)
    return;
  if (EmittedAnyKernel)
    return;

  checkAndCollectResources(MF);
  StringRef Symbol = getKGPUKernelSymbol(F);
  writeLine(".entry " + Symbol);
  writeLine(".warps " + Twine(CurrentWarps));
  writeLine(".regs " + Twine(CurrentRegs));
  writeLine(".smem 0");
  EmitCurrentKernel = true;
  EmittedAnyKernel = true;
}

void KGPUAsmPrinter::emitFunctionBodyEnd() {
  if (!EmitCurrentKernel)
    return;
  writeLine(".endentry");
  EmitCurrentKernel = false;
}

std::string KGPUAsmPrinter::regName(Register R) const {
  MCRegister MR = R.asMCReg();
  unsigned Enc = TM.getMCRegisterInfo()->getEncodingValue(MR);
  if (KGPU::GPR32RegClass.contains(MR)) {
    if (MR == KGPU::RZ)
      return "RZ";
    return ("R" + Twine(Enc)).str();
  }
  if (KGPU::UR32RegClass.contains(MR)) {
    if (MR == KGPU::URZ)
      return "URZ";
    return ("UR" + Twine(Enc)).str();
  }
  if (KGPU::PREDRegClass.contains(MR)) {
    if (MR == KGPU::PT)
      return "PT";
    return ("P" + Twine(Enc)).str();
  }
  if (KGPU::UPREDRegClass.contains(MR)) {
    if (MR == KGPU::UPT)
      return "UPT";
    return ("UP" + Twine(Enc)).str();
  }
  report_fatal_error("KGPU: unknown register in raw printer", false);
}

void KGPUAsmPrinter::emitRawBranchOrVote(const MachineInstr *MI) {
  unsigned Op = MI->getOpcode();
  if (Op == KGPU::BRA) {
    const MachineBasicBlock *Parent = MI->getParent();
    int64_t Target = MI->getOperand(0).getImm();
    if (Parent && !Parent->succ_empty())
      Target = (*Parent->succ_begin())->getNumber();
    int64_t Sub = MI->getOperand(1).getImm();
    Register Guard = MI->getOperand(2).getReg();
    int64_t Inv = MI->getOperand(3).getImm();
    std::string S = "\t";
    if (Guard != KGPU::UPT || Inv)
      S += (Inv ? "@!" : "@") + regName(Guard) + " ";
    S += "BRA";
    if (Sub == 1)
      S += ".EMP";
    else if (Sub == 2)
      S += ".NEMP";
    S += " KBB" + std::to_string(Target);
    writeLine(S);
    return;
  }
  Register Dst = MI->getOperand(0).getReg();
  Register Up = MI->getOperand(1).getReg();
  Register Ps = MI->getOperand(2).getReg();
  int64_t Inv = MI->getOperand(3).getImm();
  int64_t Sub = MI->getOperand(4).getImm();
  Register Guard = MI->getOperand(5).getReg();
  int64_t GInv = MI->getOperand(6).getImm();
  std::string S = "\t";
  if (Guard != KGPU::UPT || GInv)
    S += (GInv ? "@!" : "@") + regName(Guard) + " ";
  S += "VOTEU";
  if (Sub == 1)
    S += ".ALL";
  else if (Sub == 2)
    S += ".EQ";
  S += " " + regName(Dst) + ", " + regName(Up) + ", ";
  if (Inv)
    S += "!";
  S += regName(Ps);
  writeLine(S);
}

void KGPUAsmPrinter::emitInstruction(const MachineInstr *MI) {
  if (!EmitCurrentKernel)
    return;
  if (MI->getOpcode() == KGPU::BRA || MI->getOpcode() == KGPU::VOTEU_R) {
    emitRawBranchOrVote(MI);
    return;
  }
  MCInst MCI;
  KGPUMCInstLower Lowerer(*this);
  Lowerer.lower(MI, MCI);

  std::string Text;
  raw_string_ostream OS(Text);
  KGPUInstPrinter Printer(*TM.getMCAsmInfo(), *TM.getMCInstrInfo(),
                          *TM.getMCRegisterInfo());
  Printer.printInst(&MCI, 0, "", *TM.getMCSubtargetInfo(), OS);
  OS.flush();
  if (!Text.empty() && Text[0] != '\t')
    Text = "\t" + Text;
  writeLine(Text);
}

} // end anonymous namespace

extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeKGPUAsmPrinter() {
  RegisterAsmPrinter<KGPUAsmPrinter> X(getTheKGPUTarget());
}
