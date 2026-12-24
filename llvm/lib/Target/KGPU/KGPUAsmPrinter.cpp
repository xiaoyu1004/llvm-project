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
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include <array>
#include <string>

using namespace llvm;

namespace {

class KGPUAsmPrinter : public AsmPrinter {
  bool EmitCurrentKernel = false;
  unsigned CurrentWarps = 0;
  unsigned CurrentRegs = 0;
  bool EmittedAnyKernel = false;
  std::string LastDebugLoc;

  void checkAndCollectResources(MachineFunction &MF);
  void emitDebugLoc(const MachineInstr *MI);
  void writeLine(const Twine &S) { OutStreamer->emitRawText(S + "\n"); }
  std::string regName(Register R) const;
  void emitRawBranchOrVote(const MachineInstr *MI);
  void emitRawC09(const MachineInstr *MI);
  void emitRawC11(const MachineInstr *MI);
  void emitRawAsync(const MachineInstr *MI);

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
      case KGPU::LDG_SZ:
      case KGPU::LDG_W2:
      case KGPU::LDG_W4:
      case KGPU::STG_SZ:
      case KGPU::STG_W2:
      case KGPU::STG_W4:
      case KGPU::LDS_SZ:
      case KGPU::LDS_W2:
      case KGPU::LDS_W4:
      case KGPU::STS_SZ:
      case KGPU::STS_W2:
      case KGPU::STS_W4:
      case KGPU::SHFL_IDX:
      case KGPU::SHFL_XOR:
      case KGPU::SHFL_UP:
      case KGPU::SHFL_DN:
      case KGPU::BAR_SYNC:
      case KGPU::ATOM_RMW:
      case KGPU::MEMBAR:
      case KGPU::FP_FADD:
      case KGPU::FP_FMUL:
      case KGPU::FP_FFMA:
      case KGPU::FP_FMNMX:
      case KGPU::FP_FSETP:
      case KGPU::FP_FSETP_I:
      case KGPU::FP_F2BF2:
      case KGPU::FP_BF2F:
      case KGPU::FP_F2I:
      case KGPU::FP_I2F:
      case KGPU::FP_MUFU:
      case KGPU::MBAR_INIT:
      case KGPU::MBAR_ARRIVE:
      case KGPU::MBAR_WAIT:
      case KGPU::UTMA_LD:
      case KGPU::UTMA_ST:
      case KGPU::UMMA:
      case KGPU::SETMAXREG:
      case KGPU::LDTM32:
      case KGPU::STTM32:
      case KGPU::LDTM128:
      case KGPU::STTM128:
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
  uint64_t Shared = computeKGPUStaticSharedBytes(*F.getParent());
  if (Shared == UINT64_MAX)
    report_fatal_error("KGPU: shared memory allocation exceeds the 128 KiB "
                       "limit in kernel '" +
                           F.getName() + "'",
                       false);
  writeLine(".smem " + Twine(alignUpKGPUShared(Shared)));
  unsigned ScratchSlots = MF.getFrameInfo().getObjectIndexEnd();
  if (ScratchSlots != 0)
    writeLine(".scratch " + Twine(ScratchSlots));
  unsigned HiddenWords = ScratchSlots != 0 ? 2 : 0;
  if (F.hasFnAttribute("kgpu.uses.module.base") && HiddenWords == 0)
    HiddenWords = 1;
  if (HiddenWords != 0)
    writeLine(".hidden " + Twine(HiddenWords));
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
  if (Sub == 0)
    S += ".ANY";
  else if (Sub == 1)
    S += ".ALL";
  else if (Sub == 2)
    S += ".EQ";
  S += " " + regName(Dst) + ", " + regName(Up) + ", ";
  if (Inv)
    S += "!";
  S += regName(Ps);
  writeLine(S);
}

static const char *kgpuSizeSuffix(int64_t Size) {
  switch (Size & 7) {
  case 0: return "U8";
  case 1: return "S8";
  case 2: return "U16";
  case 3: return "S16";
  case 4: return "32";
  case 5: return "64";
  case 6: return "128";
  default: return "32";
  }
}

void KGPUAsmPrinter::emitRawC09(const MachineInstr *MI) {
  unsigned Op = MI->getOpcode();
  auto PrintGuard = [&](Register Guard, int64_t Inv) -> std::string {
    if (Guard == KGPU::UPT && !Inv)
      return "";
    if (Guard == KGPU::PT && !Inv)
      return "";
    if (Guard == KGPU::UPT)
      return "";
    return std::string(Inv ? "@!" : "@") + regName(Guard) + " ";
  };
  auto LoadStore = [&](bool IsLoad, bool IsShared) {
    std::string S = "	";
    bool Wide = (Op == KGPU::LDG_W2 || Op == KGPU::LDG_W4 ||
                 Op == KGPU::STG_W2 || Op == KGPU::STG_W4 ||
                 Op == KGPU::LDS_W2 || Op == KGPU::LDS_W4 ||
                 Op == KGPU::STS_W2 || Op == KGPU::STS_W4);
    if (Wide) {
      Register Base = MI->getOperand(0).getReg();
      int64_t Off = MI->getOperand(1).getImm();
      int64_t Size = MI->getOperand(2).getImm();
      Register Guard = MI->getOperand(3).getReg();
      int64_t Inv = MI->getOperand(4).getImm();
      S += PrintGuard(Guard, Inv);
      const char *M = IsLoad ? (IsShared ? "LDS" : "LDG")
                             : (IsShared ? "STS" : "STG");
      S += M;
      if (!IsShared && (Size & 8))
        S += IsLoad ? ".CG" : ".WT";
      S += ".";
      S += kgpuSizeSuffix(Size);
      S += IsLoad ? " R120, [" : " R120, [";
      S += regName(Base) + " + " + std::to_string(Off) + "]";
    } else {
      if (IsLoad) {
        Register Dst = MI->getOperand(0).getReg();
        Register Base = MI->getOperand(1).getReg();
        int64_t Off = MI->getOperand(2).getImm();
        int64_t Size = MI->getOperand(3).getImm();
        Register Guard = MI->getOperand(4).getReg();
        int64_t Inv = MI->getOperand(5).getImm();
        S += PrintGuard(Guard, Inv);
        S += IsShared ? "LDS" : "LDG";
        if (!IsShared && (Size & 8))
          S += ".CG";
        S += ".";
        S += kgpuSizeSuffix(Size);
        S += " " + regName(Dst) + ", [" + regName(Base) + " + " +
             std::to_string(Off) + "]";
      } else {
        Register Data = MI->getOperand(0).getReg();
        Register Base = MI->getOperand(1).getReg();
        int64_t Off = MI->getOperand(2).getImm();
        int64_t Size = MI->getOperand(3).getImm();
        Register Guard = MI->getOperand(4).getReg();
        int64_t Inv = MI->getOperand(5).getImm();
        S += PrintGuard(Guard, Inv);
        S += IsShared ? "STS" : "STG";
        if (!IsShared && (Size & 8))
          S += ".WT";
        S += ".";
        S += kgpuSizeSuffix(Size);
        S += " " + regName(Data) + ", [" + regName(Base) + " + " +
             std::to_string(Off) + "]";
      }
    }
    writeLine(S);
  };
  if (Op == KGPU::LDG_SZ || Op == KGPU::LDG_W2 || Op == KGPU::LDG_W4) {
    LoadStore(true, false);
    return;
  }
  if (Op == KGPU::STG_SZ || Op == KGPU::STG_W2 || Op == KGPU::STG_W4) {
    LoadStore(false, false);
    return;
  }
  if (Op == KGPU::LDS_SZ || Op == KGPU::LDS_W2 || Op == KGPU::LDS_W4) {
    LoadStore(true, true);
    return;
  }
  if (Op == KGPU::STS_SZ || Op == KGPU::STS_W2 || Op == KGPU::STS_W4) {
    LoadStore(false, true);
    return;
  }
  if (Op == KGPU::SHFL_IDX || Op == KGPU::SHFL_XOR || Op == KGPU::SHFL_UP ||
      Op == KGPU::SHFL_DN) {
    Register Dst = MI->getOperand(0).getReg();
    Register Src = MI->getOperand(1).getReg();
    Register Lane = MI->getOperand(2).getReg();
    Register Guard = MI->getOperand(3).getReg();
    int64_t Inv = MI->getOperand(4).getImm();
    const char *Mode = Op == KGPU::SHFL_IDX ? "IDX" :
                       (Op == KGPU::SHFL_XOR ? "XOR" :
                        (Op == KGPU::SHFL_UP ? "UP" : "DOWN"));
    std::string S = "\t";
    S += PrintGuard(Guard, Inv);
    S += "SHFL.";
    S += Mode;
    S += " " + regName(Dst) + ", " + regName(Src) + ", " + regName(Lane);
    writeLine(S);
    return;
  }
  if (Op == KGPU::BAR_SYNC) {
    int64_t Imm = MI->getOperand(0).getImm();
    Register Guard = MI->getOperand(1).getReg();
    int64_t Inv = MI->getOperand(2).getImm();
    std::string S = "\t";
    S += PrintGuard(Guard, Inv);
    S += "BAR.SYNC " + std::to_string(Imm & 7) + ", " +
         std::to_string((Imm >> 7) & 0xF);
    writeLine(S);
    return;
  }
  if (Op == KGPU::ATOM_RMW) {
    Register Dst = MI->getOperand(0).getReg();
    Register Addr = MI->getOperand(1).getReg();
    Register Val = MI->getOperand(2).getReg();
    int64_t Opc = MI->getOperand(3).getImm();
    Register Guard = MI->getOperand(4).getReg();
    int64_t Inv = MI->getOperand(5).getImm();
    static const char *Names[] = {"ADD.I32", "ADD.F32", "MIN.S32",
                                  "MAX.S32", "MIN.U32", "MAX.U32",
                                  "EXCH"};
    if (Opc < 0 || Opc > 6)
      report_fatal_error("KGPU: invalid ATOM opcode in raw printer", false);
    std::string S = "	";
    if (!(Guard == KGPU::PT && !Inv))
      S += std::string(Inv ? "@!" : "@") + regName(Guard) + " ";
    S += "ATOM.";
    S += Names[Opc];
    S += " " + regName(Dst) + ", " + regName(Addr) + ", " + regName(Val) +
         ", !URZ";
    writeLine(S);
    return;
  }
  if (Op == KGPU::MEMBAR) {
    int64_t Scope = MI->getOperand(0).getImm();
    Register Guard = MI->getOperand(1).getReg();
    int64_t Inv = MI->getOperand(2).getImm();
    std::string S = "	";
    if (!(Guard == KGPU::UPT && !Inv))
      S += std::string(Inv ? "@!" : "@") + regName(Guard) + " ";
    S += Scope ? "MEMBAR.GPU" : "MEMBAR.CTA";
    writeLine(S);
    return;
  }
}

void KGPUAsmPrinter::emitRawAsync(const MachineInstr *MI) {
  unsigned Op = MI->getOpcode();
  auto PrintGuard = [&](Register Guard, int64_t Inv) -> std::string {
    if ((Guard == KGPU::PT || Guard == KGPU::UPT) && Inv == 0)
      return "";
    return std::string(Inv ? "@!" : "@") + regName(Guard) + " ";
  };
  std::string S = "\t";
  if (Op == KGPU::MBAR_INIT) {
    int64_t Imm = MI->getOperand(0).getImm();
    S += PrintGuard(MI->getOperand(1).getReg(), MI->getOperand(2).getImm());
    S += "MBAR.INIT " + std::to_string(Imm & 7) + ", " +
         std::to_string((Imm >> 3) & 0x1FF);
  } else if (Op == KGPU::MBAR_ARRIVE) {
    int64_t Id = MI->getOperand(0).getImm();
    S += PrintGuard(MI->getOperand(1).getReg(), MI->getOperand(2).getImm());
    S += "MBAR.ARRIVE " + std::to_string(Id & 7);
  } else if (Op == KGPU::MBAR_WAIT) {
    int64_t Id = MI->getOperand(0).getImm();
    Register Phase = MI->getOperand(1).getReg();
    S += PrintGuard(MI->getOperand(2).getReg(), MI->getOperand(3).getImm());
    S += "MBAR.WAIT " + std::to_string(Id & 7) + ", " + regName(Phase);
  } else if (Op == KGPU::UTMA_LD || Op == KGPU::UTMA_ST) {
    int64_t Smem = MI->getOperand(0).getImm();
    Register Addr = MI->getOperand(1).getReg();
    Register Stride = MI->getOperand(2).getReg();
    Register Box = MI->getOperand(3).getReg();
    S += PrintGuard(MI->getOperand(4).getReg(), MI->getOperand(5).getImm());
    S += (Op == KGPU::UTMA_ST ? "UTMA.ST " : "UTMA.LD ");
    S += std::to_string(Smem & 0x7FF) + ", " + regName(Addr) + ", " +
         regName(Stride) + ", " + regName(Box);
  } else if (Op == KGPU::UMMA) {
    int64_t Tmem = MI->getOperand(0).getImm();
    int64_t RowA = MI->getOperand(1).getImm();
    int64_t RowB = MI->getOperand(2).getImm();
    int64_t Mbar = MI->getOperand(3).getImm();
    int64_t Flags = MI->getOperand(4).getImm();
    S += PrintGuard(MI->getOperand(5).getReg(), MI->getOperand(6).getImm());
    S += (Flags & 4) ? "UMMA.INT8" : "UMMA.BF16";
    if (Flags & 2)
      S += ".Z";
    S += " TMEM" + std::to_string(Tmem & 1) + ", " +
         std::to_string(RowA & 0x7FF) + ", " + std::to_string(RowB & 0x7FF);
    if (Flags & 1)
      S += ", MBAR" + std::to_string(Mbar & 7);
  } else if (Op == KGPU::SETMAXREG) {
    int64_t Target = MI->getOperand(0).getImm();
    int64_t Inc = MI->getOperand(1).getImm();
    S += PrintGuard(MI->getOperand(2).getReg(), MI->getOperand(3).getImm());
    S += Inc ? "SETMAXREG.INC " : "SETMAXREG.DEC ";
    S += std::to_string(Target & 0xFFFF);
  } else if (Op == KGPU::LDTM32 || Op == KGPU::STTM32) {
    bool Store = Op == KGPU::STTM32;
    Register Val = MI->getOperand(0).getReg();
    Register Base = MI->getOperand(1).getReg();
    int64_t Imm16 = MI->getOperand(2).getImm();
    S += PrintGuard(MI->getOperand(3).getReg(), MI->getOperand(4).getImm());
    S += Store ? "STTM.32 " : "LDTM.32 ";
    S += regName(Val) + ", [" + regName(Base) + " + " +
         std::to_string(Imm16 & 0xFFFF) + "]";
  } else if (Op == KGPU::LDTM128 || Op == KGPU::STTM128) {
    Register Coord = MI->getOperand(0).getReg();
    int64_t Imm16 = MI->getOperand(1).getImm();
    S += PrintGuard(MI->getOperand(2).getReg(), MI->getOperand(3).getImm());
    S += (Op == KGPU::STTM128 ? "STTM.128 R120, [" : "LDTM.128 R120, [");
    S += regName(Coord) + " + " + std::to_string(Imm16 & 0xFFFF) + "]";
  } else {
    report_fatal_error("KGPU: invalid async opcode in raw printer", false);
  }
  writeLine(S);
}

void KGPUAsmPrinter::emitRawC11(const MachineInstr *MI) {
  unsigned Op = MI->getOpcode();
  auto PrintGuard = [&](Register Guard, int64_t Inv) -> std::string {
    if (Guard == KGPU::PT && !Inv)
      return "";
    if (Guard == KGPU::UPT && !Inv)
      return "";
    return std::string(Inv ? "@!" : "@") + regName(Guard) + " ";
  };
  auto SwappedGuard = [&](Register Guard, int64_t Inv) -> std::string {
    // Raw C11 instructions carry a VGPR predicate guard.
    if ((Guard == KGPU::PT || Guard == KGPU::UPT) && Inv == 0)
      return "";
    return std::string(Inv ? "@!" : "@") + regName(Guard) + " ";
  };
  auto CmpName = [](unsigned C) -> const char * {
    static const char *Names[] = {"LT", "LE", "EQ", "NE",
                                  "GT", "GE", "NUM", "NAN"};
    return C < 8 ? Names[C] : "EQ";
  };
  auto RegTok = [&](Register R, bool Neg, bool Abs) -> std::string {
    if (!Neg && !Abs)
      return regName(R);
    std::string T;
    if (Neg)
      T += "-";
    if (Abs)
      T += "|";
    T += regName(R);
    if (Abs)
      T += "|";
    return T;
  };
  if (Op == KGPU::FP_FADD || Op == KGPU::FP_FMUL) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    Register B = MI->getOperand(2).getReg();
    int64_t Sub = MI->getOperand(3).getImm();
    Register Guard = MI->getOperand(4).getReg();
    int64_t Inv = MI->getOperand(5).getImm();
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += Op == KGPU::FP_FADD ? "FADD " : "FMUL ";
    S += regName(Dst) + ", ";
    S += RegTok(A, (Sub & 2) != 0, (Sub & 16) != 0) + ", ";
    S += RegTok(B, (Sub & 8) != 0, Op == KGPU::FP_FMUL && (Sub & 32) != 0);
    writeLine(S);
    return;
  }
  if (Op == KGPU::FP_FFMA) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    Register B = MI->getOperand(2).getReg();
    Register C = MI->getOperand(3).getReg();
    int64_t Sub = MI->getOperand(4).getImm();
    Register Guard = MI->getOperand(5).getReg();
    int64_t Inv = MI->getOperand(6).getImm();
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += "FFMA " + regName(Dst) + ", ";
    S += RegTok(A, (Sub & 2) != 0, (Sub & 16) != 0) + ", ";
    S += RegTok(B, (Sub & 4) != 0, false) + ", ";
    S += RegTok(C, (Sub & 8) != 0, false);
    writeLine(S);
    return;
  }
  if (Op == KGPU::FP_FMNMX) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    Register B = MI->getOperand(2).getReg();
    int64_t Sub = MI->getOperand(3).getImm();
    Register Guard = MI->getOperand(4).getReg();
    int64_t Inv = MI->getOperand(5).getImm();
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += (Sub & 2) ? "FMNMX.MAX " : "FMNMX.MIN ";
    S += regName(Dst) + ", " + regName(A) + ", " + regName(B);
    writeLine(S);
    return;
  }
  if (Op == KGPU::FP_FSETP) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    Register B = MI->getOperand(2).getReg();
    int64_t Sub = MI->getOperand(3).getImm();
    Register Guard = MI->getOperand(4).getReg();
    int64_t Inv = MI->getOperand(5).getImm();
    unsigned Cmp = static_cast<unsigned>((Sub >> 1) & 7);
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += "FSETP.";
    S += CmpName(Cmp);
    S += " " + regName(Dst) + ", " + regName(A) + ", " + regName(B) + ", PT";
    writeLine(S);
    return;
  }
  if (Op == KGPU::FP_FSETP_I) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    int64_t Imm = static_cast<int16_t>(MI->getOperand(2).getImm() & 0xffff);
    int64_t Sub = MI->getOperand(3).getImm();
    Register Guard = MI->getOperand(4).getReg();
    int64_t Inv = MI->getOperand(5).getImm();
    unsigned Cmp = static_cast<unsigned>(Sub & 7);
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += "FSETP.";
    S += CmpName(Cmp);
    S += ".I ";
    S += regName(Dst) + ", " + regName(A) + ", " +
         std::to_string(static_cast<int64_t>(Imm));
    writeLine(S);
    return;
  }
  if (Op == KGPU::FP_F2BF2) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    Register B = MI->getOperand(2).getReg();
    Register Guard = MI->getOperand(3).getReg();
    int64_t Inv = MI->getOperand(4).getImm();
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += "F2BF2 " + regName(Dst) + ", " + regName(A) + ", " + regName(B);
    writeLine(S);
    return;
  }
  if (Op == KGPU::FP_BF2F) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    int64_t Sub = MI->getOperand(2).getImm();
    Register Guard = MI->getOperand(3).getReg();
    int64_t Inv = MI->getOperand(4).getImm();
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += (Sub & 1) ? "BF2F.HI " : "BF2F.LO ";
    S += regName(Dst) + ", " + regName(A);
    writeLine(S);
    return;
  }
  if (Op == KGPU::FP_F2I) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    int64_t Sub = MI->getOperand(2).getImm();
    Register Guard = MI->getOperand(3).getReg();
    int64_t Inv = MI->getOperand(4).getImm();
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += (Sub & 1) ? "F2I.U32." : "F2I.S32.";
    S += (Sub & 2) ? "RTZ " : "RNE ";
    S += regName(Dst) + ", " + regName(A);
    writeLine(S);
    return;
  }
  if (Op == KGPU::FP_I2F) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    int64_t Sub = MI->getOperand(2).getImm();
    Register Guard = MI->getOperand(3).getReg();
    int64_t Inv = MI->getOperand(4).getImm();
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += (Sub & 1) ? "I2F.U32 " : "I2F.S32 ";
    S += regName(Dst) + ", " + regName(A);
    writeLine(S);
    return;
  }
  if (Op == KGPU::FP_MUFU) {
    Register Dst = MI->getOperand(0).getReg();
    Register A = MI->getOperand(1).getReg();
    int64_t Sub = MI->getOperand(2).getImm();
    Register Guard = MI->getOperand(3).getReg();
    int64_t Inv = MI->getOperand(4).getImm();
    static const char *Names[] = {"EX2", "LG2", "RCP", "RSQ",
                                  "TANH", "SIN", "COS"};
    if (Sub < 0 || Sub > 6)
      report_fatal_error("KGPU: invalid MUFU opcode in raw printer", false);
    std::string S = "\t";
    S += SwappedGuard(Guard, Inv);
    S += "MUFU.";
    S += Names[Sub];
    S += " " + regName(Dst) + ", " + regName(A);
    writeLine(S);
    return;
  }
  report_fatal_error("KGPU: unsupported C11 raw instruction", false);
}

void KGPUAsmPrinter::emitDebugLoc(const MachineInstr *MI) {
  const DebugLoc &DL = MI->getDebugLoc();
  if (!DL)
    return;
  const DILocation *Loc = DL.get();
  std::string Key;
  raw_string_ostream OS(Key);
  OS << Loc->getFilename() << '\t' << Loc->getLine() << '\t'
     << Loc->getColumn() << '\t';
  bool FirstInline = true;
  for (const DILocation *IA = Loc->getInlinedAt(); IA;
       IA = IA->getInlinedAt()) {
    if (!FirstInline)
      OS << ';';
    FirstInline = false;
    OS << IA->getFilename() << '@' << IA->getLine() << ':' << IA->getColumn();
  }
  OS.flush();
  if (Key == LastDebugLoc)
    return;
  LastDebugLoc = Key;
  writeLine(".loc " + Key);
}

void KGPUAsmPrinter::emitInstruction(const MachineInstr *MI) {
  if (!EmitCurrentKernel)
    return;
  emitDebugLoc(MI);
  if (MI->getOpcode() == KGPU::BRA || MI->getOpcode() == KGPU::VOTEU_R) {
    emitRawBranchOrVote(MI);
    return;
  }
  switch (MI->getOpcode()) {
  case KGPU::LDG_SZ:
  case KGPU::LDG_W2:
  case KGPU::LDG_W4:
  case KGPU::STG_SZ:
  case KGPU::STG_W2:
  case KGPU::STG_W4:
  case KGPU::LDS_SZ:
  case KGPU::LDS_W2:
  case KGPU::LDS_W4:
  case KGPU::STS_SZ:
  case KGPU::STS_W2:
  case KGPU::STS_W4:
  case KGPU::SHFL_IDX:
  case KGPU::SHFL_XOR:
  case KGPU::SHFL_UP:
  case KGPU::SHFL_DN:
  case KGPU::BAR_SYNC:
  case KGPU::ATOM_RMW:
  case KGPU::MEMBAR:
    emitRawC09(MI);
    return;
  case KGPU::MBAR_INIT:
  case KGPU::MBAR_ARRIVE:
  case KGPU::MBAR_WAIT:
  case KGPU::UTMA_LD:
  case KGPU::UTMA_ST:
  case KGPU::UMMA:
  case KGPU::SETMAXREG:
  case KGPU::LDTM32:
  case KGPU::STTM32:
  case KGPU::LDTM128:
  case KGPU::STTM128:
    emitRawAsync(MI);
    return;
  case KGPU::FP_FADD:
  case KGPU::FP_FMUL:
  case KGPU::FP_FFMA:
  case KGPU::FP_FMNMX:
  case KGPU::FP_FSETP:
  case KGPU::FP_FSETP_I:
  case KGPU::FP_F2BF2:
  case KGPU::FP_BF2F:
  case KGPU::FP_F2I:
  case KGPU::FP_I2F:
  case KGPU::FP_MUFU:
    emitRawC11(MI);
    return;
  default:
    break;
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
