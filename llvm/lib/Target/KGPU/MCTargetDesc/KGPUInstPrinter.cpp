//===-- KGPUInstPrinter.cpp - Convert KGPU MCInst to KASM syntax ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUInstPrinter.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/Twine.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include <string>

using namespace llvm;

namespace {

StringRef srName(int Id) {
  switch (Id) {
  case 0x00: return "SR_LANEID";
  case 0x01: return "SR_WARPID";
  case 0x02: return "SR_CTAID_X";
  case 0x03: return "SR_CTAID_Y";
  case 0x04: return "SR_CTAID_Z";
  case 0x05: return "SR_TID_X";
  case 0x06: return "SR_SMID";
  case 0x07: return "SR_HW_WARP_SLOT";
  case 0x08: return "SR_AMASK";
  case 0x09: return "SR_CLOCK_LO";
  case 0x0A: return "SR_CLOCK_HI";
  case 0x0B: return "SR_TC_ROW";
  case 0x0C: return "SR_TC_COL";
  default: return "";
  }
}

StringRef cmpName(int Cmp) {
  switch (Cmp & 7) {
  case 0: return "LT";
  case 1: return "LE";
  case 2: return "EQ";
  case 3: return "NE";
  case 4: return "GT";
  case 5: return "GE";
  case 6: return "NUM";
  default: return "NAN";
  }
}

} // namespace

std::pair<const char *, uint64_t>
KGPUInstPrinter::getMnemonic(const MCInst &MI) const {
  switch (MI.getOpcode()) {
  case KGPU::NOP: return {"nop", 3};
  case KGPU::EXIT: return {"exit", 4};
  case KGPU::ULDC: return {"ULDC", 4};
  case KGPU::S2R: return {"S2R", 3};
  case KGPU::S2UR: return {"S2UR", 4};
  case KGPU::UR2R: return {"UR2R", 4};
  case KGPU::R2UR: return {"R2UR", 4};
  case KGPU::MOVI: return {"MOV.I", 5};
  case KGPU::MOVIU: return {"MOV.I.U", 7};
  case KGPU::IADD3_R:
  case KGPU::IADD3_UR: return {"IADD3", 5};
  case KGPU::UIADD3: return {"UIADD3", 6};
  case KGPU::UIMAD: return {"UIMAD", 5};
  case KGPU::SHFI: return {"SHF.I", 5};
  case KGPU::ISETP_R:
  case KGPU::ISETP_UR: return {"ISETP", 5};
  case KGPU::FADD_R:
  case KGPU::FADD_UR: return {"FADD", 4};
  case KGPU::LDG: return {"LDG.32", 6};
  case KGPU::LDG_UR: return {"LDG.UR.32", 9};
  case KGPU::STG: return {"STG.32", 6};
  case KGPU::STG_UR: return {"STG.UR.32", 9};
  default: return {"", 0};
  }
}

std::string KGPUInstPrinter::formatMnemonic(const MCInst &MI) const {
  auto [Ptr, Len] = getMnemonic(MI);
  std::string S(Ptr ? StringRef(Ptr, Len).str() : std::string());
  switch (MI.getOpcode()) {
  case KGPU::SHFI: {
    int Mode = static_cast<int>(MI.getOperand(3).getImm()) & 3;
    if (Mode == 1)
      S += ".SHR.U32";
    else if (Mode == 2)
      S += ".SHR.S32";
    break;
  }
  case KGPU::ISETP_R:
  case KGPU::ISETP_UR: {
    int Cmp = static_cast<int>(MI.getOperand(4).getImm()) & 7;
    bool Uns = (MI.getOperand(5).getImm() & 1) != 0;
    S += ".";
    S += cmpName(Cmp);
    if (Uns)
      S += ".U32";
    break;
  }
  default:
    break;
  }
  return S;
}

void KGPUInstPrinter::printInst(const MCInst *MI, uint64_t Address,
                                StringRef Annot, const MCSubtargetInfo &STI,
                                raw_ostream &O) {
  unsigned N = MI->getNumOperands();
  if (N < 2)
    report_fatal_error("KGPU: malformed MC instruction (missing guard)", false);
  MCRegister Guard = MI->getOperand(N - 2).getReg();
  int64_t Inv = MI->getOperand(N - 1).getImm();
  if (Guard != KGPU::PT || Inv != 0) {
    O << "@";
    if (Inv & 1)
      O << "!";
    printRegName(O, Guard);
    O << " ";
  } else {
    O << "\t";
  }

  auto Reg = [&](unsigned Idx) -> MCRegister {
    return MI->getOperand(Idx).getReg();
  };
  auto Imm = [&](unsigned Idx) -> int64_t {
    return MI->getOperand(Idx).getImm();
  };
  auto PrintReg = [&](unsigned Idx) { printRegName(O, Reg(Idx)); };

  switch (MI->getOpcode()) {
  case KGPU::NOP:
    O << "nop";
    break;
  case KGPU::EXIT:
    O << "exit";
    break;
  case KGPU::ULDC:
    O << "ULDC ";
    PrintReg(0);
    O << ", [";
    PrintReg(1);
    O << " + " << Imm(2) << "]";
    break;
  case KGPU::S2R:
    O << "S2R ";
    PrintReg(0);
    O << ", " << srName(static_cast<int>(Imm(1)));
    break;
  case KGPU::S2UR:
    O << "S2UR ";
    PrintReg(0);
    O << ", " << srName(static_cast<int>(Imm(1)));
    break;
  case KGPU::UR2R:
    O << "UR2R ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    break;
  case KGPU::R2UR:
    O << "R2UR ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    break;
  case KGPU::MOVI:
  case KGPU::MOVIU:
    O << (MI->getOpcode() == KGPU::MOVIU ? "MOV.I.U " : "MOV.I ");
    PrintReg(0);
    O << ", " << Imm(1);
    break;
  case KGPU::IADD3_R:
  case KGPU::IADD3_UR:
    O << "IADD3 ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintReg(3);
    break;
  case KGPU::UIADD3:
    O << "UIADD3 ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintReg(3);
    break;
  case KGPU::UIMAD:
    O << "UIMAD ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintReg(3);
    break;
  case KGPU::SHFI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", " << Imm(2);
    break;
  case KGPU::ISETP_R:
  case KGPU::ISETP_UR:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintReg(3);
    break;
  case KGPU::FADD_R:
  case KGPU::FADD_UR:
    O << "FADD ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    break;
  case KGPU::LDG:
    O << "LDG.32 ";
    PrintReg(0);
    O << ", [";
    PrintReg(1);
    O << " + " << Imm(2) << "]";
    break;
  case KGPU::LDG_UR:
    O << "LDG.UR.32 ";
    PrintReg(0);
    O << ", [";
    PrintReg(1);
    O << " + ";
    PrintReg(2);
    O << " + " << Imm(3) << "]";
    break;
  case KGPU::STG:
    O << "STG.32 ";
    PrintReg(0);
    O << ", [";
    PrintReg(1);
    O << " + " << Imm(2) << "]";
    break;
  case KGPU::STG_UR:
    O << "STG.UR.32 ";
    PrintReg(0);
    O << ", [";
    PrintReg(1);
    O << " + ";
    PrintReg(2);
    O << " + " << Imm(3) << "]";
    break;
  default:
    report_fatal_error("KGPU: cannot print unknown MC opcode " +
                           Twine(MI->getOpcode()),
                       false);
  }
  printAnnotation(O, Annot);
}

void KGPUInstPrinter::printRegName(raw_ostream &OS, MCRegister Reg) {
  if (Reg == KGPU::RZ) {
    OS << "RZ";
    return;
  }
  if (Reg == KGPU::URZ) {
    OS << "URZ";
    return;
  }
  if (Reg == KGPU::PT) {
    OS << "PT";
    return;
  }
  if (Reg == KGPU::UPT) {
    OS << "UPT";
    return;
  }
  unsigned Enc = MRI.getEncodingValue(Reg);
  if (MRI.getRegClass(KGPU::GPR32RegClassID).contains(Reg)) {
    OS << 'R' << Enc;
    return;
  }
  if (MRI.getRegClass(KGPU::UR32RegClassID).contains(Reg)) {
    OS << "UR" << Enc;
    return;
  }
  if (MRI.getRegClass(KGPU::PREDRegClassID).contains(Reg)) {
    OS << 'P' << Enc;
    return;
  }
  if (MRI.getRegClass(KGPU::UPREDRegClassID).contains(Reg)) {
    OS << "UP" << Enc;
    return;
  }
  OS << "R" << Enc;
}
