//===-- KGPUInstPrinter.cpp - Convert KGPU MCInst to KASM syntax ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUInstPrinter.h"
#include "MCTargetDesc/KGPUInstCodec.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/Twine.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSymbol.h"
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

StringRef ulopName(int Sub) {
  switch (Sub) {
  case 0: return "AND";
  case 1: return "OR";
  case 2: return "XOR";
  case 3: return "SHL";
  case 4: return "SHR.U32";
  case 5: return "SHR.S32";
  case 8: return "UPOPC";
  case 9: return "UFLO";
  case 10: return "UCTZ";
  case 11: return "UBREV";
  default: return "";
  }
}

StringRef bitopName(int Sub) {
  switch (Sub) {
  case 0: return "POPC";
  case 1: return "FLO.U32";
  case 2: return "FLO.S32";
  case 3: return "BREV";
  case 4: return "CTZ";
  default: return "";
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
  case KGPU::MOVHI: return {"MOV.HI", 6};
  case KGPU::UMOVI: return {"UMOV.I", 6};
  case KGPU::UMOVHI: return {"UMOV.HI", 7};
  case KGPU::IADD3_R:
  case KGPU::IADD3_UR: return {"IADD3", 5};
  case KGPU::IADDI: return {"IADD.I", 6};
  case KGPU::IMAD_RR:
  case KGPU::IMAD_UR:
  case KGPU::IMAD_RU: return {"IMAD", 4};
  case KGPU::IMULI: return {"IMUL.I", 6};
  case KGPU::IMNMX_R:
  case KGPU::IMNMX_UR: return {"IMNMX", 5};
  case KGPU::IMNMXI: return {"IMNMX.I", 7};
  case KGPU::SHF_R:
  case KGPU::SHF_UR: return {"SHF", 3};
  case KGPU::SHFI: return {"SHF.I", 5};
  case KGPU::LOP3: return {"LOP3", 4};
  case KGPU::LOPI: return {"LOP.I", 5};
  case KGPU::PRMT_R:
  case KGPU::PRMT_UR: return {"PRMT", 4};
  case KGPU::PRMTI: return {"PRMT.I", 6};
  case KGPU::BITOP: return {"BITOP", 5};
  case KGPU::ISETP_R:
  case KGPU::ISETP_UR: return {"ISETP", 5};
  case KGPU::ISETPI: return {"ISETP.I", 7};
  case KGPU::SEL_R:
  case KGPU::SEL_UR: return {"SEL", 3};
  case KGPU::UIADD3: return {"UIADD3", 6};
  case KGPU::UIADDI: return {"UIADD.I", 7};
  case KGPU::UIMAD: return {"UIMAD", 5};
  case KGPU::UIMULI: return {"UIMUL.I", 7};
  case KGPU::ULOP3: return {"ULOP3", 5};
  case KGPU::ULOPI: return {"ULOP.I", 6};
  case KGPU::UISETP: return {"UISETP", 6};
  case KGPU::UISETPI: return {"UISETP.I", 8};
  case KGPU::VOTEU: return {"VOTEU", 5};
  case KGPU::UMSK: return {"UMSK", 4};
  case KGPU::FADD_R:
  case KGPU::FADD_UR: return {"FADD", 4};
  case KGPU::LDG: return {"LDG", 3};
  case KGPU::LDG_UR: return {"LDG.UR", 6};
  case KGPU::STG: return {"STG", 3};
  case KGPU::STG_UR: return {"STG.UR", 6};
  default: return {"", 0};
  }
}

std::string KGPUInstPrinter::formatMnemonic(const MCInst &MI) const {
  auto [Ptr, Len] = getMnemonic(MI);
  std::string S(Ptr ? StringRef(Ptr, Len).str() : std::string());
  auto App = [&](StringRef X) { S += "."; S += X; };
  auto ImmAt = [&](unsigned I) -> int64_t {
    return MI.getOperand(I).getImm();
  };
  switch (MI.getOpcode()) {
  case KGPU::SHF_R:
  case KGPU::SHF_UR: {
    int Mode = static_cast<int>((ImmAt(4) >> 1) & 3);
    if (Mode == 0) App("SHL");
    else if (Mode == 1) App("SHR.U32");
    else App("SHR.S32");
    break;
  }
  case KGPU::SHFI: {
    int Mode = static_cast<int>(ImmAt(3)) & 3;
    if (Mode == 1) App("SHR.U32");
    else if (Mode == 2) App("SHR.S32");
    break;
  }
  case KGPU::IADD3_R:
  case KGPU::IADD3_UR:
  case KGPU::UIADD3: {
    int64_t Sub = ImmAt(4);
    int Scale = static_cast<int>((Sub >> 4) & 3);
    if (Scale == 1) App("X2");
    else if (Scale == 2) App("X4");
    else if (Scale == 3) App("X16");
    break;
  }
  case KGPU::IADDI:
  case KGPU::UIADDI: {
    int64_t Sub = ImmAt(3);
    int Scale = static_cast<int>((Sub >> 1) & 3);
    if (Scale == 1) App("X2");
    else if (Scale == 2) App("X4");
    else if (Scale == 3) App("X16");
    break;
  }
  case KGPU::IMAD_RR:
  case KGPU::IMAD_UR:
  case KGPU::IMAD_RU: {
    int64_t Sub = ImmAt(4);
    if ((Sub >> 3) & 1) {
      S = "IDP4A";
      App((Sub >> 4) & 1 ? "U8" : "S8");
      App("S8");
    } else {
      if ((Sub >> 1) & 1) App("HI");
      if ((Sub >> 2) & 1) App("U32");
    }
    break;
  }
  case KGPU::UIMAD: {
    int64_t Sub = ImmAt(4);
    if ((Sub >> 1) & 1) App("HI");
    if ((Sub >> 2) & 1) App("U32");
    break;
  }
  case KGPU::IMULI:
  case KGPU::UIMULI: {
    int64_t Sub = ImmAt(3);
    if (Sub & 1) App("HI");
    if (Sub & 2) App("U32");
    break;
  }
  case KGPU::IMNMX_R:
  case KGPU::IMNMX_UR: {
    int64_t Sub = ImmAt(3);
    App((Sub & 2) ? "MAX" : "MIN");
    if (Sub & 4) App("U32");
    break;
  }
  case KGPU::IMNMXI: {
    int64_t Sub = ImmAt(3);
    App((Sub & 1) ? "MAX" : "MIN");
    if (Sub & 2) App("U32");
    break;
  }
  case KGPU::LOPI: {
    int64_t Sub = ImmAt(3);
    App(Sub == 1 ? "OR" : (Sub == 2 ? "XOR" : (Sub == 3 ? "AND_NOT" : "AND")));
    break;
  }
  case KGPU::ULOPI:
    App(ulopName(static_cast<int>(ImmAt(3))));
    break;
  case KGPU::BITOP:
    App(bitopName(static_cast<int>(ImmAt(2))));
    break;
  case KGPU::ISETP_R:
  case KGPU::ISETP_UR: {
    int64_t Sub = ImmAt(6);
    int64_t Comb = ImmAt(5);
    App(cmpName(static_cast<int>((Sub >> 1) & 7)));
    if (Sub & 16) App("U32");
    if (Comb == 1) App("OR");
    else if (Comb == 2) App("XOR");
    break;
  }
  case KGPU::ISETPI: {
    int64_t Sub = ImmAt(3);
    App(cmpName(static_cast<int>(Sub & 7)));
    if (Sub & 8) App("U32");
    break;
  }
  case KGPU::UISETP: {
    int64_t Sub = ImmAt(6);
    int64_t Comb = ImmAt(5);
    App(cmpName(static_cast<int>(Sub & 7)));
    if (Sub & 8) App("U32");
    if (Comb == 1) App("OR");
    else if (Comb == 2) App("XOR");
    break;
  }
  case KGPU::UISETPI: {
    int64_t Sub = ImmAt(3);
    App(cmpName(static_cast<int>(Sub & 7)));
    if (Sub & 8) App("U32");
    break;
  }
  case KGPU::UMOVI:
    if (ImmAt(2) & 1)
      S = "UMOV.HI";
    break;
  case KGPU::VOTEU: {
    int Mode = static_cast<int>(ImmAt(2));
    if (Mode == 1) App("ALL");
    else if (Mode == 2) App("EQ");
    break;
  }
  case KGPU::UMSK: {
    int Mode = static_cast<int>(ImmAt(3));
    App(Mode == 0 ? "AND" : (Mode == 1 ? "ELS" : "SET"));
    break;
  }
  case KGPU::LDG:
  case KGPU::LDG_UR:
  case KGPU::STG:
  case KGPU::STG_UR: {
    unsigned SizeIdx = (MI.getOpcode() == KGPU::LDG_UR ||
                        MI.getOpcode() == KGPU::STG_UR)
                           ? 4
                           : 3;
    int Size = static_cast<int>(ImmAt(SizeIdx));
    switch (Size & 7) {
    case 0: App("U8"); break;
    case 1: App("S8"); break;
    case 2: App("U16"); break;
    case 3: App("S16"); break;
    case 4: App("32"); break;
    case 5: App("64"); break;
    default: App("128"); break;
    }
    if (Size & 8) {
      if (MI.getOpcode() == KGPU::LDG || MI.getOpcode() == KGPU::LDG_UR)
        App("CG");
      else
        App("WT");
    }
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
  if (MI->getOpcode() == KGPU::RAW) {
    if (MI->getNumOperands() < 1 || !MI->getOperand(0).isImm()) {
      O << "<invalid raw instruction>";
      return;
    }
    uint64_t Word = static_cast<uint64_t>(MI->getOperand(0).getImm());
    KGPU::DecodedInst DI;
    std::string Err;
    if (!KGPU::decodeWord(Word, DI, Err)) {
      O << "<invalid>";
      return;
    }
    if (MI->getNumOperands() > 1 && MI->getOperand(1).isExpr()) {
      const MCExpr *E = MI->getOperand(1).getExpr();
      if (E->getKind() == MCExpr::SymbolRef) {
        const auto *SRE = static_cast<const MCSymbolRefExpr *>(E);
        DI.TargetSymbol = SRE->getSymbol().getName().str();
        DI.HasTargetSymbol = true;
      }
    }
    std::string Txt = KGPU::formatInst(DI, /*Exact=*/false);
    if (Txt.empty() || Txt[0] != '[') {
      if (DI.PredId == 7 && !DI.PredInv)
        O << "\t";
    }
    O << Txt;
    return;
  }
  unsigned N = MI->getNumOperands();
  if (N < 2)
    report_fatal_error("KGPU: malformed MC instruction (missing guard)", false);
  MCRegister Guard = MI->getOperand(N - 2).getReg();
  int64_t Inv = MI->getOperand(N - 1).getImm();
  bool NoGuard = (Guard == KGPU::PT || Guard == KGPU::UPT) && Inv == 0;
  if (!NoGuard) {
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
  auto PrintPred = [&](uint64_t Packed, bool Uniform) {
    if (Packed & 8)
      O << "!";
    unsigned Id = static_cast<unsigned>(Packed & 7);
    if (Id == 7)
      O << (Uniform ? "UPT" : "PT");
    else if (Uniform)
      O << "UP" << Id;
    else
      O << "P" << Id;
  };
  auto PrintPredReg = [&](unsigned RegIdx, unsigned InvIdx) {
    if (Imm(InvIdx) & 1)
      O << "!";
    printRegName(O, Reg(RegIdx));
  };
  auto PrintNegReg = [&](unsigned Idx, bool Neg) {
    if (Neg)
      O << "-";
    PrintReg(Idx);
  };
  auto PrintI16Imm = [&](unsigned Idx, bool Unsigned) {
    int64_t V = Imm(Idx);
    if (!Unsigned && (V & 0x8000))
      V -= 0x10000;
    O << V;
  };
  auto PrintI24Imm = [&](unsigned Idx, bool Unsigned) {
    uint64_t V = static_cast<uint64_t>(Imm(Idx)) & 0xffffff;
    if (!Unsigned && (V & 0x800000))
      O << static_cast<int64_t>(V) - (1LL << 24);
    else
      O << V;
  };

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
    O << "MOV.I ";
    PrintReg(0);
    O << ", ";
    PrintI24Imm(1, false);
    break;
  case KGPU::MOVIU:
    O << "MOV.I.U ";
    PrintReg(0);
    O << ", ";
    PrintI24Imm(1, true);
    break;
  case KGPU::MOVHI:
    O << "MOV.HI ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintI16Imm(2, true);
    break;
  case KGPU::UMOVI:
    O << ((Imm(2) & 1) ? "UMOV.HI " : "UMOV.I ");
    PrintReg(0);
    O << ", ";
    if (Imm(2) & 1)
      O << (Imm(1) & 0xffff);
    else
      PrintI24Imm(1, false);
    break;
  case KGPU::UMOVHI:
    O << "UMOV.HI ";
    PrintReg(0);
    O << ", ";
    O << (Imm(2) & 0xffff);
    break;
  case KGPU::IADD3_R:
  case KGPU::IADD3_UR: {
    uint64_t Sub = Imm(4);
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintNegReg(1, Sub & 2);
    O << ", ";
    PrintNegReg(2, Sub & 4);
    O << ", ";
    PrintNegReg(3, Sub & 8);
    break;
  }
  case KGPU::IADDI: {
    uint64_t Sub = Imm(3);
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintNegReg(1, Sub & 1);
    O << ", ";
    PrintI16Imm(2, false);
    break;
  }
  case KGPU::IMAD_RR:
  case KGPU::IMAD_UR:
  case KGPU::IMAD_RU:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintReg(3);
    break;
  case KGPU::IMULI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintI16Imm(2, (Imm(3) & 2) != 0);
    break;
  case KGPU::IMNMX_R:
  case KGPU::IMNMX_UR:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    break;
  case KGPU::IMNMXI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintI16Imm(2, false);
    break;
  case KGPU::SHF_R:
  case KGPU::SHF_UR: {
    uint64_t Sub = Imm(4);
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    if (Sub & 8) {
      O << ", ";
      PrintReg(3);
    }
    break;
  }
  case KGPU::SHFI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", " << (Imm(2) & 0x1f);
    break;
  case KGPU::LOP3:
  case KGPU::ULOP3:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintReg(3);
    O << ", " << (Imm(4) & 0xff);
    break;
  case KGPU::LOPI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", " << (Imm(2) & 0xffff);
    break;
  case KGPU::ULOPI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", " << (Imm(2) & 0xffff);
    break;
  case KGPU::PRMT_R:
  case KGPU::PRMT_UR:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintReg(3);
    break;
  case KGPU::PRMTI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", " << (Imm(2) & 0xffff);
    break;
  case KGPU::BITOP:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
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
    PrintPredReg(3, 4);
    break;
  case KGPU::ISETPI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintI16Imm(2, false);
    break;
  case KGPU::SEL_R:
  case KGPU::SEL_UR:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintPredReg(3, 4);
    break;
  case KGPU::UIADD3: {
    uint64_t Sub = Imm(4);
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintNegReg(1, Sub & 2);
    O << ", ";
    PrintNegReg(2, Sub & 4);
    O << ", ";
    PrintNegReg(3, Sub & 8);
    break;
  }
  case KGPU::UIADDI: {
    uint64_t Sub = Imm(3);
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintNegReg(1, Sub & 1);
    O << ", ";
    PrintI16Imm(2, false);
    break;
  }
  case KGPU::UIMAD:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintReg(3);
    break;
  case KGPU::UIMULI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintI16Imm(2, (Imm(3) & 2) != 0);
    break;
  case KGPU::UISETP:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintReg(2);
    O << ", ";
    PrintPredReg(3, 4);
    break;
  case KGPU::UISETPI:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    PrintReg(1);
    O << ", ";
    PrintI16Imm(2, (Imm(3) & 8) != 0);
    break;
  case KGPU::VOTEU: {
    uint64_t Packed = static_cast<uint64_t>(Imm(1)) & 0xffff;
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", ";
    unsigned Up = static_cast<unsigned>((Packed >> 4) & 7);
    if (Up == 7)
      O << "UPT";
    else
      O << "UP" << Up;
    O << ", ";
    PrintPred(Packed, false);
    break;
  }
  case KGPU::UMSK: {
    uint64_t Mode = Imm(3);
    O << formatMnemonic(*MI) << " ";
    if (Mode == 0) {
      PrintReg(0);
      O << ", ";
      PrintPred(static_cast<uint64_t>(Imm(2)), false);
    } else {
      PrintReg(1);
    }
    break;
  }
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
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", [";
    PrintReg(1);
    O << " + " << Imm(2) << "]";
    break;
  case KGPU::LDG_UR:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", [";
    PrintReg(1);
    O << " + ";
    PrintReg(2);
    O << " + " << Imm(3) << "]";
    break;
  case KGPU::STG:
    O << formatMnemonic(*MI) << " ";
    PrintReg(0);
    O << ", [";
    PrintReg(1);
    O << " + " << Imm(2) << "]";
    break;
  case KGPU::STG_UR:
    O << formatMnemonic(*MI) << " ";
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
