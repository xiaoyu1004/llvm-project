//===-- KGPUAsmParser.cpp - Parse K-GPU assembly to MCInst ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "TargetInfo/KGPUTargetInfo.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCParser/MCAsmLexer.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCParsedAsmOperand.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/SMLoc.h"
#include <memory>
#include <optional>

using namespace llvm;

namespace {

struct KGPUOperand : public MCParsedAsmOperand {
  SMLoc StartLoc, EndLoc;
  StringRef Token;

  explicit KGPUOperand(StringRef Tok, SMLoc L) : StartLoc(L), EndLoc(L), Token(Tok) {}

  SMLoc getStartLoc() const override { return StartLoc; }
  SMLoc getEndLoc() const override { return EndLoc; }
  bool isReg() const override { return false; }
  bool isImm() const override { return false; }
  bool isMem() const override { return false; }
  bool isToken() const override { return true; }
  MCRegister getReg() const override { return 0; }
  void print(raw_ostream &OS) const override { OS << "token:" << Token; }
};

bool lookupReg(StringRef Name, MCRegister &Reg) {
  StringRef U = Name.upper();
  if (U == "RZ") {
    Reg = KGPU::RZ;
    return true;
  }
  if (U == "URZ") {
    Reg = KGPU::URZ;
    return true;
  }
  if (U == "PT") {
    Reg = KGPU::PT;
    return true;
  }
  if (U == "UPT") {
    Reg = KGPU::UPT;
    return true;
  }
  auto ParseNum = [](StringRef Prefix, StringRef S, unsigned &N) -> bool {
    if (!S.starts_with(Prefix))
      return false;
    StringRef Rest = S.drop_front(Prefix.size());
    if (Rest.empty())
      return false;
    unsigned V = 0;
    if (Rest.getAsInteger(10, V))
      return false;
    N = V;
    return true;
  };
  unsigned N = 0;
  if (ParseNum("UR", U, N)) {
    if (N < 31) {
      Reg = static_cast<MCRegister>(KGPU::UR0 + N);
      return true;
    }
    if (N == 31) {
      Reg = KGPU::URZ;
      return true;
    }
    return false;
  }
  if (ParseNum("UP", U, N)) {
    if (N < 7) {
      Reg = static_cast<MCRegister>(KGPU::UP0 + N);
      return true;
    }
    if (N == 7) {
      Reg = KGPU::UPT;
      return true;
    }
    return false;
  }
  if (ParseNum("R", U, N)) {
    if (N < 127) {
      Reg = static_cast<MCRegister>(KGPU::R0 + N);
      return true;
    }
    if (N == 127) {
      Reg = KGPU::RZ;
      return true;
    }
    return false;
  }
  if (ParseNum("P", U, N)) {
    if (N < 7) {
      Reg = static_cast<MCRegister>(KGPU::P0 + N);
      return true;
    }
    if (N == 7) {
      Reg = KGPU::PT;
      return true;
    }
    return false;
  }
  return false;
}

bool lookupSR(StringRef Name, unsigned &Id) {
  StringRef U = Name.upper();
  if (U == "SR_LANEID") { Id = 0x00; return true; }
  if (U == "SR_WARPID") { Id = 0x01; return true; }
  if (U == "SR_CTAID_X") { Id = 0x02; return true; }
  if (U == "SR_CTAID_Y") { Id = 0x03; return true; }
  if (U == "SR_CTAID_Z") { Id = 0x04; return true; }
  if (U == "SR_TID_X") { Id = 0x05; return true; }
  if (U == "SR_SMID") { Id = 0x06; return true; }
  if (U == "SR_HW_WARP_SLOT") { Id = 0x07; return true; }
  if (U == "SR_AMASK") { Id = 0x08; return true; }
  if (U == "SR_CLOCK_LO") { Id = 0x09; return true; }
  if (U == "SR_CLOCK_HI") { Id = 0x0A; return true; }
  if (U == "SR_TC_ROW") { Id = 0x0B; return true; }
  if (U == "SR_TC_COL") { Id = 0x0C; return true; }
  return false;
}

class KGPUAsmParser : public MCTargetAsmParser {
  MCAsmParser &Parser;
  const MCSubtargetInfo &SubtargetInfo;
  const MCRegisterInfo *MRI = nullptr;
  MCInst Pending;
  bool PendingValid = false;
  bool ParseError = false;

  void convertToMapAndConstraints(unsigned Kind,
                                  const OperandVector &Operands) override {}
  bool parseInstruction(ParseInstructionInfo &Info, StringRef Name,
                        SMLoc NameLoc, OperandVector &Operands) override;
  bool parseRegister(MCRegister &Reg, SMLoc &StartLoc, SMLoc &EndLoc) override;
  ParseStatus tryParseRegister(MCRegister &Reg, SMLoc &StartLoc,
                               SMLoc &EndLoc) override;
  bool matchAndEmitInstruction(SMLoc IdLoc, unsigned &Opcode,
                               OperandVector &Operands, MCStreamer &Out,
                               uint64_t &ErrorInfo,
                               bool MatchingInlineAsm) override;

  bool parseReg(MCRegister &R);
  bool parseImm(int64_t &V);
  bool parseSR(unsigned &Sr);
  bool expectComma();
  struct MemOp {
    MCRegister Base;
    std::optional<MCRegister> Index;
    int64_t Offset = 0;
    bool HasOffset = false;
  };
  bool parseMem(MemOp &M);
  bool parseActualInstruction(StringRef Name, SMLoc Loc, MCRegister Guard,
                              int64_t GuardInv);

public:
  KGPUAsmParser(const MCSubtargetInfo &STI, MCAsmParser &Parser,
                const MCInstrInfo &MII, const MCTargetOptions &Options)
      : MCTargetAsmParser(Options, STI, MII), Parser(Parser),
        SubtargetInfo(STI), MRI(Parser.getContext().getRegisterInfo()) {}
};

bool KGPUAsmParser::parseReg(MCRegister &R) {
  if (Parser.getTok().isNot(AsmToken::Identifier))
    return false;
  if (!lookupReg(Parser.getTok().getString(), R))
    return false;
  Parser.Lex();
  return true;
}

bool KGPUAsmParser::parseImm(int64_t &V) {
  bool Neg = false;
  if (Parser.getTok().is(AsmToken::Minus)) {
    Neg = true;
    Parser.Lex();
  } else if (Parser.getTok().is(AsmToken::Plus)) {
    Parser.Lex();
  }
  if (Parser.getTok().isNot(AsmToken::Integer) &&
      Parser.getTok().isNot(AsmToken::Identifier))
    return false;
  StringRef S = Parser.getTok().getString();
  uint64_t Raw = 0;
  if (S.getAsInteger(0, Raw))
    return false;
  V = Neg ? -static_cast<int64_t>(Raw) : static_cast<int64_t>(Raw);
  Parser.Lex();
  return true;
}

bool KGPUAsmParser::parseSR(unsigned &Sr) {
  if (Parser.getTok().isNot(AsmToken::Identifier))
    return false;
  if (!lookupSR(Parser.getTok().getString(), Sr))
    return false;
  Parser.Lex();
  return true;
}

bool KGPUAsmParser::expectComma() {
  if (!Parser.getTok().is(AsmToken::Comma))
    return false;
  Parser.Lex();
  return true;
}

bool KGPUAsmParser::parseMem(MemOp &M) {
  if (!Parser.getTok().is(AsmToken::LBrac))
    return false;
  Parser.Lex();
  if (!parseReg(M.Base))
    return false;
  while (Parser.getTok().is(AsmToken::Plus) ||
         Parser.getTok().is(AsmToken::Minus)) {
    bool IsMinus = Parser.getTok().is(AsmToken::Minus);
    Parser.Lex();
    MCRegister R;
    if (!IsMinus && Parser.getTok().is(AsmToken::Identifier) &&
        lookupReg(Parser.getTok().getString(), R)) {
      if (M.Index)
        return false;
      M.Index = R;
      Parser.Lex();
      continue;
    }
    int64_t V = 0;
    if (IsMinus) {
      if (!Parser.getTok().is(AsmToken::Integer) &&
          !Parser.getTok().is(AsmToken::Identifier))
        return false;
      StringRef S = Parser.getTok().getString();
      uint64_t Raw = 0;
      if (S.getAsInteger(0, Raw))
        return false;
      V = -static_cast<int64_t>(Raw);
      Parser.Lex();
    } else {
      if (!parseImm(V))
        return false;
    }
    if (M.HasOffset)
      return false;
    M.Offset = V;
    M.HasOffset = true;
  }
  if (!Parser.getTok().is(AsmToken::RBrac))
    return false;
  Parser.Lex();
  return true;
}

bool KGPUAsmParser::parseActualInstruction(StringRef Name, SMLoc Loc,
                                           MCRegister Guard,
                                           int64_t GuardInv) {
  SmallVector<StringRef, 6> Parts;
  Name.split(Parts, '.', -1, /*KeepEmpty=*/false);
  if (Parts.empty()) {
    ParseError = true;
    Error(Loc, "unrecognized instruction mnemonic");
    return false;
  }
  std::string BaseOwned = Parts[0].upper();
  StringRef Base = BaseOwned;
  SmallVector<std::string, 5> Mods;
  for (unsigned I = 1; I < Parts.size(); ++I)
    Mods.push_back(Parts[I].upper());
  auto HasMod = [&](StringRef M) {
    for (const std::string &S : Mods)
      if (StringRef(S) == M)
        return true;
    return false;
  };
  auto IsUR = [&](MCRegister R) {
    return MRI->getRegClass(KGPU::UR32RegClassID).contains(R);
  };
  auto IsGPR = [&](MCRegister R) {
    return MRI->getRegClass(KGPU::GPR32RegClassID).contains(R);
  };
  auto IsPRED = [&](MCRegister R) {
    return MRI->getRegClass(KGPU::PREDRegClassID).contains(R);
  };

  Pending.clear();

  if (Base == "NOP") {
    if (!Mods.empty())
      return false;
    Pending.setOpcode(KGPU::NOP);
  } else if (Base == "EXIT") {
    if (!Mods.empty())
      return false;
    Pending.setOpcode(KGPU::EXIT);
  } else if (Base == "ULDC") {
    MCRegister Dst, BaseR;
    MemOp M;
    if (!parseReg(Dst) || !IsUR(Dst) || !expectComma() || !parseMem(M))
      return false;
    BaseR = M.Base;
    if (!IsUR(BaseR) || M.Index || M.Offset < 0 || M.Offset > 0x3ff)
      return false;
    Pending.setOpcode(KGPU::ULDC);
    Pending.addOperand(MCOperand::createReg(Dst));
    Pending.addOperand(MCOperand::createReg(BaseR));
    Pending.addOperand(MCOperand::createImm(M.Offset));
  } else if (Base == "S2R" || Base == "S2UR") {
    MCRegister Dst;
    unsigned Sr = 0;
    if (!parseReg(Dst) || !expectComma() || !parseSR(Sr))
      return false;
    if (Base == "S2R") {
      if (!IsGPR(Dst))
        return false;
      Pending.setOpcode(KGPU::S2R);
    } else {
      if (!IsUR(Dst))
        return false;
      Pending.setOpcode(KGPU::S2UR);
    }
    Pending.addOperand(MCOperand::createReg(Dst));
    Pending.addOperand(MCOperand::createImm(Sr));
  } else if (Base == "UR2R" || Base == "R2UR") {
    MCRegister Dst, Src;
    if (!parseReg(Dst) || !expectComma() || !parseReg(Src))
      return false;
    if (Base == "UR2R") {
      if (!IsGPR(Dst) || !IsUR(Src))
        return false;
      Pending.setOpcode(KGPU::UR2R);
    } else {
      if (!IsUR(Dst) || !IsGPR(Src))
        return false;
      Pending.setOpcode(KGPU::R2UR);
    }
    Pending.addOperand(MCOperand::createReg(Dst));
    Pending.addOperand(MCOperand::createReg(Src));
  } else if (Base == "MOV" && HasMod("I")) {
    MCRegister Dst;
    int64_t Imm = 0;
    if (!parseReg(Dst) || !IsGPR(Dst) || !expectComma() || !parseImm(Imm))
      return false;
    bool ZExt = HasMod("U") || HasMod("U24") || HasMod("ZEXT");
    Pending.setOpcode(ZExt ? KGPU::MOVIU : KGPU::MOVI);
    Pending.addOperand(MCOperand::createReg(Dst));
    Pending.addOperand(MCOperand::createImm(Imm & 0xffffff));
  } else if (Base == "IADD3") {
    MCRegister Dst, Ra, Rb, Rc;
    if (!parseReg(Dst) || !IsGPR(Dst) || !expectComma() ||
        !parseReg(Ra) || !IsGPR(Ra) || !expectComma() ||
        !parseReg(Rb) || !IsGPR(Rb) || !expectComma() || !parseReg(Rc))
      return false;
    if (IsUR(Rc)) {
      Pending.setOpcode(KGPU::IADD3_UR);
    } else if (IsGPR(Rc)) {
      Pending.setOpcode(KGPU::IADD3_R);
    } else {
      return false;
    }
    Pending.addOperand(MCOperand::createReg(Dst));
    Pending.addOperand(MCOperand::createReg(Ra));
    Pending.addOperand(MCOperand::createReg(Rb));
    Pending.addOperand(MCOperand::createReg(Rc));
  } else if (Base == "UIADD3" || Base == "UIMAD") {
    if (!Mods.empty())
      return false;
    MCRegister Dst, Ra, Rb, Rc;
    if (!parseReg(Dst) || !IsUR(Dst) || !expectComma() ||
        !parseReg(Ra) || !IsUR(Ra) || !expectComma() ||
        !parseReg(Rb) || !IsUR(Rb) || !expectComma() ||
        !parseReg(Rc) || !IsUR(Rc))
      return false;
    Pending.setOpcode(Base == "UIADD3" ? KGPU::UIADD3 : KGPU::UIMAD);
    Pending.addOperand(MCOperand::createReg(Dst));
    Pending.addOperand(MCOperand::createReg(Ra));
    Pending.addOperand(MCOperand::createReg(Rb));
    Pending.addOperand(MCOperand::createReg(Rc));
  } else if (Base == "SHF" && HasMod("I")) {
    MCRegister Dst, Ra;
    int64_t Shift = 0;
    if (!parseReg(Dst) || !IsGPR(Dst) || !expectComma() ||
        !parseReg(Ra) || !IsGPR(Ra) || !expectComma() ||
        !parseImm(Shift) || Shift < 0 || Shift > 31)
      return false;
    int64_t Mode = 0;
    if (HasMod("SHR")) {
      if (HasMod("S32") || HasMod("SHR.S32"))
        Mode = 2;
      else
        Mode = 1;
    }
    Pending.setOpcode(KGPU::SHFI);
    Pending.addOperand(MCOperand::createReg(Dst));
    Pending.addOperand(MCOperand::createReg(Ra));
    Pending.addOperand(MCOperand::createImm(Shift));
    Pending.addOperand(MCOperand::createImm(Mode));
  } else if (Base == "ISETP") {
    MCRegister Dst, Ra, Rb, PSrc;
    if (!parseReg(Dst) || !IsPRED(Dst) || !expectComma() ||
        !parseReg(Ra) || !IsGPR(Ra) || !expectComma() || !parseReg(Rb) ||
        !expectComma() || !parseReg(PSrc) || !IsPRED(PSrc))
      return false;
    unsigned Cmp = 2;
    if (HasMod("LT")) Cmp = 0;
    else if (HasMod("LE")) Cmp = 1;
    else if (HasMod("EQ")) Cmp = 2;
    else if (HasMod("NE")) Cmp = 3;
    else if (HasMod("GT")) Cmp = 4;
    else if (HasMod("GE")) Cmp = 5;
    bool Uns = HasMod("U") || HasMod("U32");
    if (IsUR(Rb))
      Pending.setOpcode(KGPU::ISETP_UR);
    else if (IsGPR(Rb))
      Pending.setOpcode(KGPU::ISETP_R);
    else
      return false;
    Pending.addOperand(MCOperand::createReg(Dst));
    Pending.addOperand(MCOperand::createReg(Ra));
    Pending.addOperand(MCOperand::createReg(Rb));
    Pending.addOperand(MCOperand::createReg(PSrc));
    Pending.addOperand(MCOperand::createImm(Cmp));
    Pending.addOperand(MCOperand::createImm(Uns ? 1 : 0));
  } else if (Base == "FADD") {
    MCRegister Dst, Ra, Rb;
    if (!parseReg(Dst) || !IsGPR(Dst) || !expectComma() ||
        !parseReg(Ra) || !IsGPR(Ra) || !expectComma() || !parseReg(Rb))
      return false;
    if (IsUR(Rb))
      Pending.setOpcode(KGPU::FADD_UR);
    else if (IsGPR(Rb))
      Pending.setOpcode(KGPU::FADD_R);
    else
      return false;
    Pending.addOperand(MCOperand::createReg(Dst));
    Pending.addOperand(MCOperand::createReg(Ra));
    Pending.addOperand(MCOperand::createReg(Rb));
  } else if (Base == "LDG" || Base == "STG") {
    bool IsLDG = (Base == "LDG");
    bool IsURForm = HasMod("UR");
    for (const std::string &S : Mods) {
      if (S != "UR" && S != "32")
        return false;
    }
    MCRegister R0;
    MemOp M;
    if (!parseReg(R0) || !IsGPR(R0) || !expectComma() || !parseMem(M))
      return false;
    if (IsURForm) {
      if (!IsUR(M.Base) || !M.Index || !IsGPR(*M.Index))
        return false;
      if (M.Offset % 4 != 0 || M.Offset < -256 || M.Offset > 252)
        return false;
      Pending.setOpcode(IsLDG ? KGPU::LDG_UR : KGPU::STG_UR);
      Pending.addOperand(MCOperand::createReg(R0));
      Pending.addOperand(MCOperand::createReg(M.Base));
      Pending.addOperand(MCOperand::createReg(*M.Index));
      Pending.addOperand(MCOperand::createImm(M.Offset));
    } else {
      if (!IsGPR(M.Base) || M.Index)
        return false;
      Pending.setOpcode(IsLDG ? KGPU::LDG : KGPU::STG);
      Pending.addOperand(MCOperand::createReg(R0));
      Pending.addOperand(MCOperand::createReg(M.Base));
      Pending.addOperand(MCOperand::createImm(M.Offset));
    }
  } else {
    ParseError = true;
    Error(Loc, "unrecognized instruction mnemonic");
    return false;
  }

  Pending.addOperand(MCOperand::createReg(Guard));
  Pending.addOperand(MCOperand::createImm(GuardInv));
  return true;
}

bool KGPUAsmParser::parseRegister(MCRegister &Reg, SMLoc &StartLoc,
                                  SMLoc &EndLoc) {
  ParseStatus St = tryParseRegister(Reg, StartLoc, EndLoc);
  if (St.isSuccess())
    return false;
  return Error(Parser.getTok().getLoc(), "unknown register name");
}

ParseStatus KGPUAsmParser::tryParseRegister(MCRegister &Reg, SMLoc &StartLoc,
                                            SMLoc &EndLoc) {
  if (Parser.getTok().isNot(AsmToken::Identifier))
    return ParseStatus::NoMatch;
  MCRegister R;
  if (!lookupReg(Parser.getTok().getString(), R))
    return ParseStatus::NoMatch;
  StartLoc = Parser.getTok().getLoc();
  EndLoc = StartLoc;
  Reg = R;
  Parser.Lex();
  return ParseStatus::Success;
}

bool KGPUAsmParser::parseInstruction(ParseInstructionInfo & /*Info*/,
                                     StringRef Name, SMLoc NameLoc,
                                     OperandVector &Operands) {
  Operands.push_back(std::make_unique<KGPUOperand>(Name, NameLoc));
  Pending.clear();
  PendingValid = false;
  MCRegister Guard = KGPU::PT;
  int64_t GuardInv = 0;
  if (Name.starts_with("@")) {
    StringRef G = Name.drop_front(1);
    if (G.starts_with("!")) {
      GuardInv = 1;
      G = G.drop_front(1);
    }
    if (!lookupReg(G, Guard) ||
        !MRI->getRegClass(KGPU::PREDRegClassID).contains(Guard)) {
      Error(NameLoc, "invalid predicate guard");
      Parser.eatToEndOfStatement();
      return true;
    }
    if (Parser.getTok().isNot(AsmToken::Identifier)) {
      Error(NameLoc, "expected instruction mnemonic after predicate guard");
      Parser.eatToEndOfStatement();
      return true;
    }
    Name = Parser.getTok().getString();
    Parser.Lex();
  }
  std::string FullName = Name.str();
  while (Parser.getTok().is(AsmToken::Dot)) {
    Parser.Lex();
    if (Parser.getTok().isNot(AsmToken::Identifier) &&
        Parser.getTok().isNot(AsmToken::Integer)) {
      Error(Parser.getTok().getLoc(), "expected mnemonic modifier after '.'");
      Parser.eatToEndOfStatement();
      return true;
    }
    FullName += ".";
    FullName += Parser.getTok().getString();
    Parser.Lex();
  }
  ParseError = false;
  if (!parseActualInstruction(FullName, NameLoc, Guard, GuardInv)) {
    if (!ParseError)
      Error(NameLoc, "invalid operand for instruction '" + FullName + "'");
    Parser.eatToEndOfStatement();
    return true;
  }
  if (Parser.getTok().isNot(AsmToken::EndOfStatement)) {
    Error(Parser.getTok().getLoc(), "unexpected token in operand list");
    Parser.eatToEndOfStatement();
    return true;
  }
  Parser.Lex(); // Consume EndOfStatement.
  PendingValid = true;
  return false;
}

bool KGPUAsmParser::matchAndEmitInstruction(SMLoc IdLoc, unsigned &Opcode,
                                            OperandVector & /*Operands*/,
                                            MCStreamer &Out,
                                            uint64_t & /*ErrorInfo*/,
                                            bool /*MatchingInlineAsm*/) {
  if (!PendingValid)
    return Error(IdLoc, "unrecognized instruction mnemonic");
  Out.emitInstruction(Pending, SubtargetInfo);
  Opcode = Pending.getOpcode();
  PendingValid = false;
  return false;
}

} // end anonymous namespace

extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeKGPUAsmParser() {
  RegisterMCAsmParser<KGPUAsmParser> X(getTheKGPUTarget());
}
