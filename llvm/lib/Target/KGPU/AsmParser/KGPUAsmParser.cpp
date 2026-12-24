//===-- KGPUAsmParser.cpp - Parse K-GPU assembly to MCInst ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/KGPUInstCodec.h"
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
  ParseStatus parseDirective(AsmToken DirectiveID) override;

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
  SmallVector<StringRef, 7> Parts;
  Name.split(Parts, '.', -1, /*KeepEmpty=*/false);
  if (Parts.empty()) {
    ParseError = true;
    Error(Loc, "unrecognized instruction mnemonic");
    return false;
  }
  std::string BaseOwned = Parts[0].upper();
  StringRef Base = BaseOwned;
  SmallVector<std::string, 6> Mods;
  for (unsigned I = 1; I < Parts.size(); ++I)
    Mods.push_back(Parts[I].upper());

  auto HasMod = [&](StringRef M) {
    for (const std::string &S : Mods)
      if (StringRef(S) == M)
        return true;
    return false;
  };
  auto HasMods = [&](std::initializer_list<StringRef> Run) {
    SmallVector<StringRef, 4> W(Run.begin(), Run.end());
    if (W.size() > Mods.size())
      return false;
    for (unsigned I = 0; I + W.size() <= Mods.size(); ++I) {
      bool Match = true;
      for (unsigned J = 0; J != W.size(); ++J)
        if (StringRef(Mods[I + J]) != W[J])
          Match = false;
      if (Match)
        return true;
    }
    return false;
  };
  auto IsUR = [&](MCRegister R) {
    return MRI->getRegClass(KGPU::UR32RegClassID).contains(R);
  };
  auto IsGPR = [&](MCRegister R) {
    return MRI->getRegClass(KGPU::GPR32RegClassID).contains(R);
  };
  auto IsPred = [&](MCRegister R) {
    return MRI->getRegClass(KGPU::PREDRegClassID).contains(R);
  };
  auto IsUPred = [&](MCRegister R) {
    return MRI->getRegClass(KGPU::UPREDRegClassID).contains(R);
  };

  auto ParseRegOp = [&](MCRegister &R, bool &Neg) -> bool {
    Neg = false;
    if (Parser.getTok().is(AsmToken::Exclaim) ||
        Parser.getTok().is(AsmToken::Minus)) {
      Neg = true;
      Parser.Lex();
    }
    if (Parser.getTok().is(AsmToken::Pipe)) {
      Parser.Lex();
      if (Parser.getTok().isNot(AsmToken::Identifier) ||
          !lookupReg(Parser.getTok().getString(), R))
        return false;
      Parser.Lex();
      if (Parser.getTok().isNot(AsmToken::Pipe))
        return false;
      Parser.Lex();
      return true;
    }
    if (Parser.getTok().isNot(AsmToken::Identifier))
      return false;
    if (!lookupReg(Parser.getTok().getString(), R))
      return false;
    Parser.Lex();
    return true;
  };
  auto ParseReg = [&](MCRegister &R) -> bool {
    bool Neg = false;
    return ParseRegOp(R, Neg) && !Neg;
  };
  auto ParseVec = [&](MCRegister &R, bool &Neg) -> bool {
    return ParseRegOp(R, Neg) && IsGPR(R);
  };
  auto ParseVecPlain = [&](MCRegister &R) -> bool {
    bool Neg = false;
    return ParseRegOp(R, Neg) && IsGPR(R);
  };
  auto ParseURPlain = [&](MCRegister &R) -> bool {
    bool Neg = false;
    return ParseRegOp(R, Neg) && IsUR(R);
  };
  auto ParseUROp = [&](MCRegister &R, bool &Neg) -> bool {
    return ParseRegOp(R, Neg) && IsUR(R);
  };
  auto ParsePredOp = [&](MCRegister &R, bool &Neg) -> bool {
    return ParseRegOp(R, Neg) && IsPred(R);
  };
  auto ParseUPredOp = [&](MCRegister &R, bool &Neg) -> bool {
    return ParseRegOp(R, Neg) && IsUPred(R);
  };
  auto ParseImmRange = [&](int64_t &V, int64_t Lo, int64_t Hi) -> bool {
    if (!parseImm(V))
      return false;
    return V >= Lo && V <= Hi;
  };

  auto R = [&](MCRegister Reg) {
    Pending.addOperand(MCOperand::createReg(Reg));
  };
  auto I = [&](int64_t V) {
    Pending.addOperand(MCOperand::createImm(V));
  };
  auto Finish = [&]() {
    Pending.addOperand(MCOperand::createReg(Guard));
    Pending.addOperand(MCOperand::createImm(GuardInv));
    PendingValid = true;
    return true;
  };

  auto ApplyScale = [&](uint64_t &Sub, bool IsImm) {
    for (const std::string &S : Mods) {
      if (S == "X2")
        Sub |= 1ULL << (IsImm ? 1 : 4);
      else if (S == "X4")
        Sub |= 2ULL << (IsImm ? 1 : 4);
      else if (S == "X16")
        Sub |= 3ULL << (IsImm ? 1 : 4);
    }
  };
  auto ShiftMode = [&]() -> uint64_t {
    if (HasMods({"SHR", "S32"}) || HasMods({"SHR_S"}))
      return 2;
    if (HasMods({"SHR", "U32"}) || HasMods({"SHR_U"}) || HasMod("SHR"))
      return 1;
    return 0;
  };
  auto CmpCode = [&]() -> uint64_t {
    if (HasMod("LT")) return 0;
    if (HasMod("LE")) return 1;
    if (HasMod("EQ")) return 2;
    if (HasMod("NE")) return 3;
    if (HasMod("GT")) return 4;
    if (HasMod("GE")) return 5;
    if (HasMod("NUM")) return 6;
    if (HasMod("NAN")) return 7;
    return 2;
  };
  auto Unsigned = [&]() { return HasMod("U") || HasMod("U32"); };
  auto CombCode = [&]() -> uint64_t {
    if (HasMod("XOR")) return 2;
    if (HasMod("OR")) return 1;
    return 0;
  };
  auto ULopCode = [&]() -> uint64_t {
    if (HasMods({"SHR", "U32"})) return 4;
    if (HasMods({"SHR", "S32"})) return 5;
    if (HasMod("SHL")) return 3;
    if (HasMod("OR")) return 1;
    if (HasMod("XOR")) return 2;
    if (HasMod("UPOPC")) return 8;
    if (HasMod("UFLO")) return 9;
    if (HasMod("UCTZ")) return 10;
    if (HasMod("UBREV")) return 11;
    if (HasMod("AND")) return 0;
    return 0;
  };
  auto MemHandler = [&](MCRegister &Dst, MCRegister &Base,
                        std::optional<MCRegister> &Index, int64_t &Off) -> bool {
    MemOp M;
    if (!parseMem(M))
      return false;
    if (M.Index) {
      Index = *M.Index;
    }
    Base = M.Base;
    Off = M.Offset;
    return true;
  };

  if (Base == "NOP") {
    if (Parser.getTok().isNot(AsmToken::EndOfStatement))
      return false;
    Pending.clear();
    Pending.setOpcode(KGPU::NOP);
    return Finish();
  }
  if (Base == "EXIT") {
    if (Parser.getTok().isNot(AsmToken::EndOfStatement))
      return false;
    Pending.clear();
    Pending.setOpcode(KGPU::EXIT);
    return Finish();
  }
  if (Base == "ULDC") {
    MCRegister Dst, BaseR;
    std::optional<MCRegister> Index;
    int64_t Off = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::ULDC);
    if (!ParseURPlain(Dst) || !expectComma() ||
        !MemHandler(Dst, BaseR, Index, Off) || Index || !IsUR(BaseR) ||
        Off < 0 || Off > 1023)
      return false;
    R(Dst); R(BaseR); I(Off);
    return Finish();
  }
  if (Base == "S2R" || Base == "S2UR") {
    MCRegister Dst;
    unsigned Sr = 0;
    Pending.clear();
    bool Uniform = Base == "S2UR";
    Pending.setOpcode(Uniform ? KGPU::S2UR : KGPU::S2R);
    if (!(Uniform ? ParseURPlain(Dst) : ParseVecPlain(Dst)) ||
        !expectComma() || !parseSR(Sr))
      return false;
    R(Dst); I(Sr);
    return Finish();
  }
  if (Base == "UR2R") {
    MCRegister Dst, Src;
    Pending.clear();
    Pending.setOpcode(KGPU::UR2R);
    if (!ParseVecPlain(Dst) || !expectComma() || !ParseURPlain(Src))
      return false;
    R(Dst); R(Src);
    return Finish();
  }
  if (Base == "R2UR") {
    MCRegister Dst, Src;
    Pending.clear();
    Pending.setOpcode(KGPU::R2UR);
    if (!ParseURPlain(Dst) || !expectComma() || !ParseVecPlain(Src))
      return false;
    R(Dst); R(Src);
    return Finish();
  }
  if (Base == "MOV" && HasMod("HI")) {
    MCRegister Dst, Src;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::MOVHI);
    if (!ParseVecPlain(Dst) || !expectComma() || !ParseVecPlain(Src) ||
        !expectComma() || !ParseImmRange(Imm, 0, 0xffff))
      return false;
    R(Dst); R(Src); I(Imm & 0xffff);
    return Finish();
  }
  if (Base == "MOV" && HasMod("I")) {
    MCRegister Dst;
    int64_t Imm = 0;
    Pending.clear();
    bool Unsigned = HasMod("U") || HasMod("U24") || HasMod("ZEXT");
    Pending.setOpcode(Unsigned ? KGPU::MOVIU : KGPU::MOVI);
    if (!ParseVecPlain(Dst) || !expectComma() ||
        !ParseImmRange(Imm, Unsigned ? 0 : -0x800000,
                       Unsigned ? 0xffffff : 0x7fffff))
      return false;
    R(Dst); I(Imm & 0xffffff);
    return Finish();
  }
  if (Base == "UMOV") {
    MCRegister Dst;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::UMOVI);
    if (!ParseURPlain(Dst) || !expectComma())
      return false;
    bool Hi = HasMod("HI");
    if (Hi) {
      if (!ParseImmRange(Imm, 0, 0xffff))
        return false;
      R(Dst); I(Imm & 0xffffff); I(1);
    } else {
      if (!ParseImmRange(Imm, -0x800000, 0x7fffff))
        return false;
      R(Dst); I(static_cast<int64_t>(Imm & 0xffffff)); I(0);
    }
    return Finish();
  }
  if (Base == "IADD3") {
    MCRegister Dst, A, B, C;
    bool ANeg = false, BNeg = false, CNeg = false;
    Pending.clear();
    if (!ParseVec(Dst, ANeg) || ANeg || !expectComma() ||
        !ParseVec(A, ANeg) || !expectComma() || !ParseVec(B, BNeg) ||
        !expectComma())
      return false;
    // Parse third operand; determine UR vs GPR.
    bool CNegTmp = false;
    MCRegister Ctmp;
    {
      if (Parser.getTok().is(AsmToken::Exclaim) ||
          Parser.getTok().is(AsmToken::Minus)) {
        CNegTmp = true;
        Parser.Lex();
      }
      if (Parser.getTok().isNot(AsmToken::Identifier) ||
          !lookupReg(Parser.getTok().getString(), Ctmp))
        return false;
      Parser.Lex();
    }
    bool IsCUR = IsUR(Ctmp);
    if (!IsCUR && !IsGPR(Ctmp))
      return false;
    CNeg = CNegTmp;
    C = Ctmp;
    uint64_t Sub = (IsCUR ? 1ULL : 0ULL) | (ANeg ? 2ULL : 0ULL) |
                   (BNeg ? 4ULL : 0ULL) | (CNeg ? 8ULL : 0ULL);
    ApplyScale(Sub, false);
    Pending.setOpcode(IsCUR ? KGPU::IADD3_UR : KGPU::IADD3_R);
    R(Dst); R(A); R(B); R(C); I(Sub);
    return Finish();
  }
  if (Base == "IADD" && HasMod("I")) {
    MCRegister Dst, A;
    bool ANeg = false;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::IADDI);
    if (!ParseVec(Dst, ANeg) || ANeg || !expectComma() ||
        !ParseVec(A, ANeg) || !expectComma() ||
        !ParseImmRange(Imm, -32768, 32767))
      return false;
    uint64_t Sub = (ANeg ? 1ULL : 0ULL);
    ApplyScale(Sub, true);
    R(Dst); R(A); I(Imm & 0xffff); I(Sub);
    return Finish();
  }
  if (Base == "IMAD" || Base == "IDP4A") {
    MCRegister Dst, A, B, C;
    bool N1 = false, N2 = false;
    Pending.clear();
    if (!ParseVec(Dst, N1) || N1 || !expectComma() ||
        !ParseVec(A, N1) || !expectComma())
      return false;
    // Operand 2 may be GPR or UR.
    MCRegister Btmp;
    bool BNeg = false;
    if (!ParseRegOp(Btmp, BNeg) || BNeg || (!IsGPR(Btmp) && !IsUR(Btmp)))
      return false;
    if (!expectComma())
      return false;
    MCRegister Ctmp;
    bool CNeg = false;
    if (!ParseRegOp(Ctmp, CNeg) || CNeg || (!IsGPR(Ctmp) && !IsUR(Ctmp)))
      return false;
    bool BUR = IsUR(Btmp), CUR = IsUR(Ctmp);
    if (BUR && CUR)
      return false; // FFMA/IMAD double-UR source combination is illegal.
    B = Btmp; C = Ctmp;
    uint64_t Sub = (BUR ? 1ULL << 5 : 0) | (CUR ? 1ULL : 0) |
                   (HasMod("HI") ? 1ULL << 1 : 0) |
                   (Unsigned() ? 1ULL << 2 : 0);
    bool Idp = Base == "IDP4A" || HasMod("S8") || HasMod("U8");
    if (Idp) {
      Sub |= 1ULL << 3;
      if (HasMod("U8"))
        Sub |= 1ULL << 4;
    }
    Pending.setOpcode(BUR ? KGPU::IMAD_UR : (CUR ? KGPU::IMAD_RU : KGPU::IMAD_RR));
    R(Dst); R(A); R(B); R(C); I(Sub);
    return Finish();
  }
  if (Base == "IMUL" && HasMod("I")) {
    MCRegister Dst, A;
    bool Neg = false;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::IMULI);
    bool Uns = Unsigned();
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || !expectComma())
      return false;
    if (Uns ? !ParseImmRange(Imm, 0, 65535)
            : !ParseImmRange(Imm, -32768, 32767))
      return false;
    uint64_t Sub = (HasMod("HI") ? 1ULL : 0ULL) | (Uns ? 2ULL : 0ULL);
    R(Dst); R(A); I(Imm & 0xffff); I(Sub);
    return Finish();
  }
  if (Base == "IMNMX") {
    MCRegister Dst, A, B;
    bool Neg = false;
    Pending.clear();
    if (!HasMod("I") && Base == "IMNMX") {
      if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
          !ParseVec(A, Neg) || !expectComma() ||
          !ParseRegOp(B, Neg) || Neg || (!IsGPR(B) && !IsUR(B)))
        return false;
      bool BUR = IsUR(B);
      uint64_t Sub = (BUR ? 1ULL : 0ULL) |
                     (HasMod("MAX") ? 2ULL : 0ULL) |
                     (Unsigned() ? 4ULL : 0ULL);
      Pending.setOpcode(BUR ? KGPU::IMNMX_UR : KGPU::IMNMX_R);
      R(Dst); R(A); R(B); I(Sub);
      return Finish();
    }
  }
  if (Base == "IMNMX" && HasMod("I")) {
    MCRegister Dst, A;
    bool Neg = false;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::IMNMXI);
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || !expectComma() ||
        !ParseImmRange(Imm, -32768, 32767))
      return false;
    uint64_t Sub = (HasMod("MAX") ? 1ULL : 0ULL) | (Unsigned() ? 2ULL : 0ULL);
    R(Dst); R(A); I(Imm & 0xffff); I(Sub);
    return Finish();
  }
  if (Base == "SHF" && HasMod("I")) {
    MCRegister Dst, A;
    bool Neg = false;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::SHFI);
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || !expectComma() ||
        !ParseImmRange(Imm, 0, 31))
      return false;
    R(Dst); R(A); I(Imm); I(ShiftMode());
    return Finish();
  }
  if (Base == "SHF") {
    MCRegister Dst, A, B, H;
    bool Neg = false, BNeg = false;
    Pending.clear();
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || !expectComma() ||
        !ParseRegOp(B, BNeg) || BNeg || (!IsGPR(B) && !IsUR(B)))
      return false;
    bool BUR = IsUR(B);
    bool Funnel = false;
    if (Parser.getTok().is(AsmToken::Comma)) {
      Parser.Lex();
      if (!ParseVecPlain(H))
        return false;
      Funnel = true;
    } else {
      H = KGPU::R0;
    }
    uint64_t Mode = ShiftMode();
    if (Funnel && Mode == 2)
      return false;
    uint64_t Sub = (BUR ? 1ULL : 0ULL) | (Mode << 1) | (Funnel ? 8ULL : 0ULL);
    Pending.setOpcode(BUR ? KGPU::SHF_UR : KGPU::SHF_R);
    R(Dst); R(A); R(B); R(H); I(Sub);
    return Finish();
  }
  if (Base == "LOP3" || Base == "ULOP3") {
    MCRegister Dst, A, B, C;
    bool Neg = false;
    bool Uniform = Base == "ULOP3";
    Pending.clear();
    Pending.setOpcode(Uniform ? KGPU::ULOP3 : KGPU::LOP3);
    if (!(Uniform ? ParseURPlain(Dst) : ParseVecPlain(Dst)) || !expectComma() ||
        !(Uniform ? ParseURPlain(A) : ParseVecPlain(A)) || !expectComma() ||
        !(Uniform ? ParseURPlain(B) : ParseVecPlain(B)) || !expectComma() ||
        !(Uniform ? ParseURPlain(C) : ParseVecPlain(C)))
      return false;
    int64_t Lut = 0;
    if (Parser.getTok().is(AsmToken::Comma)) {
      Parser.Lex();
      if (!ParseImmRange(Lut, 0, 255))
        return false;
    }
    R(Dst); R(A); R(B); R(C); I(Lut);
    return Finish();
  }
  if (Base == "LOP" && HasMod("I")) {
    MCRegister Dst, A;
    bool Neg = false;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::LOPI);
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || !expectComma() ||
        !ParseImmRange(Imm, 0, 65535))
      return false;
    uint64_t Sub = 0;
    if (HasMod("OR")) Sub = 1;
    else if (HasMod("XOR")) Sub = 2;
    else if (HasMod("AND_NOT") || HasMod("NOT")) Sub = 3;
    R(Dst); R(A); I(Imm & 0xffff); I(Sub);
    return Finish();
  }
  if (Base == "ULOP" && HasMod("I")) {
    MCRegister Dst, A;
    bool Neg = false;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::ULOPI);
    if (!ParseURPlain(Dst) || !expectComma() || !ParseURPlain(A) ||
        !expectComma() || !ParseImmRange(Imm, 0, 65535))
      return false;
    R(Dst); R(A); I(Imm & 0xffff); I(ULopCode());
    return Finish();
  }
  if (Base == "PRMT" && HasMod("I")) {
    MCRegister Dst, A;
    bool Neg = false;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::PRMTI);
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || !expectComma() ||
        !ParseImmRange(Imm, 0, 65535))
      return false;
    R(Dst); R(A); I(Imm & 0xffff);
    return Finish();
  }
  if (Base == "PRMT") {
    MCRegister Dst, A, B, C;
    bool Neg = false;
    Pending.clear();
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || !expectComma() ||
        !ParseVec(B, Neg) || !expectComma() ||
        !ParseRegOp(C, Neg) || Neg || (!IsGPR(C) && !IsUR(C)))
      return false;
    bool CUR = IsUR(C);
    Pending.setOpcode(CUR ? KGPU::PRMT_UR : KGPU::PRMT_R);
    R(Dst); R(A); R(B); R(C);
    return Finish();
  }
  if (Base == "BITOP") {
    MCRegister Dst, A;
    bool Neg = false;
    Pending.clear();
    Pending.setOpcode(KGPU::BITOP);
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() || !ParseVec(A, Neg))
      return false;
    uint64_t Sub = 99;
    if (HasMod("POPC")) Sub = 0;
    if (HasMods({"FLO", "U32"})) Sub = 1;
    if (HasMods({"FLO", "S32"})) Sub = 2;
    if (HasMod("BREV")) Sub = 3;
    if (HasMod("CTZ")) Sub = 4;
    if (Sub > 4)
      return false;
    R(Dst); R(A); I(Sub);
    return Finish();
  }
  if (Base == "ISETP") {
    bool ImmForm = HasMod("I");
    Pending.clear();
    if (ImmForm) {
      MCRegister Dst, A, Pd;
      bool Neg = false, PNeg = false;
      int64_t Imm = 0;
      Pending.setOpcode(KGPU::ISETPI);
      if (!ParsePredOp(Dst, Neg) || Neg || !expectComma() ||
          !ParseVec(A, Neg) || Neg || !expectComma() ||
          !ParseImmRange(Imm, -32768, 32767))
        return false;
      uint64_t Sub = CmpCode();
      if (Unsigned()) Sub |= 8;
      R(Dst); R(A); I(Imm & 0xffff); I(Sub);
      return Finish();
    }
    MCRegister Dst, A, B, Pd;
    bool Neg = false, PNeg = false;
    Pending.setOpcode(KGPU::ISETP_R);
    if (!ParsePredOp(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || Neg || !expectComma() ||
        !ParseRegOp(B, Neg) || Neg || (!IsGPR(B) && !IsUR(B)) ||
        !expectComma() || !ParsePredOp(Pd, PNeg))
      return false;
    bool BUR = IsUR(B);
    uint64_t Sub = (CmpCode() << 1) | (BUR ? 1ULL : 0ULL) |
                   (Unsigned() ? 16ULL : 0ULL);
    Pending.setOpcode(BUR ? KGPU::ISETP_UR : KGPU::ISETP_R);
    R(Dst); R(A); R(B); R(Pd); I(PNeg ? 1 : 0); I(CombCode()); I(Sub);
    return Finish();
  }
  if (Base == "SEL") {
    MCRegister Dst, A, B, Pd;
    bool Neg = false, PNeg = false;
    Pending.clear();
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || !expectComma() ||
        !ParseRegOp(B, Neg) || Neg || (!IsGPR(B) && !IsUR(B)) ||
        !expectComma() || !ParsePredOp(Pd, PNeg))
      return false;
    bool BUR = IsUR(B);
    Pending.setOpcode(BUR ? KGPU::SEL_UR : KGPU::SEL_R);
    R(Dst); R(A); R(B); R(Pd); I(PNeg ? 1 : 0); I(0);
    return Finish();
  }
  if (Base == "UIADD3") {
    MCRegister Dst, A, B, C;
    bool ANeg = false, BNeg = false, CNeg = false;
    Pending.clear();
    Pending.setOpcode(KGPU::UIADD3);
    if (!ParseURPlain(Dst) || !expectComma() || !ParseUROp(A, ANeg) ||
        !expectComma() || !ParseUROp(B, BNeg) || !expectComma() ||
        !ParseUROp(C, CNeg))
      return false;
    uint64_t Sub = (ANeg ? 2ULL : 0ULL) | (BNeg ? 4ULL : 0ULL) |
                   (CNeg ? 8ULL : 0ULL);
    ApplyScale(Sub, false);
    R(Dst); R(A); R(B); R(C); I(Sub);
    return Finish();
  }
  if (Base == "UIADD" && HasMod("I")) {
    MCRegister Dst, A;
    bool ANeg = false;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::UIADDI);
    if (!ParseURPlain(Dst) || !expectComma() || !ParseUROp(A, ANeg) ||
        !expectComma() || !ParseImmRange(Imm, -32768, 32767))
      return false;
    uint64_t Sub = (ANeg ? 1ULL : 0ULL);
    ApplyScale(Sub, true);
    R(Dst); R(A); I(Imm & 0xffff); I(Sub);
    return Finish();
  }
  if (Base == "UIMAD") {
    MCRegister Dst, A, B, C;
    Pending.clear();
    Pending.setOpcode(KGPU::UIMAD);
    if (!ParseURPlain(Dst) || !expectComma() || !ParseURPlain(A) ||
        !expectComma() || !ParseURPlain(B) || !expectComma() ||
        !ParseURPlain(C))
      return false;
    uint64_t Sub = (HasMod("HI") ? 2ULL : 0ULL) | (Unsigned() ? 4ULL : 0ULL);
    R(Dst); R(A); R(B); R(C); I(Sub);
    return Finish();
  }
  if (Base == "UIMUL" && HasMod("I")) {
    MCRegister Dst, A;
    int64_t Imm = 0;
    Pending.clear();
    Pending.setOpcode(KGPU::UIMULI);
    bool Uns = Unsigned();
    if (!ParseURPlain(Dst) || !expectComma() || !ParseURPlain(A) ||
        !expectComma())
      return false;
    if (Uns ? !ParseImmRange(Imm, 0, 65535)
            : !ParseImmRange(Imm, -32768, 32767))
      return false;
    uint64_t Sub = (HasMod("HI") ? 1ULL : 0ULL) | (Uns ? 2ULL : 0ULL);
    R(Dst); R(A); I(Imm & 0xffff); I(Sub);
    return Finish();
  }
  if (Base == "UISETP") {
    bool ImmForm = HasMod("I");
    Pending.clear();
    if (ImmForm) {
      MCRegister Dst, A;
      bool Neg = false;
      int64_t Imm = 0;
      Pending.setOpcode(KGPU::UISETPI);
      bool Uns = Unsigned();
      if (!ParseUPredOp(Dst, Neg) || Neg || !expectComma() ||
          !ParseURPlain(A) || !expectComma())
        return false;
      if (Uns ? !ParseImmRange(Imm, 0, 65535)
              : !ParseImmRange(Imm, -32768, 32767))
        return false;
      uint64_t Sub = CmpCode() | (Uns ? 8ULL : 0ULL);
      R(Dst); R(A); I(Imm & 0xffff); I(Sub);
      return Finish();
    }
    MCRegister Dst, A, B, Pd;
    bool Neg = false, PNeg = false;
    Pending.setOpcode(KGPU::UISETP);
    if (!ParseUPredOp(Dst, Neg) || Neg || !expectComma() ||
        !ParseURPlain(A) || !expectComma() || !ParseURPlain(B) ||
        !expectComma() || !ParseUPredOp(Pd, PNeg))
      return false;
    uint64_t Sub = CmpCode() | (Unsigned() ? 8ULL : 0ULL);
    R(Dst); R(A); R(B); R(Pd); I(PNeg ? 1 : 0); I(CombCode()); I(Sub);
    return Finish();
  }
  if (Base == "VOTEU") {
    MCRegister Dst, Up, Ps;
    bool Neg = false, PNeg = false;
    Pending.clear();
    Pending.setOpcode(KGPU::VOTEU);
    if (!ParseURPlain(Dst) || !expectComma() || !ParseUPredOp(Up, Neg) ||
        !expectComma() || !ParsePredOp(Ps, PNeg))
      return false;
    uint64_t Mode = 0;
    if (HasMod("ALL")) Mode = 1;
    else if (HasMod("EQ")) Mode = 2;
    uint64_t Packed = (((MRI->getEncodingValue(Up) & 7) << 4) | (PNeg ? 8ULL : 0ULL) | (MRI->getEncodingValue(Ps) & 7));
    R(Dst); I(Packed & 0xffff); I(Mode);
    return Finish();
  }
  if (Base == "UMSK") {
    Pending.clear();
    Pending.setOpcode(KGPU::UMSK);
    bool IsAnd = HasMod("AND");
    bool IsEls = HasMod("ELS");
    bool IsSet = HasMod("SET");
    unsigned Count = (IsAnd ? 1 : 0) + (IsEls ? 1 : 0) + (IsSet ? 1 : 0);
    if (Count != 1)
      return false;
    if (IsAnd) {
      MCRegister Dst, Ps;
      bool Neg = false, PNeg = false;
      if (!ParseURPlain(Dst) || !expectComma() || !ParsePredOp(Ps, PNeg))
        return false;
      uint64_t Packed = (PNeg ? 8ULL : 0ULL) | (MRI->getEncodingValue(Ps) & 7);
      R(Dst); R(KGPU::UR0); I(Packed); I(0);
      return Finish();
    }
    MCRegister Src;
    if (!ParseURPlain(Src))
      return false;
    uint64_t Mode = IsEls ? 1 : 2;
    R(KGPU::UR0); R(Src); I(0); I(Mode);
    return Finish();
  }
  if (Base == "FADD") {
    MCRegister Dst, A, B;
    bool Neg = false;
    Pending.clear();
    if (!ParseVec(Dst, Neg) || Neg || !expectComma() ||
        !ParseVec(A, Neg) || Neg || !expectComma() ||
        !ParseRegOp(B, Neg) || Neg || (!IsGPR(B) && !IsUR(B)))
      return false;
    bool BUR = IsUR(B);
    Pending.setOpcode(BUR ? KGPU::FADD_UR : KGPU::FADD_R);
    R(Dst); R(A); R(B);
    return Finish();
  }
  if (Base == "LDG" || Base == "STG") {
    Pending.clear();
    bool Load = Base == "LDG";
    bool URForm = HasMod("UR");
    if (HasMod("U8") || HasMod("S8") || HasMod("U16") || HasMod("S16") ||
        HasMod("64") || HasMod("128") || HasMod("CG") || HasMod("WT"))
      return false;
    int Size = 4;
    MCRegister Dst, BaseR;
    std::optional<MCRegister> Index;
    int64_t Off = 0;
    Pending.setOpcode(Load ? (URForm ? KGPU::LDG_UR : KGPU::LDG)
                           : (URForm ? KGPU::STG_UR : KGPU::STG));
    if (!ParseVecPlain(Dst) || !expectComma() ||
        !MemHandler(Dst, BaseR, Index, Off))
      return false;
    if (URForm) {
      if (!Index || !IsUR(BaseR) || !IsGPR(*Index) || Off % 4 != 0 ||
          Off < -256 || Off > 252)
        return false;
      R(Dst); R(BaseR); R(*Index); I(Off); I(Size);
    } else {
      if (Index || !IsGPR(BaseR) || Off < -32768 || Off > 65535)
        return false;
      R(Dst); R(BaseR); I(Off); I(Size);
    }
    return Finish();
  }

  ParseError = true;
  Error(Loc, "unrecognized instruction mnemonic");
  return false;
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
  // Recover the full statement text from the source buffer so that the native
  // KASM codec can share one parser between llvm-mc and kgpu-mc.
  const char *Start = NameLoc.getPointer();
  const char *End = Start;
  while (*End && *End != '\n' && *End != '\r')
    ++End;
  StringRef Line(Start, static_cast<size_t>(End - Start));
  // Derive the mnemonic spelling for diagnostics.
  StringRef DiagText = Line;
  if (DiagText.starts_with("@")) {
    size_t P = DiagText.find_first_of(" \t");
    if (P != StringRef::npos)
      DiagText = DiagText.drop_front(P + 1);
  }
  size_t Sp = DiagText.find_first_of(" \t");
  StringRef FullName =
      (Sp == StringRef::npos) ? DiagText : DiagText.slice(0, Sp);
  KGPU::DecodedInst DI;
  std::string Err;
  if (!KGPU::parseKasmLine(Line, DI, /*RequireControl=*/false, Err)) {
    bool UnknownMnem =
        StringRef(Err).starts_with("unrecognized instruction mnemonic") ||
        StringRef(Err).starts_with("invalid instruction mnemonic");
    if (UnknownMnem)
      Error(NameLoc, Err);
    else
      Error(NameLoc, "invalid operand for instruction '" + FullName.str() + "'");
    Parser.eatToEndOfStatement();
    return true;
  }
  uint64_t Word = 0;
  if (!KGPU::encodeWord(DI, Word, Err)) {
    Error(NameLoc, "invalid operand for instruction '" + FullName.str() + "'");
    Parser.eatToEndOfStatement();
    return true;
  }
  Pending.setOpcode(KGPU::RAW);
  Pending.addOperand(MCOperand::createImm(static_cast<int64_t>(Word)));
  if (DI.HasTargetSymbol) {
    MCContext &Ctx = Parser.getContext();
    MCSymbol *Sym = Ctx.getOrCreateSymbol(DI.TargetSymbol);
    const MCExpr *E = MCSymbolRefExpr::create(Sym, Ctx);
    Pending.addOperand(MCOperand::createExpr(E));
  }
  while (!Parser.getTok().is(AsmToken::EndOfStatement) &&
         !Parser.getTok().is(AsmToken::Eof))
    Parser.Lex();
  if (Parser.getTok().is(AsmToken::EndOfStatement))
    Parser.Lex();
  PendingValid = true;
  return false;
}

ParseStatus KGPUAsmParser::parseDirective(AsmToken DirectiveID) {
  StringRef D = DirectiveID.getString();
  static const char *const Directives[] = {
      ".entry", ".endentry", ".warps", ".regs", ".smem",
      ".scratch", ".hidden", ".const", ".text", ".kernel"};
  for (const char *Name : Directives) {
    if (D == Name) {
      Parser.eatToEndOfStatement();
      return ParseStatus::Success;
    }
  }
  return MCTargetAsmParser::parseDirective(DirectiveID);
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
