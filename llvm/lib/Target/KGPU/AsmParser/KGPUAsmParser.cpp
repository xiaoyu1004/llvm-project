//===-- KGPUAsmParser.cpp - Parse KGPU assembly to MCInst instructions ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "TargetInfo/KGPUTargetInfo.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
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
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/SMLoc.h"
#include <memory>

using namespace llvm;

namespace {

struct KGPUOperand;

class KGPUAsmParser : public MCTargetAsmParser {
  bool parseInstruction(ParseInstructionInfo &Info, StringRef Name,
                        SMLoc NameLoc, OperandVector &Operands) override;

  bool parseRegister(MCRegister &Reg, SMLoc &StartLoc, SMLoc &EndLoc) override;
  ParseStatus tryParseRegister(MCRegister &Reg, SMLoc &StartLoc,
                               SMLoc &EndLoc) override;

  bool matchAndEmitInstruction(SMLoc IdLoc, unsigned &Opcode,
                               OperandVector &Operands, MCStreamer &Out,
                               uint64_t &ErrorInfo,
                               bool MatchingInlineAsm) override;

// Auto-generated instruction matching functions.
#define GET_ASSEMBLER_HEADER
#include "KGPUGenAsmMatcher.inc"

public:
  KGPUAsmParser(const MCSubtargetInfo &STI, MCAsmParser &Parser,
                const MCInstrInfo &MII, const MCTargetOptions &Options)
      : MCTargetAsmParser(Options, STI, MII), Parser(Parser),
        Lexer(Parser.getLexer()), SubtargetInfo(STI) {
    setAvailableFeatures(
        ComputeAvailableFeatures(SubtargetInfo.getFeatureBits()));
  }

private:
  MCAsmParser &Parser;
  MCAsmLexer &Lexer;
  const MCSubtargetInfo &SubtargetInfo;
};

struct KGPUOperand : public MCParsedAsmOperand {
  enum KindTy { TOKEN, REGISTER, IMMEDIATE } Kind;

  SMLoc StartLoc, EndLoc;

  struct Token {
    const char *Data;
    unsigned Length;
  };

  struct RegOp {
    MCRegister RegNum;
  };

  struct ImmOp {
    const MCExpr *Value;
  };

  union {
    struct Token Tok;
    struct RegOp Reg;
    struct ImmOp Imm;
  };

  explicit KGPUOperand(KindTy Kind) : Kind(Kind) {}

  SMLoc getStartLoc() const override { return StartLoc; }
  SMLoc getEndLoc() const override { return EndLoc; }

  MCRegister getReg() const override {
    assert(isReg() && "Invalid type access!");
    return Reg.RegNum;
  }

  const MCExpr *getImm() const {
    assert(isImm() && "Invalid type access!");
    return Imm.Value;
  }

  StringRef getToken() const {
    assert(isToken() && "Invalid type access!");
    return StringRef(Tok.Data, Tok.Length);
  }

  bool isReg() const override { return Kind == REGISTER; }
  bool isImm() const override { return Kind == IMMEDIATE; }
  bool isMem() const override { return false; }
  bool isToken() const override { return Kind == TOKEN; }

  void addRegOperands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    Inst.addOperand(MCOperand::createReg(getReg()));
  }

  void addImmOperands(MCInst &Inst, unsigned N) const {
    assert(N == 1 && "Invalid number of operands!");
    const MCExpr *Expr = getImm();
    if (Expr == nullptr) {
      Inst.addOperand(MCOperand::createImm(0));
      return;
    }
    if (const auto *ConstExpr = dyn_cast<MCConstantExpr>(Expr))
      Inst.addOperand(MCOperand::createImm(ConstExpr->getValue()));
    else
      Inst.addOperand(MCOperand::createExpr(Expr));
  }

  void print(raw_ostream &OS) const override {
    switch (Kind) {
    case TOKEN:
      OS << "Token: " << getToken() << "\n";
      break;
    case REGISTER:
      OS << "Reg: " << getReg() << "\n";
      break;
    case IMMEDIATE:
      OS << "Imm: " << (getImm() ? "expr" : "null") << "\n";
      break;
    }
  }

  static std::unique_ptr<KGPUOperand> CreateToken(StringRef Str, SMLoc Start) {
    auto Op = std::make_unique<KGPUOperand>(TOKEN);
    Op->Tok.Data = Str.data();
    Op->Tok.Length = Str.size();
    Op->StartLoc = Start;
    Op->EndLoc = Start;
    return Op;
  }

  static std::unique_ptr<KGPUOperand> createReg(MCRegister Reg, SMLoc Start,
                                                SMLoc End) {
    auto Op = std::make_unique<KGPUOperand>(REGISTER);
    Op->Reg.RegNum = Reg;
    Op->StartLoc = Start;
    Op->EndLoc = End;
    return Op;
  }
};

} // end anonymous namespace

bool KGPUAsmParser::parseRegister(MCRegister & /*Reg*/, SMLoc & /*StartLoc*/,
                                  SMLoc & /*EndLoc*/) {
  return true;
}

ParseStatus KGPUAsmParser::tryParseRegister(MCRegister & /*Reg*/,
                                            SMLoc & /*StartLoc*/,
                                            SMLoc & /*EndLoc*/) {
  return ParseStatus::NoMatch;
}

bool KGPUAsmParser::parseInstruction(ParseInstructionInfo & /*Info*/,
                                     StringRef Name, SMLoc NameLoc,
                                     OperandVector &Operands) {
  Operands.push_back(KGPUOperand::CreateToken(Name, NameLoc));

  if (Lexer.isNot(AsmToken::EndOfStatement)) {
    Error(Parser.getTok().getLoc(), "unexpected operand for KGPU instruction");
    Parser.eatToEndOfStatement();
    return true;
  }
  return false;
}

bool KGPUAsmParser::matchAndEmitInstruction(SMLoc IdLoc, unsigned &Opcode,
                                            OperandVector &Operands,
                                            MCStreamer &Out,
                                            uint64_t &ErrorInfo,
                                            bool MatchingInlineAsm) {
  MCInst Inst;
  SMLoc ErrorLoc;

  switch (MatchInstructionImpl(Operands, Inst, ErrorInfo, MatchingInlineAsm)) {
  case Match_Success:
    Out.emitInstruction(Inst, SubtargetInfo);
    Opcode = Inst.getOpcode();
    return false;
  case Match_MissingFeature:
    return Error(IdLoc, "instruction use requires option to be enabled");
  case Match_MnemonicFail:
    return Error(IdLoc, "unrecognized instruction mnemonic");
  case Match_InvalidOperand: {
    ErrorLoc = IdLoc;
    if (ErrorInfo != ~0U) {
      if (ErrorInfo >= Operands.size())
        return Error(IdLoc, "too few operands for instruction");
      ErrorLoc = Operands[ErrorInfo]->getStartLoc();
      if (ErrorLoc == SMLoc())
        ErrorLoc = IdLoc;
    }
    return Error(ErrorLoc, "invalid operand for instruction");
  }
  default:
    break;
  }

  llvm_unreachable("unknown match type detected!");
}

#define GET_MATCHER_IMPLEMENTATION
#include "KGPUGenAsmMatcher.inc"

extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeKGPUAsmParser() {
  RegisterMCAsmParser<KGPUAsmParser> X(getTheKGPUTarget());
}
