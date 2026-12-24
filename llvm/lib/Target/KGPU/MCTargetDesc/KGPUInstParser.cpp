//===-- KGPUInstParser.cpp - KASM text parser for the K-ISA codec --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
//
//===----------------------------------------------------------------------===//

#include "KGPUInstCodec.h"
#include "llvm/ADT/StringRef.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace llvm;
using namespace llvm::KGPU;

namespace {

struct Opnd {
  enum KindTy { KReg, KImm, KMem, KSym } Kind = KImm;
  char Cls = 0; // 'V', 'U', 'P', 'A' (UP), 'X' (virtual)
  uint32_t Idx = 0;
  bool Neg = false;
  bool Abs = false;
  int64_t Imm = 0;
  std::string Sym;
  struct MemTy {
    char BaseCls = 0;
    uint32_t Base = 0;
    bool HasIdx = false;
    char IdxCls = 0;
    uint32_t Idx = 0;
    int64_t Off = 0;
    int Tmem = -1;
  } Mem;
};

struct Ctx {
  DecodedInst D;
  std::vector<std::string> Mods;
  std::vector<Opnd> Ops;
  std::string Err;
};

static bool setErr(Ctx &C, const std::string &Msg) {
  if (C.Err.empty())
    C.Err = Msg;
  return false;
}

static std::string upper(StringRef S) {
  std::string R;
  R.reserve(S.size());
  for (char C : S)
    R.push_back(char(std::toupper(static_cast<unsigned char>(C))));
  return R;
}

static StringRef trimStr(StringRef S) {
  while (!S.empty() && std::isspace(static_cast<unsigned char>(S.front())))
    S = S.drop_front();
  while (!S.empty() && std::isspace(static_cast<unsigned char>(S.back())))
    S = S.drop_back();
  return S;
}

static bool isIdentStart(char C) {
  return std::isalpha(static_cast<unsigned char>(C)) || C == '_' || C == '.';
}
static bool isIdentChar(char C) {
  return std::isalnum(static_cast<unsigned char>(C)) || C == '_' || C == '.' ||
         C == '$';
}

static bool parseUnsignedDigits(StringRef S, uint64_t &Out) {
  if (S.empty())
    return false;
  uint64_t V = 0;
  for (char C : S) {
    if (!std::isdigit(static_cast<unsigned char>(C)))
      return false;
    V = V * 10 + unsigned(C - '0');
  }
  Out = V;
  return true;
}

static bool parseRegToken(StringRef Text, Opnd &O) {
  StringRef T = trimStr(Text);
  bool Neg = false, Abs = false;
  if (!T.empty() && (T.front() == '-' || T.front() == '!')) {
    Neg = true;
    T = T.drop_front();
  }
  if (T.size() >= 2 && T.front() == '|' && T.back() == '|') {
    Abs = true;
    T = T.slice(1, T.size() - 1);
  }
  if (T.empty())
    return false;
  std::string U = upper(T);
  auto Set = [&](char Cls, uint32_t Idx) {
    O.Kind = Opnd::KReg;
    O.Cls = Cls;
    O.Idx = Idx;
    O.Neg = Neg;
    O.Abs = Abs;
    return true;
  };
  if (U == "RZ")
    return Set('V', 127);
  if (U == "URZ")
    return Set('U', 31);
  if (U == "PT")
    return Set('P', 7);
  if (U == "UPT")
    return Set('A', 7);
  auto ParseNum = [&](const char *Prefix, char Cls, uint32_t Max) -> int {
    StringRef P(Prefix);
    if (!StringRef(U).starts_with(P) || U.size() == P.size())
      return -1;
    uint64_t V;
    if (!parseUnsignedDigits(StringRef(U).drop_front(P.size()), V))
      return -1;
    if (V > Max)
      return -2;
    O.Kind = Opnd::KReg;
    O.Cls = Cls;
    O.Idx = uint32_t(V);
    O.Neg = Neg;
    O.Abs = Abs;
    return 1;
  };
  if (StringRef(U).starts_with("%VEC")) {
    uint64_t V;
    if (!parseUnsignedDigits(StringRef(U).drop_front(4), V))
      return false;
    O.Kind = Opnd::KReg;
    O.Cls = 'X';
    O.Idx = uint32_t(V);
    O.Neg = Neg;
    O.Abs = Abs;
    return true;
  }
  if (StringRef(U).starts_with("%V")) {
    uint64_t V;
    if (!parseUnsignedDigits(StringRef(U).drop_front(2), V))
      return false;
    O.Kind = Opnd::KReg;
    O.Cls = 'X';
    O.Idx = uint32_t(V);
    O.Neg = Neg;
    O.Abs = Abs;
    return true;
  }
  if (StringRef(U).starts_with("UR"))
    return ParseNum("UR", 'U', 31) == 1;
  if (StringRef(U).starts_with("UP"))
    return ParseNum("UP", 'A', 7) == 1;
  if (StringRef(U).starts_with("R"))
    return ParseNum("R", 'V', 127) == 1;
  if (StringRef(U).starts_with("P"))
    return ParseNum("P", 'P', 7) == 1;
  return false;
}

static uint32_t floatToFP32(float V) {
  uint32_t Raw;
  std::memcpy(&Raw, &V, 4);
  return Raw;
}
static uint16_t floatToBF16(float V) {
  uint32_t Raw = floatToFP32(V);
  if ((Raw & 0x7f800000U) == 0x7f800000U && (Raw & 0x007fffffU) != 0)
    return 0x7fc0;
  uint32_t Bias = 0x7fff + ((Raw >> 16) & 1);
  return uint16_t(((Raw + Bias) >> 16) & 0xffff);
}

static bool parseImmToken(StringRef Text, int64_t &Out) {
  StringRef T = trimStr(Text);
  if (T.empty())
    return false;
  StringRef Body = T;
  bool Neg = false;
  if (Body.front() == '+' || Body.front() == '-') {
    Neg = Body.front() == '-';
    Body = Body.drop_front();
  }
  if (Body.empty())
    return false;
  if (Body.size() > 2 && Body[0] == '0' && (Body[1] == 'x' || Body[1] == 'X')) {
    uint64_t V = 0;
    StringRef Digits = Body.drop_front(2);
    for (char C : Digits) {
      int D;
      if (C >= '0' && C <= '9')
        D = C - '0';
      else if (C >= 'a' && C <= 'f')
        D = C - 'a' + 10;
      else if (C >= 'A' && C <= 'F')
        D = C - 'A' + 10;
      else
        return false;
      V = (V << 4) | unsigned(D);
    }
    Out = Neg ? -int64_t(V) : int64_t(V);
    return true;
  }
  {
    uint64_t V;
    if (parseUnsignedDigits(Body, V)) {
      Out = Neg ? -int64_t(V) : int64_t(V);
      return true;
    }
  }
  std::string Low = upper(T);
  bool IsBF = Low.size() > 2 && Low.compare(Low.size() - 2, 2, "BF") == 0;
  bool IsF = !IsBF && !Low.empty() && Low.back() == 'F' &&
             (Low.find('.') != std::string::npos ||
              Low.find('E') != std::string::npos);
  if (IsBF || IsF) {
    StringRef Num = T.drop_back(IsBF ? 2 : 1);
    std::string S = Num.str();
    char *End = nullptr;
    errno = 0;
    double V = std::strtod(S.c_str(), &End);
    if (End != S.c_str() + S.size() || S.empty())
      return false;
    if (IsBF) {
      Out = floatToBF16(static_cast<float>(V));
    } else {
      uint32_t Raw = floatToFP32(static_cast<float>(V));
      Out = int64_t((Raw >> 16) & 0xffff);
    }
    return true;
  }
  return false;
}

static bool parseMemToken(StringRef Text, Opnd &O, std::string &Err) {
  StringRef T = trimStr(Text);
  if (T.size() < 2 || T.front() != '[' || T.back() != ']')
    return false;
  StringRef Inner = trimStr(T.slice(1, T.size() - 1));
  O.Kind = Opnd::KMem;
  std::vector<StringRef> Terms;
  size_t Start = 0;
  for (size_t I = 0; I < Inner.size(); ++I) {
    if (Inner[I] == '+') {
      Terms.push_back(trimStr(Inner.slice(Start, I)));
      Start = I + 1;
    }
  }
  Terms.push_back(trimStr(Inner.drop_front(Start)));
  std::vector<Opnd> Regs;
  for (StringRef Term : Terms) {
    if (Term.empty())
      continue;
    std::string U = upper(Term);
    if (U == "TMEM0" || U == "TMEMBUF0") {
      O.Mem.Tmem = 0;
      continue;
    }
    if (U == "TMEM1" || U == "TMEMBUF1") {
      O.Mem.Tmem = 1;
      continue;
    }
    Opnd R;
    if (parseRegToken(Term, R)) {
      if (R.Neg || R.Abs) {
        Err = "invalid register modifier in memory operand";
        return true;
      }
      if (R.Cls == 'X') {
        Err = "virtual registers are not allowed";
        return true;
      }
      if (R.Cls != 'V' && R.Cls != 'U') {
        Err = "invalid register class in memory operand";
        return true;
      }
      Regs.push_back(R);
      continue;
    }
    int64_t V;
    if (!parseImmToken(Term, V)) {
      Err = "invalid memory operand term '" + Term.str() + "'";
      return true;
    }
    O.Mem.Off += V;
  }
  if (Regs.empty() || Regs.size() > 2) {
    Err = "memory operand requires one or two registers";
    return true;
  }
  if (Regs.size() == 1) {
    O.Mem.BaseCls = Regs[0].Cls;
    O.Mem.Base = Regs[0].Idx;
  } else {
    if (Regs[0].Cls == 'U' && Regs[1].Cls == 'V') {
      O.Mem.BaseCls = 'U';
      O.Mem.Base = Regs[0].Idx;
      O.Mem.HasIdx = true;
      O.Mem.IdxCls = 'V';
      O.Mem.Idx = Regs[1].Idx;
    } else if (Regs[1].Cls == 'U' && Regs[0].Cls == 'V') {
      O.Mem.BaseCls = 'U';
      O.Mem.Base = Regs[1].Idx;
      O.Mem.HasIdx = true;
      O.Mem.IdxCls = 'V';
      O.Mem.Idx = Regs[0].Idx;
    } else {
      Err = "invalid memory register combination";
      return true;
    }
  }
  if (O.Mem.Tmem >= 0 && O.Mem.HasIdx) {
    Err = "TMEM buffer cannot be combined with an index register";
    return true;
  }
  return true;
}

static bool parseOperand(StringRef Tok, Opnd &O, std::string &Err) {
  StringRef T = trimStr(Tok);
  if (T.empty()) {
    Err = "empty operand";
    return false;
  }
  if (T.front() == '[') {
    Opnd M;
    std::string MErr;
    bool Ok = parseMemToken(T, M, MErr);
    if (!MErr.empty()) {
      Err = MErr;
      return false;
    }
    if (Ok) {
      O = M;
      return true;
    }
    Err = "invalid memory operand";
    return false;
  }
  Opnd R;
  if (parseRegToken(T, R)) {
    if (R.Cls == 'X') {
      Err = "virtual registers are not allowed";
      return false;
    }
    O = R;
    return true;
  }
  int64_t V;
  if (parseImmToken(T, V)) {
    O.Kind = Opnd::KImm;
    O.Imm = V;
    return true;
  }
  bool NumericLabel =
      T.size() >= 2 && std::isdigit(static_cast<unsigned char>(T.front())) &&
      (T.back() == 'f' || T.back() == 'F' || T.back() == 'b' ||
       T.back() == 'B');
  for (size_t I = 0; NumericLabel && I + 1 < T.size(); ++I)
    if (!std::isdigit(static_cast<unsigned char>(T[I])))
      NumericLabel = false;
  if (NumericLabel || (isIdentStart(T.front()) &&
                       std::all_of(T.begin(), T.end(), isIdentChar))) {
    O.Kind = Opnd::KSym;
    O.Sym = T.str();
    return true;
  }
  Err = "invalid operand '" + T.str() + "'";
  return false;
}

static bool splitOperands(StringRef Text, std::vector<std::string> &Out,
                          std::string &Err) {
  int Depth = 0;
  size_t Start = 0;
  for (size_t I = 0; I < Text.size(); ++I) {
    char C = Text[I];
    if (C == '[')
      ++Depth;
    else if (C == ']')
      --Depth;
    else if (C == ',' && Depth == 0) {
      Out.push_back(trimStr(Text.slice(Start, I)).str());
      Start = I + 1;
    }
    if (Depth < 0) {
      Err = "unbalanced brackets";
      return false;
    }
  }
  if (Depth != 0) {
    Err = "unbalanced brackets";
    return false;
  }
  StringRef Last = trimStr(Text.drop_front(Start));
  if (!Last.empty())
    Out.push_back(Last.str());
  else if (!Out.empty()) {
    Err = "empty operand";
    return false;
  }
  return true;
}

enum CtrlField : uint32_t {
  CF_Stall = 1,
  CF_WrSB = 2,
  CF_RdSB = 4,
  CF_Wait = 8,
  CF_Reuse = 16,
  CF_Yield = 32,
};

static bool parseControlBlock(StringRef Text, DecodedInst &D, uint32_t &Fields,
                              std::string &Err) {
  size_t Start = 0;
  bool Any = false;
  if (Text.empty()) {
    Err = "empty control block";
    return false;
  }
  for (size_t I = 0; I <= Text.size(); ++I) {
    if (I != Text.size() && Text[I] != ',')
      continue;
    StringRef Item = trimStr(Text.slice(Start, I));
    Start = I + 1;
    if (Item.empty()) {
      Err = "empty control block field";
      return false;
    }
    std::string U = upper(Item);
    if (U == "YIELD") {
      D.Yield = 1;
      Fields |= CF_Yield;
      Any = true;
      continue;
    }
    size_t Eq = U.find('=');
    if (Eq == std::string::npos) {
      Err = "invalid control block field '" + Item.str() + "'";
      return false;
    }
    std::string Key = U.substr(0, Eq);
    std::string Val = U.substr(Eq + 1);
    int64_t V;
    if (!parseImmToken(Val, V) || V < 0) {
      Err = "invalid control block value";
      return false;
    }
    if (Key == "STALL") {
      if (V > 15) {
        Err = "stall out of range";
        return false;
      }
      D.Stall = uint8_t(V);
      Fields |= CF_Stall;
    } else if (Key == "WRSB" || Key == "WR_SB") {
      if (V > 7) {
        Err = "wrsb out of range";
        return false;
      }
      D.WrSB = uint8_t(V);
      Fields |= CF_WrSB;
    } else if (Key == "RDSB" || Key == "RD_SB") {
      if (V > 7) {
        Err = "rdsb out of range";
        return false;
      }
      D.RdSB = uint8_t(V);
      Fields |= CF_RdSB;
    } else if (Key == "WAIT" || Key == "WAITMASK" || Key == "WAIT_MASK") {
      if (V > 63) {
        Err = "wait mask out of range";
        return false;
      }
      D.WaitMask = uint8_t(V);
      Fields |= CF_Wait;
    } else if (Key == "REUSE") {
      if (V > 3) {
        Err = "reuse out of range";
        return false;
      }
      D.Reuse = uint8_t(V);
      Fields |= CF_Reuse;
    } else {
      Err = "unknown control block field '" + Key + "'";
      return false;
    }
    Any = true;
  }
  if (!Any) {
    Err = "empty control block";
    return false;
  }
  D.HasControl = true;
  return true;
}

static bool isUniformFor(const DecodedInst &D) {
  if (D.Opcode == 63) {
    uint32_t Sub = D.Sub & 0xf;
    return !(Sub == 0 || Sub == 1 || Sub == 2 || Sub == 10);
  }
  return isUniformGuardOpcode(D.Opcode);
}

// ---------------------------------------------------------------------------
// Operand helpers
// ---------------------------------------------------------------------------
static bool need(Ctx &C, size_t N) {
  if (C.Ops.size() != N)
    return setErr(C, "instruction expects " + std::to_string(N) +
                         " operands, got " + std::to_string(C.Ops.size()));
  return true;
}
static bool isReg(Ctx &C, size_t I, char Cls) {
  if (I >= C.Ops.size())
    return setErr(C, "missing register operand");
  const Opnd &O = C.Ops[I];
  if (O.Kind != Opnd::KReg)
    return setErr(C, "expected a register operand");
  if (O.Cls != Cls)
    return setErr(C, "wrong register class");
  if (O.Neg || O.Abs)
    return setErr(C, "register modifier not allowed here");
  return true;
}
static bool isRegAllowMod(Ctx &C, size_t I, char Cls) {
  if (I >= C.Ops.size())
    return setErr(C, "missing register operand");
  const Opnd &O = C.Ops[I];
  if (O.Kind != Opnd::KReg)
    return setErr(C, "expected a register operand");
  if (O.Cls != Cls)
    return setErr(C, "wrong register class");
  return true;
}
static bool vecDst(Ctx &C, size_t I) {
  if (!isReg(C, I, 'V'))
    return false;
  C.D.Dst = C.Ops[I].Idx;
  return true;
}
static bool vecSrc(Ctx &C, size_t I, int Slot) {
  if (!isRegAllowMod(C, I, 'V'))
    return false;
  if (Slot == 0)
    C.D.S0 = C.Ops[I].Idx;
  else if (Slot == 1)
    C.D.S1 = C.Ops[I].Idx;
  else
    C.D.S2 = C.Ops[I].Idx;
  return true;
}
static bool urDst(Ctx &C, size_t I) {
  if (!isReg(C, I, 'U'))
    return false;
  C.D.Dst = C.Ops[I].Idx;
  return true;
}
static bool urSrc(Ctx &C, size_t I, int Slot) {
  if (!isRegAllowMod(C, I, 'U'))
    return false;
  if (Slot == 0)
    C.D.S0 = C.Ops[I].Idx;
  else if (Slot == 1)
    C.D.S1 = C.Ops[I].Idx;
  else
    C.D.S2 = C.Ops[I].Idx;
  return true;
}
static bool predDst(Ctx &C, size_t I) {
  if (!isReg(C, I, 'P'))
    return false;
  C.D.Dst = C.Ops[I].Idx;
  return true;
}
static bool upDst(Ctx &C, size_t I) {
  if (!isReg(C, I, 'A'))
    return false;
  C.D.Dst = C.Ops[I].Idx;
  return true;
}
static bool immRange(Ctx &C, size_t I, int64_t Lo, int64_t Hi, int64_t &Out) {
  if (I >= C.Ops.size() || C.Ops[I].Kind != Opnd::KImm)
    return setErr(C, "expected an immediate operand");
  Out = C.Ops[I].Imm;
  if (Out < Lo || Out > Hi)
    return setErr(C, "immediate out of range");
  return true;
}
static bool imm16(Ctx &C, size_t I, int64_t Lo, int64_t Hi) {
  int64_t V;
  if (!immRange(C, I, Lo, Hi, V))
    return false;
  C.D.Imm16 = uint32_t(V & 0xffff);
  return true;
}
static bool imm24(Ctx &C, size_t I, int64_t Lo, int64_t Hi) {
  int64_t V;
  if (!immRange(C, I, Lo, Hi, V))
    return false;
  C.D.Imm24 = uint32_t(V & 0xffffff);
  return true;
}
static bool hasMod(const Ctx &C, const char *M) {
  for (const std::string &S : C.Mods)
    if (S == M)
      return true;
  return false;
}
static int countMod(const Ctx &C, const char *M) {
  int N = 0;
  for (const std::string &S : C.Mods)
    if (S == M)
      ++N;
  return N;
}
static bool noMods(Ctx &C) {
  if (!C.Mods.empty())
    return setErr(C, "invalid modifier '" + C.Mods[0] + "'");
  return true;
}
static bool allowedMods(Ctx &C, std::initializer_list<const char *> Allowed) {
  for (const std::string &S : C.Mods) {
    bool Ok = false;
    for (const char *A : Allowed)
      if (S == A) {
        Ok = true;
        break;
      }
    if (!Ok)
      return setErr(C, "invalid modifier '" + S + "'");
  }
  return true;
}
static bool parseScaleMod(Ctx &C, int Shift, bool AllowI = false) {
  int N = 0;
  uint32_t Sc = 0;
  for (const std::string &S : C.Mods) {
    if (S == "I" && AllowI) {
      if (countMod(C, "I") > 1)
        return setErr(C, "duplicate modifier I");
      continue;
    }
    if (S == "X2") {
      Sc = 1;
      ++N;
    } else if (S == "X4") {
      Sc = 2;
      ++N;
    } else if (S == "X16") {
      Sc = 3;
      ++N;
    } else {
      return setErr(C, "invalid modifier '" + S + "'");
    }
  }
  if (N > 1)
    return setErr(C, "conflicting scale modifiers");
  if (N == 1)
    C.D.Sub |= Sc << Shift;
  return true;
}
static bool parseShiftMods(Ctx &C, bool AllowI, uint32_t &Mode) {
  Mode = 0;
  bool SawMode = false;
  for (size_t I = 0; I < C.Mods.size(); ++I) {
    const std::string &M = C.Mods[I];
    if (M == "I" && AllowI) {
      if (countMod(C, "I") > 1)
        return setErr(C, "duplicate modifier I");
      continue;
    }
    if (M == "SHL") {
      if (SawMode)
        return setErr(C, "conflicting shift modifiers");
      SawMode = true;
      Mode = 0;
    } else if (M == "SHR") {
      if (SawMode)
        return setErr(C, "conflicting shift modifiers");
      SawMode = true;
      if (I + 1 < C.Mods.size() &&
          (C.Mods[I + 1] == "U32" || C.Mods[I + 1] == "S32")) {
        Mode = (C.Mods[I + 1] == "U32") ? 1 : 2;
        ++I;
      } else {
        Mode = 1;
      }
    } else if (M == "SHR_U" || M == "SHR_S") {
      if (SawMode)
        return setErr(C, "conflicting shift modifiers");
      SawMode = true;
      Mode = (M == "SHR_U") ? 1 : 2;
    } else {
      return setErr(C, "invalid modifier '" + M + "'");
    }
  }
  return true;
}
static bool setBranchTarget(Ctx &C, size_t I) {
  if (I >= C.Ops.size())
    return setErr(C, "missing branch target");
  const Opnd &O = C.Ops[I];
  if (O.Kind == Opnd::KSym) {
    C.D.TargetSymbol = O.Sym;
    C.D.HasTargetSymbol = true;
    C.D.Imm24 = 0;
    return true;
  }
  if (O.Kind == Opnd::KImm) {
    if ((O.Imm % 8) != 0)
      return setErr(C, "branch byte displacement must be 8-byte aligned");
    int64_t Slots = O.Imm / 8;
    if (Slots < -8388608 || Slots > 8388607)
      return setErr(C, "branch displacement out of range");
    C.D.HasTargetSymbol = false;
    C.D.TargetSymbol.clear();
    C.D.Imm24 = uint32_t(Slots) & 0xffffff;
    return true;
  }
  return setErr(C, "expected a symbol or immediate branch target");
}

static const char *const CmpNames[8] = {"LT", "LE", "EQ", "NE",
                                        "GT", "GE", "NUM", "NAN"};
static const char *const MufuNames[7] = {"EX2", "LG2", "RCP", "RSQ",
                                         "TANH", "SIN", "COS"};
static const char *const SrNames[13] = {
    "SR_LANEID", "SR_WARPID",  "SR_CTAID_X",   "SR_CTAID_Y",
    "SR_CTAID_Z", "SR_TID_X",  "SR_SMID",      "SR_HW_WARP_SLOT",
    "SR_AMASK",  "SR_CLOCK_LO", "SR_CLOCK_HI", "SR_TC_ROW",
    "SR_TC_COL"};

static bool parseCmpMods(Ctx &C, bool AllowUnsigned, bool AllowComb,
                         bool ExpectI, bool AllowI, int &Cmp, bool &Unsigned,
                         int &Comb) {
  Cmp = -1;
  Unsigned = false;
  Comb = 0;
  int CmpCount = 0, UnsCount = 0, CombCount = 0, ICount = 0;
  for (const std::string &M : C.Mods) {
    if (M == "I") {
      if (!AllowI)
        return setErr(C, "invalid modifier 'I'");
      ++ICount;
      continue;
    }
    if (M == "U" || M == "U32") {
      if (!AllowUnsigned)
        return setErr(C, "unsigned compare modifier not supported");
      if (!Unsigned)
        ++UnsCount;
      Unsigned = true;
      continue;
    }
    if (M == "OR" || M == "XOR" || M == "AND") {
      if (!AllowComb)
        return setErr(C, "predicate combiner not supported");
      int NewComb = (M == "OR") ? 1 : ((M == "XOR") ? 2 : 0);
      if (CombCount > 0 && Comb != NewComb)
        return setErr(C, "conflicting predicate combiners");
      Comb = NewComb;
      ++CombCount;
      continue;
    }
    bool Found = false;
    for (int I = 0; I < 8; ++I)
      if (M == CmpNames[I]) {
        Cmp = I;
        ++CmpCount;
        Found = true;
        break;
      }
    if (!Found)
      return setErr(C, "invalid modifier '" + M + "'");
  }
  if (ExpectI && ICount != 1)
    return setErr(C, "missing .I modifier");
  if (!ExpectI && ICount != 0)
    return setErr(C, "unexpected .I modifier");
  if (CmpCount != 1)
    return setErr(C, "compare modifier required");
  if (UnsCount > 1 || CombCount > 1)
    return setErr(C, "duplicate modifier");
  return true;
}

// ---------------------------------------------------------------------------
// Encoders
// ---------------------------------------------------------------------------
static bool encFFMA(Ctx &C) {
  if (!noMods(C) || !need(C, 4) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = 0;
  if (C.Ops[1].Neg)
    C.D.Sub |= 1u << 1;
  if (C.Ops[1].Abs)
    C.D.Sub |= 1u << 4;
  if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
    C.D.Sub |= 1u << 5;
    C.D.S1 = C.Ops[2].Idx;
  } else {
    if (!isRegAllowMod(C, 2, 'V'))
      return false;
    C.D.S1 = C.Ops[2].Idx;
  }
  if (C.Ops[2].Neg)
    C.D.Sub |= 1u << 2;
  if (C.Ops[3].Kind == Opnd::KReg && C.Ops[3].Cls == 'U') {
    C.D.Sub |= 1u;
    C.D.S2 = C.Ops[3].Idx;
  } else {
    if (!isRegAllowMod(C, 3, 'V'))
      return false;
    C.D.S2 = C.Ops[3].Idx;
  }
  if (C.Ops[3].Neg)
    C.D.Sub |= 1u << 3;
  if ((C.D.Sub & 1) && (C.D.Sub & 32))
    return setErr(C, "FFMA cannot use two uniform sources");
  return true;
}
static bool encFADD(Ctx &C) {
  if (!noMods(C) || !need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = 0;
  if (C.Ops[1].Neg)
    C.D.Sub |= 1u << 1;
  if (C.Ops[1].Abs)
    C.D.Sub |= 1u << 4;
  C.D.S1 = 127;
  if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
    C.D.Sub |= 1u;
    C.D.S2 = C.Ops[2].Idx;
  } else {
    if (!isRegAllowMod(C, 2, 'V'))
      return false;
    C.D.S2 = C.Ops[2].Idx;
  }
  if (C.Ops[2].Neg)
    C.D.Sub |= 1u << 3;
  return true;
}
static bool encFMUL(Ctx &C) {
  if (!noMods(C) || !need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = 0;
  if (C.Ops[1].Neg)
    C.D.Sub |= 1u << 1;
  if (C.Ops[1].Abs)
    C.D.Sub |= 1u << 4;
  C.D.S2 = 127;
  if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
    C.D.Sub |= 1u;
    C.D.S1 = C.Ops[2].Idx;
  } else {
    if (!isRegAllowMod(C, 2, 'V'))
      return false;
    C.D.S1 = C.Ops[2].Idx;
  }
  if (C.Ops[2].Neg)
    C.D.Sub |= 1u << 2;
  if (C.Ops[2].Abs)
    C.D.Sub |= 1u << 5;
  return true;
}
static bool encFMNMX(Ctx &C, bool Base3) {
  if (!allowedMods(C, {"MIN", "MAX", "3SRC"}))
    return false;
  if (countMod(C, "MIN") + countMod(C, "MAX") > 1)
    return setErr(C, "conflicting MIN/MAX modifiers");
  if (countMod(C, "3SRC") > 1)
    return setErr(C, "duplicate 3SRC modifier");
  bool Mod3 = hasMod(C, "3SRC") || Base3;
  size_t N = C.Ops.size();
  if (!(N == 3 || N == 4))
    return setErr(C, "FMNMX expects 3 or 4 operands");
  if ((N == 4) != Mod3)
    return setErr(C, "FMNMX 3-source selector mismatch");
  if (!vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = 0;
  if (hasMod(C, "MAX"))
    C.D.Sub |= 1u << 1;
  if (Mod3)
    C.D.Sub |= 1u << 4;
  if (C.Ops[1].Abs)
    C.D.Sub |= 1u << 2;
  if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
    C.D.Sub |= 1u;
    C.D.S1 = C.Ops[2].Idx;
  } else {
    if (!isRegAllowMod(C, 2, 'V'))
      return false;
    C.D.S1 = C.Ops[2].Idx;
  }
  if (C.Ops[2].Abs)
    C.D.Sub |= 1u << 3;
  if (Mod3) {
    if (C.Ops[3].Kind == Opnd::KReg && C.Ops[3].Cls == 'U') {
      C.D.Sub |= 1u << 5;
      C.D.S2 = C.Ops[3].Idx;
    } else {
      if (!isRegAllowMod(C, 3, 'V'))
        return false;
      C.D.S2 = C.Ops[3].Idx;
    }
  } else {
    C.D.S2 = 127;
  }
  return true;
}
static bool encFPImm(Ctx &C, bool Mul) {
  if (!allowedMods(C, {"I"}) || countMod(C, "I") != 1)
    return setErr(C, "missing or invalid .I modifier");
  if (!need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = 0;
  if (C.Ops[1].Neg)
    C.D.Sub |= 1u << 0;
  if (C.Ops[1].Abs)
    C.D.Sub |= 1u << 1;
  if (!imm16(C, 2, -32768, 32767))
    return false;
  (void)Mul;
  return true;
}
static bool encFSETP(Ctx &C, bool Imm) {
  int Cmp;
  bool Uns;
  int Comb;
  if (!parseCmpMods(C, false, !Imm, Imm, Imm, Cmp, Uns, Comb))
    return false;
  if (Imm) {
    if (!need(C, 3) || !predDst(C, 0) || !vecSrc(C, 1, 0))
      return false;
    C.D.Sub = uint32_t(Cmp & 7);
    if (!imm16(C, 2, -32768, 32767))
      return false;
    return true;
  }
  if (!need(C, 4) || !predDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = uint32_t(Cmp << 1);
  if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
    if (C.Ops[2].Neg || C.Ops[2].Abs)
      return setErr(C, "FSETP uniform source modifier not allowed");
    C.D.Sub |= 1u;
    C.D.S1 = C.Ops[2].Idx;
  } else {
    if (!isRegAllowMod(C, 2, 'V'))
      return false;
    C.D.S1 = C.Ops[2].Idx;
  }
  if (!isRegAllowMod(C, 3, 'P'))
    return false;
  C.D.S2 = uint32_t((Comb << 4) | (C.Ops[3].Neg ? 8 : 0) | (C.Ops[3].Idx & 7));
  return true;
}
static bool encISETP(Ctx &C, bool Imm, bool Uniform) {
  int Cmp;
  bool Uns;
  int Comb;
  if (!parseCmpMods(C, true, !Imm, Imm, Imm, Cmp, Uns, Comb))
    return false;
  if (Imm) {
    if (!need(C, 3))
      return false;
    if (Uniform) {
      if (!upDst(C, 0) || !urSrc(C, 1, 0))
        return false;
      if (C.Ops[1].Neg || C.Ops[1].Abs)
        return setErr(C, "UISETP.I source modifier not allowed");
      if (Uns) {
        if (!imm16(C, 2, 0, 65535))
          return false;
      } else if (!imm16(C, 2, -32768, 32767)) {
        return false;
      }
    } else {
      if (!predDst(C, 0) || !vecSrc(C, 1, 0))
        return false;
      if (C.Ops[1].Neg || C.Ops[1].Abs)
        return setErr(C, "ISETP.I source modifier not allowed");
      if (!imm16(C, 2, -32768, 32767))
        return false;
    }
    C.D.Sub = uint32_t(Cmp & 7) | (Uns ? 8u : 0u);
    return true;
  }
  if (!need(C, 4))
    return false;
  if (Uniform) {
    if (!upDst(C, 0) || !urSrc(C, 1, 0) || !urSrc(C, 2, 1))
      return false;
    if (C.Ops[1].Neg || C.Ops[1].Abs || C.Ops[2].Neg || C.Ops[2].Abs)
      return setErr(C, "UISETP source modifier not allowed");
    if (!isRegAllowMod(C, 3, 'A'))
      return false;
    C.D.Sub = uint32_t(Cmp & 7) | (Uns ? 8u : 0u);
  } else {
    if (!predDst(C, 0) || !vecSrc(C, 1, 0))
      return false;
    if (C.Ops[1].Neg || C.Ops[1].Abs)
      return setErr(C, "ISETP source0 modifier not allowed");
    uint32_t UrBit = 0;
    if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
      if (C.Ops[2].Neg || C.Ops[2].Abs)
        return setErr(C, "ISETP uniform source modifier not allowed");
      UrBit = 1;
      C.D.S1 = C.Ops[2].Idx;
    } else {
      if (!isRegAllowMod(C, 2, 'V'))
        return false;
      C.D.S1 = C.Ops[2].Idx;
    }
    if (!isRegAllowMod(C, 3, 'P'))
      return false;
    C.D.Sub = uint32_t(((Cmp & 7) << 1) | (Uns ? 16u : 0u) | UrBit);
  }
  C.D.S2 = uint32_t((Comb << 4) | (C.Ops[3].Neg ? 8 : 0) | (C.Ops[3].Idx & 7));
  return true;
}
static bool encF2BF2(Ctx &C) {
  if (!noMods(C) || !need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0) ||
      !vecSrc(C, 2, 1))
    return false;
  C.D.S2 = 0;
  C.D.Sub = 0;
  return true;
}
static bool encBF2F(Ctx &C) {
  if (!allowedMods(C, {"LO", "HI"}))
    return false;
  if (countMod(C, "LO") + countMod(C, "HI") > 1)
    return setErr(C, "conflicting BF2F modifiers");
  if (!need(C, 2) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = hasMod(C, "HI") ? 1 : 0;
  return true;
}
static bool encF2I(Ctx &C) {
  if (!allowedMods(C, {"S", "S32", "U", "U32", "RNE", "RTZ"}))
    return false;
  int Us = 0, Round = 0;
  bool IsU = false, IsRTZ = false;
  for (const std::string &M : C.Mods) {
    if (M == "U" || M == "U32") {
      if (Us == 1 && !IsU)
        return setErr(C, "conflicting F2I signedness");
      if (!IsU)
        ++Us;
      IsU = true;
    } else if (M == "S" || M == "S32") {
      if (Us == 1 && IsU)
        return setErr(C, "conflicting F2I signedness");
      if (!IsU && Us == 0)
        ++Us;
    } else if (M == "RTZ") {
      if (Round && !IsRTZ)
        return setErr(C, "conflicting F2I rounding");
      IsRTZ = true;
      Round = 1;
    } else if (M == "RNE") {
      if (Round && IsRTZ)
        return setErr(C, "conflicting F2I rounding");
      Round = 1;
    }
  }
  if (!need(C, 2) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = (IsU ? 1u : 0u) | (IsRTZ ? 2u : 0u);
  return true;
}
static bool encI2F(Ctx &C) {
  if (!allowedMods(C, {"S", "S32", "U", "U32"}))
    return false;
  int Us = 0;
  bool IsU = false;
  for (const std::string &M : C.Mods) {
    if (M == "U" || M == "U32") {
      if (Us == 1 && !IsU)
        return setErr(C, "conflicting I2F signedness");
      IsU = true;
      ++Us;
    } else {
      if (Us == 1 && IsU)
        return setErr(C, "conflicting I2F signedness");
      if (!IsU && Us == 0)
        ++Us;
    }
  }
  if (!need(C, 2) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = IsU ? 1 : 0;
  return true;
}
static bool encMUFU(Ctx &C) {
  int Fn = -1;
  for (const std::string &M : C.Mods) {
    int Found = -1;
    for (int I = 0; I < 7; ++I)
      if (M == MufuNames[I])
        Found = I;
    if (Found < 0)
      return setErr(C, "invalid modifier '" + M + "'");
    if (Fn >= 0)
      return setErr(C, "duplicate MUFU function");
    Fn = Found;
  }
  if (Fn < 0)
    return setErr(C, "MUFU function required");
  if (!need(C, 2) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = uint32_t(Fn);
  return true;
}
static bool encIADD3(Ctx &C) {
  C.D.Sub = 0;
  if (!parseScaleMod(C, 4))
    return false;
  if (!need(C, 4) || !vecDst(C, 0) || !vecSrc(C, 1, 0) || !vecSrc(C, 2, 1))
    return false;
  if (C.Ops[1].Neg)
    C.D.Sub |= 1u << 1;
  if (C.Ops[1].Abs)
    return setErr(C, "IADD3 source0 cannot be absolute");
  if (C.Ops[2].Neg)
    C.D.Sub |= 1u << 2;
  if (C.Ops[2].Abs)
    return setErr(C, "IADD3 source1 cannot be absolute");
  if (C.Ops[3].Kind == Opnd::KReg && C.Ops[3].Cls == 'U') {
    if (C.Ops[3].Abs)
      return setErr(C, "IADD3 uniform source cannot be absolute");
    if (C.Ops[3].Neg)
      C.D.Sub |= 1u << 3;
    C.D.Sub |= 1u;
    C.D.S2 = C.Ops[3].Idx;
  } else {
    if (!isRegAllowMod(C, 3, 'V'))
      return false;
    C.D.S2 = C.Ops[3].Idx;
    if (C.Ops[3].Neg)
      C.D.Sub |= 1u << 3;
    if (C.Ops[3].Abs)
      return setErr(C, "IADD3 source2 cannot be absolute");
  }
  return true;
}
static bool encIADDImm(Ctx &C, bool Uniform) {
  if (!parseScaleMod(C, 1, true))
    return false;
  if (!need(C, 3))
    return false;
  if (Uniform) {
    if (!urDst(C, 0) || !urSrc(C, 1, 0))
      return false;
    if (C.Ops[1].Abs)
      return setErr(C, "UIADD.I source cannot be absolute");
    if (C.Ops[1].Neg)
      C.D.Sub |= 1u;
  } else {
    if (!vecDst(C, 0) || !vecSrc(C, 1, 0))
      return false;
    if (C.Ops[1].Abs)
      return setErr(C, "IADD.I source cannot be absolute");
    if (C.Ops[1].Neg)
      C.D.Sub |= 1u;
  }
  return imm16(C, 2, -32768, 32767);
}
static bool encIMAD(Ctx &C, bool BaseIdp) {
  if (!allowedMods(C, {"HI", "U", "U32", "S8", "U8"}))
    return false;
  int Hi = countMod(C, "HI");
  int U = countMod(C, "U") + countMod(C, "U32");
  int S8 = countMod(C, "S8");
  int U8 = countMod(C, "U8");
  if (Hi > 1 || U > 1 || S8 > 2 || U8 > 1 || S8 + U8 > 2)
    return setErr(C, "duplicate modifier");
  if (!BaseIdp && (S8 > 0 || U8 > 0))
    return setErr(C, "IDP4A suffix requires IDP4A mnemonic");
  if (BaseIdp && S8 + U8 != 2)
    return setErr(C, "IDP4A requires .S8.S8 or .U8.S8");
  bool IsIdp = BaseIdp;
  if (!need(C, 4) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  if (C.Ops[1].Neg || C.Ops[1].Abs)
    return setErr(C, "IMAD source0 modifier not allowed");
  C.D.Sub = 0;
  if (Hi)
    C.D.Sub |= 1u << 1;
  if (U)
    C.D.Sub |= 1u << 2;
  if (IsIdp)
    C.D.Sub |= 1u << 3;
  if (U8)
    C.D.Sub |= 1u << 4;
  if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
    if (C.Ops[2].Neg || C.Ops[2].Abs)
      return setErr(C, "IMAD uniform source modifier not allowed");
    C.D.Sub |= 1u << 5;
    C.D.S1 = C.Ops[2].Idx;
  } else {
    if (!isReg(C, 2, 'V'))
      return false;
    C.D.S1 = C.Ops[2].Idx;
  }
  if (C.Ops[3].Kind == Opnd::KReg && C.Ops[3].Cls == 'U') {
    if (C.Ops[3].Neg || C.Ops[3].Abs)
      return setErr(C, "IMAD uniform source modifier not allowed");
    C.D.Sub |= 1u;
    C.D.S2 = C.Ops[3].Idx;
  } else {
    if (!isReg(C, 3, 'V'))
      return false;
    C.D.S2 = C.Ops[3].Idx;
  }
  if ((C.D.Sub & 1) && (C.D.Sub & 32))
    return setErr(C, "IMAD cannot use two uniform sources");
  return true;
}
static bool encMulImm(Ctx &C, bool Uniform) {
  if (!allowedMods(C, {"I", "HI", "U", "U32"}))
    return false;
  if (countMod(C, "I") != 1)
    return setErr(C, "missing .I modifier");
  if (countMod(C, "HI") > 1 || countMod(C, "U") + countMod(C, "U32") > 1)
    return setErr(C, "duplicate modifier");
  bool Hi = hasMod(C, "HI");
  bool Uns = hasMod(C, "U") || hasMod(C, "U32");
  if (!need(C, 3))
    return false;
  if (Uniform) {
    if (!urDst(C, 0) || !urSrc(C, 1, 0))
      return false;
  } else {
    if (!vecDst(C, 0) || !vecSrc(C, 1, 0))
      return false;
  }
  if (C.Ops[1].Neg || C.Ops[1].Abs)
    return setErr(C, "multiply source modifier not allowed");
  C.D.Sub = (Hi ? 1u : 0u) | (Uns ? 2u : 0u);
  if (Uns)
    return imm16(C, 2, 0, 65535);
  return imm16(C, 2, -32768, 32767);
}
static bool encIMNMX(Ctx &C, bool Imm) {
  if (!allowedMods(C, {"I", "MIN", "MAX", "U", "U32"}))
    return false;
  if (countMod(C, "I") > 1)
    return setErr(C, "duplicate modifier I");
  if (countMod(C, "MIN") + countMod(C, "MAX") > 1)
    return setErr(C, "conflicting MIN/MAX modifiers");
  if (countMod(C, "U") + countMod(C, "U32") > 1)
    return setErr(C, "duplicate unsigned modifier");
  bool IsMax = hasMod(C, "MAX");
  bool Uns = hasMod(C, "U") || hasMod(C, "U32");
  if (Imm) {
    if (!need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
      return false;
    C.D.Sub = (IsMax ? 1u : 0u) | (Uns ? 2u : 0u);
    return imm16(C, 2, -32768, 32767);
  }
  if (!need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = 0;
  if (IsMax)
    C.D.Sub |= 1u << 1;
  if (Uns)
    C.D.Sub |= 1u << 2;
  if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
    if (C.Ops[2].Neg || C.Ops[2].Abs)
      return setErr(C, "IMNMX uniform source modifier not allowed");
    C.D.Sub |= 1u;
    C.D.S1 = C.Ops[2].Idx;
  } else {
    if (!isReg(C, 2, 'V'))
      return false;
    C.D.S1 = C.Ops[2].Idx;
  }
  C.D.S2 = 0;
  return true;
}
static bool encSHF(Ctx &C, bool Imm) {
  uint32_t Mode;
  if (!parseShiftMods(C, Imm, Mode))
    return false;
  if (Imm) {
    if (!need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
      return false;
    C.D.Sub = Mode & 3;
    C.D.Imm16 = 0;
    return imm16(C, 2, 0, 31);
  }
  if (!(C.Ops.size() == 3 || C.Ops.size() == 4))
    return setErr(C, "SHF expects 3 or 4 operands");
  bool Funnel = C.Ops.size() == 4;
  C.D.Sub = (Mode << 1) | (Funnel ? 8u : 0u);
  if (Funnel && Mode == 2)
    return setErr(C, "funnel shift with SHR.S32 is illegal");
  if (!vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  if (C.Ops[1].Neg || C.Ops[1].Abs)
    return setErr(C, "SHF source modifier not allowed");
  if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
    if (C.Ops[2].Neg || C.Ops[2].Abs)
      return setErr(C, "SHF uniform shape modifier not allowed");
    C.D.Sub |= 1u;
    C.D.S1 = C.Ops[2].Idx;
  } else {
    if (!isReg(C, 2, 'V'))
      return false;
    C.D.S1 = C.Ops[2].Idx;
  }
  if (Funnel) {
    if (!isReg(C, 3, 'V'))
      return false;
    C.D.S2 = C.Ops[3].Idx;
  } else {
    C.D.S2 = 0;
  }
  return true;
}
static bool encLOP3(Ctx &C, bool Uniform) {
  if (!noMods(C) || !need(C, 5))
    return false;
  if (Uniform) {
    if (!urDst(C, 0) || !urSrc(C, 1, 0) || !urSrc(C, 2, 1) ||
        !urSrc(C, 3, 2))
      return false;
  } else {
    if (!vecDst(C, 0) || !vecSrc(C, 1, 0) || !vecSrc(C, 2, 1) ||
        !vecSrc(C, 3, 2))
      return false;
  }
  for (int I = 1; I <= 3; ++I)
    if (C.Ops[I].Neg || C.Ops[I].Abs)
      return setErr(C, "LOP3 source modifier not allowed");
  int64_t Lut;
  if (!immRange(C, 4, 0, 255, Lut))
    return false;
  C.D.Sub = uint32_t(Lut & 0x3f);
  C.D.Reuse = uint8_t((Lut >> 6) & 3);
  return true;
}
static bool encLOPImm(Ctx &C, bool Uniform) {
  if (Uniform) {
    if (!allowedMods(C, {"I", "AND", "OR", "XOR", "SHL", "SHR", "U32", "S32",
                        "UPOPC", "UFLO", "UCTZ", "UBREV"}))
      return setErr(C, "invalid modifier");
    if (countMod(C, "I") != 1)
      return setErr(C, "missing .I modifier");
    // Determine subopcode.
    uint32_t Sub = 0xffff;
    if (hasMod(C, "AND"))
      Sub = 0;
    else if (hasMod(C, "OR"))
      Sub = 1;
    else if (hasMod(C, "XOR"))
      Sub = 2;
    else if (hasMod(C, "SHL"))
      Sub = 3;
    else if (hasMod(C, "SHR"))
      Sub = hasMod(C, "S32") ? 5 : 4;
    else if (hasMod(C, "UPOPC"))
      Sub = 8;
    else if (hasMod(C, "UFLO"))
      Sub = 9;
    else if (hasMod(C, "UCTZ"))
      Sub = 10;
    else if (hasMod(C, "UBREV"))
      Sub = 11;
    if (Sub == 0xffff)
      return setErr(C, "ULOP.I subopcode required");
    // Reject tokens that do not belong to the selected subopcode.
    for (const std::string &M : C.Mods) {
      if (M == "I")
        continue;
      bool Ok = false;
      switch (Sub) {
      case 0: Ok = M == "AND"; break;
      case 1: Ok = M == "OR"; break;
      case 2: Ok = M == "XOR"; break;
      case 3: Ok = M == "SHL"; break;
      case 4: Ok = (M == "SHR" || M == "U32"); break;
      case 5: Ok = (M == "SHR" || M == "S32"); break;
      case 8: Ok = M == "UPOPC"; break;
      case 9: Ok = M == "UFLO"; break;
      case 10: Ok = M == "UCTZ"; break;
      case 11: Ok = M == "UBREV"; break;
      }
      if (!Ok)
        return setErr(C, "conflicting ULOP.I modifier '" + M + "'");
    }
    if (!need(C, 3) || !urDst(C, 0) || !urSrc(C, 1, 0))
      return false;
    C.D.Sub = Sub;
    return imm16(C, 2, 0, 65535);
  }
  if (!allowedMods(C, {"I", "AND", "OR", "XOR", "AND_NOT", "NOT"}))
    return setErr(C, "invalid modifier");
  if (countMod(C, "I") != 1)
    return setErr(C, "missing .I modifier");
  int Ops = countMod(C, "AND") + countMod(C, "OR") + countMod(C, "XOR") +
            countMod(C, "AND_NOT") + countMod(C, "NOT");
  if (Ops > 1)
    return setErr(C, "conflicting LOP.I modifiers");
  uint32_t Sub = 0;
  if (hasMod(C, "OR"))
    Sub = 1;
  else if (hasMod(C, "XOR"))
    Sub = 2;
  else if (hasMod(C, "AND_NOT") || hasMod(C, "NOT"))
    Sub = 3;
  if (!need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  C.D.Sub = Sub;
  return imm16(C, 2, 0, 65535);
}
static bool encPRMT(Ctx &C, bool Imm) {
  if (Imm) {
    if (!allowedMods(C, {"I"}) || countMod(C, "I") != 1)
      return setErr(C, "missing or invalid .I modifier");
    if (!need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
      return false;
    C.D.Sub = 0;
    return imm16(C, 2, 0, 65535);
  }
  if (!noMods(C) || !need(C, 4) || !vecDst(C, 0) || !vecSrc(C, 1, 0) ||
      !vecSrc(C, 2, 1))
    return false;
  if (C.Ops[2].Neg || C.Ops[2].Abs)
    return setErr(C, "PRMT source modifier not allowed");
  if (C.Ops[3].Kind == Opnd::KReg && C.Ops[3].Cls == 'U') {
    if (C.Ops[3].Neg || C.Ops[3].Abs)
      return setErr(C, "PRMT uniform select modifier not allowed");
    C.D.Sub |= 1u;
    C.D.S2 = C.Ops[3].Idx;
  } else {
    if (!isReg(C, 3, 'V'))
      return false;
    C.D.S2 = C.Ops[3].Idx;
  }
  return true;
}
static bool encBITOP(Ctx &C) {
  uint32_t Sub = 0xffff;
  if (C.Mods.size() == 1) {
    if (C.Mods[0] == "POPC")
      Sub = 0;
    else if (C.Mods[0] == "BREV")
      Sub = 3;
    else if (C.Mods[0] == "CTZ")
      Sub = 4;
  } else if (C.Mods.size() == 2 && C.Mods[0] == "FLO") {
    if (C.Mods[1] == "U32")
      Sub = 1;
    else if (C.Mods[1] == "S32")
      Sub = 2;
  }
  if (Sub == 0xffff)
    return setErr(C, "BITOP requires .POPC/.FLO.U32/.FLO.S32/.BREV/.CTZ");
  if (!need(C, 2) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  if (C.Ops[1].Neg || C.Ops[1].Abs)
    return setErr(C, "BITOP source modifier not allowed");
  C.D.Sub = Sub;
  return true;
}
static bool encSEL(Ctx &C) {
  if (!noMods(C) || !need(C, 4) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  if (C.Ops[1].Neg || C.Ops[1].Abs)
    return setErr(C, "SEL source0 modifier not allowed");
  if (C.Ops[2].Kind == Opnd::KReg && C.Ops[2].Cls == 'U') {
    if (C.Ops[2].Neg || C.Ops[2].Abs)
      return setErr(C, "SEL uniform source modifier not allowed");
    C.D.Sub = 1;
    C.D.S1 = C.Ops[2].Idx;
  } else {
    if (!isReg(C, 2, 'V'))
      return false;
    C.D.Sub = 0;
    C.D.S1 = C.Ops[2].Idx;
  }
  if (!isRegAllowMod(C, 3, 'P'))
    return false;
  C.D.S2 = uint32_t((C.Ops[3].Neg ? 8u : 0u) | (C.Ops[3].Idx & 7));
  return true;
}
static bool encMOVImm(Ctx &C, bool Uniform) {
  if (!allowedMods(C, {"I", "U", "U24", "ZEXT"}))
    return false;
  if (countMod(C, "I") != 1)
    return setErr(C, "missing .I modifier");
  if (countMod(C, "U") + countMod(C, "U24") + countMod(C, "ZEXT") > 1)
    return setErr(C, "duplicate unsigned modifier");
  bool Uns = hasMod(C, "U") || hasMod(C, "U24") || hasMod(C, "ZEXT");
  if (!need(C, 2))
    return false;
  if (Uniform) {
    if (!urDst(C, 0))
      return false;
  } else {
    if (!vecDst(C, 0))
      return false;
  }
  C.D.Sub = Uns ? 1 : 0;
  if (Uns)
    return imm24(C, 1, 0, 0xffffff);
  return imm24(C, 1, -0x800000, 0x7fffff);
}
static bool encMOVHI(Ctx &C) {
  if (!allowedMods(C, {"HI"}) || countMod(C, "HI") != 1)
    return setErr(C, "missing or invalid .HI modifier");
  if (!need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  if (C.Ops[1].Neg || C.Ops[1].Abs)
    return setErr(C, "MOV.HI source modifier not allowed");
  C.D.Sub = 1;
  return imm16(C, 2, 0, 65535);
}
static bool encUMOV(Ctx &C, bool BaseHi) {
  if (!allowedMods(C, {"I", "HI"}))
    return false;
  bool Hi = hasMod(C, "HI") || BaseHi;
  if (countMod(C, "HI") > 1)
    return setErr(C, "duplicate UMOV .HI modifier");
  if (hasMod(C, "I") && Hi)
    return setErr(C, "conflicting UMOV modifiers");
  if (!need(C, 2) || !urDst(C, 0))
    return false;
  if (Hi) {
    if (!imm24(C, 1, 0, 0xffffff))
      return false;
    C.D.Sub = 1;
    return true;
  }
  C.D.Sub = 0;
  return imm24(C, 1, -0x800000, 0x7fffff);
}
static bool encUR2R(Ctx &C) {
  if (!noMods(C) || !need(C, 2))
    return false;
  C.D.Sub = 0;
  C.D.Imm16 = 0;
  return vecDst(C, 0) && urSrc(C, 1, 0);
}
static bool encReadSR(Ctx &C, bool Uniform) {
  if (!noMods(C) || !need(C, 2))
    return false;
  if (Uniform) {
    if (!urDst(C, 0))
      return false;
  } else {
    if (!vecDst(C, 0))
      return false;
  }
  if (C.Ops[1].Kind != Opnd::KSym)
    return setErr(C, "expected a special register name");
  std::string Name = upper(C.Ops[1].Sym);
  int Idx = -1;
  for (int I = 0; I < 13; ++I)
    if (Name == SrNames[I])
      Idx = I;
  if (Idx < 0)
    return setErr(C, "unknown special register '" + C.Ops[1].Sym + "'");
  C.D.Imm16 = uint32_t(Idx);
  C.D.S0 = 0;
  C.D.Sub = 0;
  return true;
}
static bool encSHFL(Ctx &C) {
  if (!allowedMods(C, {"IDX", "XOR", "UP", "DN", "DOWN"}))
    return false;
  int Modes = countMod(C, "IDX") + countMod(C, "XOR") + countMod(C, "UP") +
              countMod(C, "DN") + countMod(C, "DOWN");
  if (Modes > 1)
    return setErr(C, "conflicting SHFL mode modifiers");
  if (countMod(C, "DN") + countMod(C, "DOWN") > 1)
    return setErr(C, "duplicate SHFL mode modifier");
  uint32_t Mode = 0;
  if (hasMod(C, "XOR"))
    Mode = 1;
  else if (hasMod(C, "UP"))
    Mode = 2;
  else if (hasMod(C, "DN") || hasMod(C, "DOWN"))
    Mode = 3;
  if (!need(C, 3) || !vecDst(C, 0) || !vecSrc(C, 1, 0))
    return false;
  if (C.Ops[1].Neg || C.Ops[1].Abs)
    return setErr(C, "SHFL source modifier not allowed");
  if (C.Ops[2].Kind == Opnd::KReg) {
    if (!isReg(C, 2, 'V'))
      return false;
    C.D.Sub = Mode;
    C.D.Imm16 = C.Ops[2].Idx & 0x7f;
    return true;
  }
  if (C.Ops[2].Kind == Opnd::KImm) {
    int64_t V;
    if (!immRange(C, 2, 0, 31, V))
      return false;
    C.D.Sub = Mode | 4u;
    C.D.Imm16 = uint32_t(V);
    return true;
  }
  return setErr(C, "SHFL expects a register or immediate lane");
}
static bool encUIADD3(Ctx &C) {
  C.D.Sub = 0;
  if (!parseScaleMod(C, 4))
    return false;
  if (!need(C, 4) || !urDst(C, 0) || !urSrc(C, 1, 0) || !urSrc(C, 2, 1))
    return false;
  if (C.Ops[1].Neg)
    C.D.Sub |= 1u << 1;
  if (C.Ops[1].Abs)
    return setErr(C, "UIADD3 source0 cannot be absolute");
  if (C.Ops[2].Neg)
    C.D.Sub |= 1u << 2;
  if (C.Ops[2].Abs)
    return setErr(C, "UIADD3 source1 cannot be absolute");
  if (!urSrc(C, 3, 2))
    return false;
  if (C.Ops[3].Neg)
    C.D.Sub |= 1u << 3;
  if (C.Ops[3].Abs)
    return setErr(C, "UIADD3 source2 cannot be absolute");
  return true;
}
static bool encUIMAD(Ctx &C) {
  if (!allowedMods(C, {"HI", "U", "U32"}))
    return false;
  if (countMod(C, "HI") > 1 || countMod(C, "U") + countMod(C, "U32") > 1)
    return setErr(C, "duplicate modifier");
  bool Hi = hasMod(C, "HI");
  bool Uns = hasMod(C, "U") || hasMod(C, "U32");
  if (!need(C, 4) || !urDst(C, 0) || !urSrc(C, 1, 0) || !urSrc(C, 2, 1) ||
      !urSrc(C, 3, 2))
    return false;
  for (int I = 0; I < 4; ++I)
    if (C.Ops[I].Neg || C.Ops[I].Abs)
      return setErr(C, "UIMAD source modifier not allowed");
  C.D.Sub = (Hi ? 2u : 0u) | (Uns ? 4u : 0u);
  return true;
}
static bool encULDC(Ctx &C) {
  if (!noMods(C) || !need(C, 2) || !urDst(C, 0))
    return false;
  if (C.Ops[1].Kind != Opnd::KMem)
    return setErr(C, "ULDC expects a memory operand");
  const Opnd::MemTy &M = C.Ops[1].Mem;
  if (M.BaseCls != 'U' || M.HasIdx || M.Tmem >= 0)
    return setErr(C, "ULDC requires a uniform base register");
  if (M.Off < 0 || M.Off > 0x3ff)
    return setErr(C, "ULDC offset out of range");
  C.D.S0 = M.Base;
  C.D.Imm16 = uint32_t(M.Off);
  C.D.Sub = 0;
  return true;
}
static bool encR2UR(Ctx &C) {
  if (!noMods(C) || !need(C, 2))
    return false;
  C.D.Sub = 0;
  C.D.Imm16 = 0;
  return urDst(C, 0) && vecSrc(C, 1, 0);
}
static bool encVOTEU(Ctx &C) {
  if (!allowedMods(C, {"ANY", "ALL", "EQ"}))
    return false;
  if (countMod(C, "ANY") + countMod(C, "ALL") + countMod(C, "EQ") > 1)
    return setErr(C, "conflicting VOTEU mode modifiers");
  uint32_t Mode = 0;
  if (hasMod(C, "ALL"))
    Mode = 1;
  else if (hasMod(C, "EQ"))
    Mode = 2;
  if (!need(C, 3) || !urDst(C, 0))
    return false;
  if (!isReg(C, 1, 'A'))
    return false;
  if (!isRegAllowMod(C, 2, 'P'))
    return false;
  C.D.Sub = Mode;
  C.D.Imm16 = uint32_t((C.Ops[1].Idx << 4) | (C.Ops[2].Neg ? 8 : 0) |
                       (C.Ops[2].Idx & 7));
  return true;
}
static bool encUMSK(Ctx &C) {
  if (!allowedMods(C, {"AND", "ELS", "SET"}))
    return false;
  int Modes = countMod(C, "AND") + countMod(C, "ELS") + countMod(C, "SET");
  if (Modes != 1)
    return setErr(C, "UMSK requires exactly one of .AND/.ELS/.SET");
  uint32_t Mode = hasMod(C, "AND") ? 0 : (hasMod(C, "ELS") ? 1 : 2);
  if (Mode == 0) {
    if (!need(C, 2) || !urDst(C, 0) || !isRegAllowMod(C, 1, 'P'))
      return false;
    C.D.Sub = 0;
    C.D.S0 = 0;
    C.D.Imm16 = uint32_t((C.Ops[1].Neg ? 8 : 0) | (C.Ops[1].Idx & 7));
    return true;
  }
  if (!need(C, 1) || !urSrc(C, 0, 0))
    return false;
  C.D.Sub = Mode;
  C.D.Dst = 0;
  C.D.Imm16 = 0;
  if (C.Ops[0].Neg || C.Ops[0].Abs)
    return setErr(C, "UMSK source modifier not allowed");
  return true;
}
static bool encMem(Ctx &C, uint8_t Opcode, bool Load, bool Uniform) {
  uint32_t PolicyBit = hasMod(C, "CG") ? 1 : (hasMod(C, "WT") ? 2 : 0);
  if (PolicyBit == 1 && !Load)
    return setErr(C, "CG policy is only valid for loads");
  if (PolicyBit == 2 && Load)
    return setErr(C, "WT policy is only valid for stores");
  int Sz = -1;
  static const char *const Sizes[7] = {"U8", "S8", "U16", "S16",
                                       "32", "64", "128"};
  int SizeCount = 0;
  for (const std::string &M : C.Mods) {
    if (M == "CG" || M == "WT" || M == "UR")
      continue;
    int Found = -1;
    for (int I = 0; I < 7; ++I)
      if (M == Sizes[I])
        Found = I;
    if (Found < 0)
      return setErr(C, "invalid modifier '" + M + "'");
    Sz = Found;
    ++SizeCount;
  }
  if (SizeCount > 1)
    return setErr(C, "duplicate memory size modifier");
  if (Sz < 0)
    Sz = 4;
  bool HasUR = hasMod(C, "UR");
  if (HasUR != Uniform)
    return setErr(C, "LDG.UR/STG.UR form mismatch");
  if (Opcode == 58 || Opcode == 59) {
    if (PolicyBit != 0)
      return setErr(C, "LDS/STS does not accept a cache policy");
  }
  if (Sz == 7)
    return setErr(C, "invalid memory size");
  if (!Load && (Sz == 1 || Sz == 3))
    return setErr(C, "store size must be whole-word access");
  if (Uniform) {
    if (!need(C, 2) || !vecDst(C, 0))
      return false;
    if (C.Ops[1].Kind != Opnd::KMem)
      return setErr(C, "expected a memory operand");
    const Opnd::MemTy &M = C.Ops[1].Mem;
    if (M.BaseCls != 'U' || !M.HasIdx || M.Tmem >= 0)
      return setErr(C, "LDG.UR/STG.UR expects [UR + R + offset]");
    if ((M.Off % 4) != 0)
      return setErr(C, "uniform memory offset must be a multiple of 4");
    int64_t Slots = M.Off / 4;
    if (Slots < -64 || Slots > 63)
      return setErr(C, "uniform memory offset out of range (-256..252)");
    C.D.S0 = M.Base;
    C.D.S1 = M.Idx;
    C.D.S2 = uint32_t(Slots) & 0x7f;
    C.D.Sub = uint32_t(Sz) | (PolicyBit ? 8u : 0u);
    return true;
  }
  if (!need(C, 2) || !vecDst(C, 0))
    return false;
  if (C.Ops[1].Kind != Opnd::KMem)
    return setErr(C, "expected a memory operand");
  const Opnd::MemTy &M = C.Ops[1].Mem;
  if (M.BaseCls != 'V' || M.HasIdx || M.Tmem >= 0)
    return setErr(C, "memory operand expects [R + offset]");
  if (M.Off < -32768 || M.Off > 65535)
    return setErr(C, "memory offset out of range");
  C.D.S0 = M.Base;
  C.D.Imm16 = uint32_t(M.Off & 0xffff);
  C.D.Sub = uint32_t(Sz) | (PolicyBit ? 8u : 0u);
  return true;
}
static bool encATOM(Ctx &C) {
  static const char *const AtomNames[7] = {
      "ADD.I32", "ADD.F32", "MIN.S32", "MAX.S32", "MIN.U32", "MAX.U32",
      "EXCH"};
  // Find the opcode name as a contiguous token sequence.
  int OpCode = -1;
  std::vector<bool> Used(C.Mods.size(), false);
  for (int N = 0; N < 7; ++N) {
    std::vector<std::string> T;
    std::string Name = AtomNames[N];
    size_t P = 0;
    while (P <= Name.size()) {
      size_t D = Name.find('.', P);
      if (D == std::string::npos) {
        T.push_back(Name.substr(P));
        break;
      }
      T.push_back(Name.substr(P, D - P));
      P = D + 1;
    }
    for (size_t I = 0; I + T.size() <= C.Mods.size(); ++I) {
      bool Match = true;
      for (size_t J = 0; J < T.size(); ++J)
        if (C.Mods[I + J] != T[J])
          Match = false;
      if (Match) {
        if (OpCode >= 0)
          return setErr(C, "ambiguous ATOM operation modifier");
        OpCode = N;
        for (size_t J = 0; J < T.size(); ++J)
          Used[I + J] = true;
      }
    }
  }
  if (OpCode < 0)
    return setErr(C, "ATOM operation required");
  for (size_t I = 0; I < Used.size(); ++I)
    if (!Used[I])
      return setErr(C, "invalid ATOM modifier '" + C.Mods[I] + "'");
  if (!need(C, 4) || !vecDst(C, 0) || !vecSrc(C, 1, 0) ||
      !vecSrc(C, 2, 1))
    return false;
  for (int I = 0; I < 3; ++I)
    if (C.Ops[I].Neg || C.Ops[I].Abs)
      return setErr(C, "ATOM source modifier not allowed");
  C.D.Sub = uint32_t(OpCode << 1);
  if (C.Ops[3].Kind == Opnd::KReg && C.Ops[3].Cls == 'U') {
    if (C.Ops[3].Abs)
      return setErr(C, "ATOM uniform base modifier not allowed");
    C.D.S2 = C.Ops[3].Idx;
    if (!C.Ops[3].Neg)
      C.D.Sub |= 1u;
  } else {
    return setErr(C, "ATOM expects a uniform base register");
  }
  return true;
}
static bool encMEMBAR(Ctx &C) {
  if (!allowedMods(C, {"CTA", "GPU"}))
    return false;
  if (countMod(C, "CTA") + countMod(C, "GPU") > 1)
    return setErr(C, "conflicting MEMBAR scope modifiers");
  if (!need(C, 0))
    return false;
  C.D.Sub = hasMod(C, "GPU") ? 1 : 0;
  return true;
}
static bool encUTMA(Ctx &C) {
  if (!allowedMods(C, {"LD", "ST"}))
    return false;
  if (countMod(C, "LD") + countMod(C, "ST") > 1)
    return setErr(C, "conflicting UTMA direction modifiers");
  bool IsSt = hasMod(C, "ST");
  if (!need(C, 4))
    return false;
  int64_t Smem;
  if (!immRange(C, 0, 0, 0x7ff, Smem))
    return false;
  if (C.Ops[1].Kind != Opnd::KReg || C.Ops[1].Cls != 'U' ||
      C.Ops[2].Kind != Opnd::KReg || C.Ops[2].Cls != 'U' ||
      C.Ops[3].Kind != Opnd::KReg || C.Ops[3].Cls != 'U')
    return setErr(C, "UTMA expects three uniform registers");
  for (int I = 1; I <= 3; ++I)
    if (C.Ops[I].Neg || C.Ops[I].Abs)
      return setErr(C, "UTMA source modifier not allowed");
  C.D.Dst = uint32_t((Smem >> 4) & 0x7f);
  C.D.Sub = uint32_t(((Smem & 0xf) << 1) | (IsSt ? 1 : 0));
  C.D.S0 = C.Ops[1].Idx;
  C.D.S1 = C.Ops[2].Idx;
  C.D.S2 = C.Ops[3].Idx;
  return true;
}
static bool encUMMA(Ctx &C) {
  if (!allowedMods(C, {"I8", "INT8", "BF16", "Z", "ZERO"}))
    return false;
  if (countMod(C, "I8") + countMod(C, "INT8") > 1 ||
      countMod(C, "Z") + countMod(C, "ZERO") > 1 ||
      countMod(C, "BF16") > 1)
    return setErr(C, "duplicate UMMA modifier");
  if (hasMod(C, "BF16") && (hasMod(C, "I8") || hasMod(C, "INT8")))
    return setErr(C, "conflicting UMMA element width modifiers");
  bool IsInt8 = hasMod(C, "I8") || hasMod(C, "INT8");
  bool ZeroAcc = hasMod(C, "Z") || hasMod(C, "ZERO");
  if (!(C.Ops.size() == 3 || C.Ops.size() == 4))
    return setErr(C, "UMMA expects 3 or 4 operands");
  if (C.Ops[0].Kind != Opnd::KSym)
    return setErr(C, "UMMA expects TMEM0/TMEM1 as first operand");
  std::string T = upper(C.Ops[0].Sym);
  uint32_t Tmem;
  if (T == "TMEM0" || T == "TMEMBUF0")
    Tmem = 0;
  else if (T == "TMEM1" || T == "TMEMBUF1")
    Tmem = 1;
  else
    return setErr(C, "UMMA expects TMEM0/TMEM1 as first operand");
  int64_t RowA, RowB;
  if (!immRange(C, 1, 0, 0x7ff, RowA) || !immRange(C, 2, 0, 0x7ff, RowB))
    return false;
  uint32_t Mbar = 0;
  bool Notify = false;
  if (C.Ops.size() == 4) {
    if (C.Ops[3].Kind != Opnd::KSym)
      return setErr(C, "UMMA wait barrier expects MBARn");
    std::string B = upper(C.Ops[3].Sym);
    if (!StringRef(B).starts_with("MBAR") || B.size() != 5 ||
        !std::isdigit(static_cast<unsigned char>(B[4])))
      return setErr(C, "UMMA wait barrier expects MBAR0..MBAR7");
    int Id = B[4] - '0';
    if (Id > 7)
      return setErr(C, "UMMA wait barrier expects MBAR0..MBAR7");
    Notify = true;
    Mbar = uint32_t(Id);
  }
  C.D.Sub = uint32_t((ZeroAcc ? 4u : 0u) | (IsInt8 ? 2u : 0u) | Tmem);
  C.D.Imm24 = uint32_t(((RowB & 0x7ff) << 11) | (RowA & 0x7ff));
  C.D.Dst = uint32_t((Notify ? 0x40u : 0u) | (Mbar << 3));
  return true;
}
static bool encSYS(Ctx &C, const std::string &Base) {
  if (Base == "LDTM" || Base == "STTM") {
    bool IsLoad = Base == "LDTM";
    bool Is128;
    if (C.Mods.size() != 1)
      return setErr(C, "LDTM/STTM requires .32 or .128");
    if (C.Mods[0] == "32")
      Is128 = false;
    else if (C.Mods[0] == "128")
      Is128 = true;
    else
      return setErr(C, "LDTM/STTM requires .32 or .128");
    if (!need(C, 2) || !vecDst(C, 0))
      return false;
    if (C.Ops[1].Kind != Opnd::KMem)
      return setErr(C, "LDTM/STTM expects a memory operand");
    const Opnd::MemTy &M = C.Ops[1].Mem;
    if (Is128) {
      if (M.BaseCls != 'U' || M.HasIdx || M.Tmem >= 0)
        return setErr(C, "LDTM.128/STTM.128 expects [UR + offset]");
      if (M.Off < 0 || M.Off > 0x3f)
        return setErr(C, "LDTM.128/STTM.128 coordinate out of range");
      C.D.Sub = IsLoad ? 1 : 10;
      C.D.S0 = M.Base;
      C.D.Imm16 = uint32_t(M.Off);
      return true;
    }
    if (M.BaseCls != 'V' || M.HasIdx)
      return setErr(C, "LDTM.32/STTM.32 expects [R + offset]");
    int64_t Tmem = M.Tmem >= 0 ? M.Tmem : (M.Off & 0x3f);
    if (M.Tmem >= 0 && M.Off != 0)
      return setErr(C, "TMEM buffer cannot be combined with an offset");
    if (Tmem < 0 || Tmem > 1)
      return setErr(C, "LDTM.32/STTM.32 tmem buffer out of range");
    C.D.Sub = IsLoad ? 0 : 2;
    C.D.S0 = M.Base;
    C.D.Imm16 = uint32_t(Tmem);
    return true;
  }
  if (Base == "BAR") {
    if (!allowedMods(C, {"SYNC", "ARV"}))
      return false;
    if (countMod(C, "SYNC") + countMod(C, "ARV") != 1)
      return setErr(C, "BAR requires .SYNC or .ARV");
    if (!need(C, 2))
      return false;
    int64_t Bar, Cnt;
    if (!immRange(C, 0, 0, 7, Bar) || !immRange(C, 1, 0, 8, Cnt))
      return false;
    C.D.Sub = hasMod(C, "SYNC") ? 3 : 4;
    C.D.Imm16 = uint32_t((Cnt << 7) | Bar);
    return true;
  }
  if (Base == "MBAR") {
    if (!allowedMods(C, {"INIT", "ARRIVE", "WAIT"}))
      return false;
    if (countMod(C, "INIT") + countMod(C, "ARRIVE") + countMod(C, "WAIT") !=
        1)
      return setErr(C, "MBAR requires .INIT/.ARRIVE/.WAIT");
    if (hasMod(C, "INIT")) {
      if (!need(C, 2))
        return false;
      int64_t Id, Cnt;
      if (!immRange(C, 0, 0, 7, Id) || !immRange(C, 1, 0, 511, Cnt))
        return false;
      C.D.Sub = 5;
      C.D.Imm16 = uint32_t((Cnt << 3) | Id);
      return true;
    }
    if (hasMod(C, "ARRIVE")) {
      if (!need(C, 1))
        return false;
      int64_t Id;
      if (!immRange(C, 0, 0, 7, Id))
        return false;
      C.D.Sub = 6;
      C.D.Imm16 = uint32_t(Id);
      return true;
    }
    if (!need(C, 2))
      return false;
    int64_t Id;
    if (!immRange(C, 0, 0, 7, Id))
      return false;
    if (!isReg(C, 1, 'U'))
      return false;
    C.D.Sub = 7;
    C.D.Imm16 = uint32_t(Id);
    C.D.S0 = C.Ops[1].Idx;
    return true;
  }
  if (Base == "SETMAXREG") {
    if (!allowedMods(C, {"DEC", "INC"}))
      return false;
    if (countMod(C, "DEC") + countMod(C, "INC") != 1)
      return setErr(C, "SETMAXREG requires .DEC or .INC");
    if (!need(C, 1))
      return false;
    int64_t Target;
    if (!immRange(C, 0, 8, 128, Target))
      return false;
    if ((Target % 8) != 0)
      return setErr(C, "SETMAXREG target must be a multiple of 8");
    C.D.Sub = hasMod(C, "INC") ? 9 : 8;
    C.D.Imm16 = uint32_t(Target);
    return true;
  }
  return setErr(C, "unknown SYS_CTRL_OP pseudo mnemonic");
}

static bool isSysPseudo(const std::string &Base) {
  return Base == "LDTM" || Base == "STTM" || Base == "BAR" || Base == "MBAR" ||
         Base == "SETMAXREG";
}
static bool isLutOpcodeParser(uint8_t Op) { return Op == 22 || Op == 39; }

static bool dispatch(Ctx &C, const std::vector<std::string> &Parts) {
  const std::string &Base = Parts[0];
  if (Base == "SYS_CTRL_OP")
    return setErr(C, "unrecognized instruction mnemonic 'SYS_CTRL_OP'");
  if (isSysPseudo(Base)) {
    if (!encSYS(C, Base))
      return false;
    C.D.Opcode = 63;
    return true;
  }
  if (Base == "FMNMX3") {
    if (!encFMNMX(C, true))
      return false;
    C.D.Opcode = 6;
    return true;
  }
  if (Base == "IDP4A") {
    if (!encIMAD(C, true))
      return false;
    C.D.Opcode = 16;
    return true;
  }
  if (Base == "MOV") {
    if (hasMod(C, "HI")) {
      if (!encMOVHI(C))
        return false;
      C.D.Opcode = 31;
    } else if (hasMod(C, "I")) {
      if (!encMOVImm(C, false))
        return false;
      C.D.Opcode = 30;
    } else {
      return setErr(C, "unrecognized instruction mnemonic 'MOV'");
    }
    return true;
  }
  if (Base == "UMOV") {
    bool Hi = hasMod(C, "HI");
    if (!Hi && !hasMod(C, "I"))
      return setErr(C, "unrecognized instruction mnemonic 'UMOV'");
    if (!encUMOV(C, Hi))
      return false;
    C.D.Opcode = 42;
    return true;
  }
  if (Base == "FADD" && hasMod(C, "I")) {
    if (!encFPImm(C, false))
      return false;
    C.D.Opcode = 4;
    return true;
  }
  if (Base == "FMUL" && hasMod(C, "I")) {
    if (!encFPImm(C, true))
      return false;
    C.D.Opcode = 5;
    return true;
  }
  if (Base == "FSETP" && hasMod(C, "I")) {
    if (!encFSETP(C, true))
      return false;
    C.D.Opcode = 8;
    return true;
  }
  if (Base == "ISETP" && hasMod(C, "I")) {
    if (!encISETP(C, true, false))
      return false;
    C.D.Opcode = 28;
    return true;
  }
  if (Base == "UISETP" && hasMod(C, "I")) {
    if (!encISETP(C, true, true))
      return false;
    C.D.Opcode = 46;
    return true;
  }
  if (Base == "IMNMX" && hasMod(C, "I")) {
    if (!encIMNMX(C, true))
      return false;
    C.D.Opcode = 19;
    return true;
  }
  if (Base == "SHF" && hasMod(C, "I")) {
    if (!encSHF(C, true))
      return false;
    C.D.Opcode = 21;
    return true;
  }
  if (Base == "LOP" && hasMod(C, "I")) {
    if (!encLOPImm(C, false))
      return false;
    C.D.Opcode = 23;
    return true;
  }
  if (Base == "ULOP" && hasMod(C, "I")) {
    if (!encLOPImm(C, true))
      return false;
    C.D.Opcode = 40;
    return true;
  }
  if (Base == "PRMT" && hasMod(C, "I")) {
    if (!encPRMT(C, true))
      return false;
    C.D.Opcode = 25;
    return true;
  }
  if (Base == "IMUL" && hasMod(C, "I")) {
    if (!encMulImm(C, false))
      return false;
    C.D.Opcode = 17;
    return true;
  }
  if (Base == "UIMUL" && hasMod(C, "I")) {
    if (!encMulImm(C, true))
      return false;
    C.D.Opcode = 38;
    return true;
  }
  if (Base == "IADD" && hasMod(C, "I")) {
    if (!encIADDImm(C, false))
      return false;
    C.D.Opcode = 15;
    return true;
  }
  if (Base == "UIADD" && hasMod(C, "I")) {
    if (!encIADDImm(C, true))
      return false;
    C.D.Opcode = 36;
    return true;
  }
  if (Base == "LDG" || Base == "STG") {
    bool Load = Base == "LDG";
    bool UR = hasMod(C, "UR");
    uint8_t Op = Load ? (UR ? 54 : 53) : (UR ? 56 : 55);
    if (!encMem(C, Op, Load, UR))
      return false;
    C.D.Opcode = Op;
    return true;
  }
  if (Base == "LDS") {
    if (!encMem(C, 58, true, false))
      return false;
    C.D.Opcode = 58;
    return true;
  }
  if (Base == "STS") {
    if (!encMem(C, 59, false, false))
      return false;
    C.D.Opcode = 59;
    return true;
  }
  if (Base == "ATOM") {
    if (!encATOM(C))
      return false;
    C.D.Opcode = 57;
    return true;
  }
  if (Base == "MEMBAR") {
    if (!encMEMBAR(C))
      return false;
    C.D.Opcode = 60;
    return true;
  }
  if (Base == "UTMA") {
    if (!encUTMA(C))
      return false;
    C.D.Opcode = 61;
    return true;
  }
  if (Base == "UMMA") {
    if (!encUMMA(C))
      return false;
    C.D.Opcode = 62;
    return true;
  }

  auto Finish = [&](bool Ok, uint8_t Op) -> bool {
    if (!Ok)
      return false;
    C.D.Opcode = Op;
    return true;
  };

  if (Base == "NOP") {
    if (!noMods(C) || !need(C, 0))
      return false;
    C.D.Dst = 127;
    C.D.Imm24 = 0;
    C.D.Sub = 0;
    return Finish(true, 0);
  }
  if (Base == "EXIT") {
    if (!noMods(C) || !need(C, 0))
      return false;
    C.D.Dst = 0;
    C.D.Imm24 = 0;
    C.D.Sub = 0;
    return Finish(true, 52);
  }
  if (Base == "FFMA")
    return Finish(encFFMA(C), 1);
  if (Base == "FADD")
    return Finish(encFADD(C), 2);
  if (Base == "FMUL")
    return Finish(encFMUL(C), 3);
  if (Base == "FMNMX")
    return Finish(encFMNMX(C, false), 6);
  if (Base == "FSETP")
    return Finish(encFSETP(C, false), 7);
  if (Base == "F2BF2")
    return Finish(encF2BF2(C), 9);
  if (Base == "BF2F")
    return Finish(encBF2F(C), 10);
  if (Base == "F2I")
    return Finish(encF2I(C), 11);
  if (Base == "I2F")
    return Finish(encI2F(C), 12);
  if (Base == "MUFU")
    return Finish(encMUFU(C), 13);
  if (Base == "IADD3")
    return Finish(encIADD3(C), 14);
  if (Base == "IMAD")
    return Finish(encIMAD(C, false), 16);
  if (Base == "IMNMX")
    return Finish(encIMNMX(C, false), 18);
  if (Base == "SHF")
    return Finish(encSHF(C, false), 20);
  if (Base == "LOP3")
    return Finish(encLOP3(C, false), 22);
  if (Base == "PRMT")
    return Finish(encPRMT(C, false), 24);
  if (Base == "BITOP")
    return Finish(encBITOP(C), 26);
  if (Base == "ISETP")
    return Finish(encISETP(C, false, false), 27);
  if (Base == "SEL")
    return Finish(encSEL(C), 29);
  if (Base == "UR2R")
    return Finish(encUR2R(C), 32);
  if (Base == "S2R")
    return Finish(encReadSR(C, false), 33);
  if (Base == "SHFL")
    return Finish(encSHFL(C), 34);
  if (Base == "UIADD3")
    return Finish(encUIADD3(C), 35);
  if (Base == "UIMAD")
    return Finish(encUIMAD(C), 37);
  if (Base == "ULOP3")
    return Finish(encLOP3(C, true), 39);
  if (Base == "ULDC")
    return Finish(encULDC(C), 41);
  if (Base == "S2UR")
    return Finish(encReadSR(C, true), 43);
  if (Base == "R2UR")
    return Finish(encR2UR(C), 44);
  if (Base == "UISETP")
    return Finish(encISETP(C, false, true), 45);
  if (Base == "VOTEU")
    return Finish(encVOTEU(C), 47);
  if (Base == "UMSK")
    return Finish(encUMSK(C), 48);
  if (Base == "BRA") {
    if (!allowedMods(C, {"EMP", "NEMP"}))
      return false;
    if (countMod(C, "EMP") + countMod(C, "NEMP") > 1)
      return setErr(C, "conflicting BRA modifiers");
    if (countMod(C, "EMP") > 1 || countMod(C, "NEMP") > 1)
      return setErr(C, "duplicate BRA modifier");
    if (!need(C, 1))
      return false;
    C.D.Dst = 0;
    C.D.Sub = hasMod(C, "EMP") ? 1 : (hasMod(C, "NEMP") ? 2 : 0);
    if (!setBranchTarget(C, 0))
      return false;
    return Finish(true, 49);
  }
  if (Base == "CALL") {
    if (!noMods(C) || !need(C, 2) || !urDst(C, 0))
      return false;
    C.D.Sub = 0;
    if (!setBranchTarget(C, 1))
      return false;
    return Finish(true, 50);
  }
  if (Base == "RET") {
    if (!noMods(C) || !need(C, 1) || !urSrc(C, 0, 0))
      return false;
    if (C.Ops[0].Neg || C.Ops[0].Abs)
      return setErr(C, "RET source modifier not allowed");
    C.D.Dst = 0;
    C.D.Imm16 = 0;
    C.D.Sub = 0;
    return Finish(true, 51);
  }
  return setErr(C, "unrecognized instruction mnemonic '" + Base + "'");
}

} // namespace

bool llvm::KGPU::parseKasmLine(StringRef Line, DecodedInst &Out,
                               bool RequireControl, std::string &Err) {
  Err.clear();
  // Strip comments.
  size_t Comment = Line.find_first_of(";#");
  if (Comment != StringRef::npos)
    Line = Line.slice(0, Comment);
  Line = trimStr(Line);
  if (Line.empty()) {
    Err = "empty instruction";
    return false;
  }
  DecodedInst D;
  uint32_t CtrlFields = 0;
  if (Line.front() == '[') {
    size_t End = Line.find(']');
    if (End == StringRef::npos) {
      Err = "unterminated control block";
      return false;
    }
    StringRef Inner = Line.slice(1, End);
    if (!parseControlBlock(Inner, D, CtrlFields, Err))
      return false;
    Line = trimStr(Line.drop_front(End + 1));
    if (Line.empty()) {
      Err = "control block without instruction";
      return false;
    }
  }
  // Optional trailing control block (must be the final token and look like a
  // control block, not a memory operand).
  if (!Line.empty() && Line.back() == ']') {
    size_t Open = Line.rfind('[');
    if (Open != StringRef::npos) {
      StringRef Inner = Line.slice(Open + 1, Line.size() - 1);
      std::string U = upper(trimStr(Inner));
      bool LooksCtrl = Inner.find('=') != StringRef::npos || U == "YIELD" ||
                       U.find("YIELD") != std::string::npos;
      if (LooksCtrl) {
        if (CtrlFields != 0) {
          Err = "multiple control blocks";
          return false;
        }
        if (!parseControlBlock(Inner, D, CtrlFields, Err))
          return false;
        Line = trimStr(Line.slice(0, Open));
        if (Line.empty()) {
          Err = "control block without instruction";
          return false;
        }
      }
    }
  }
  if (RequireControl && CtrlFields == 0) {
    Err = "exact mode requires an explicit control block";
    return false;
  }
  uint8_t InputReuse = D.Reuse;
  // Predicate guard.
  bool HadPred = false, GuardUniform = false;
  if (!Line.empty() && Line.front() == '@') {
    StringRef Rest = Line.drop_front(1);
    size_t P = 0;
    while (P < Rest.size() &&
           !std::isspace(static_cast<unsigned char>(Rest[P])))
      ++P;
    StringRef PredTok = Rest.slice(0, P);
    bool SuffixNeg = PredTok.size() > 1 && PredTok.back() == '!';
    if (SuffixNeg)
      PredTok = PredTok.drop_back();
    Opnd PR;
    if (!parseRegToken(PredTok, PR) || (PR.Cls != 'P' && PR.Cls != 'A')) {
      Err = "invalid predicate guard";
      return false;
    }
    if (PR.Abs) {
      Err = "invalid predicate guard";
      return false;
    }
    if (SuffixNeg)
      PR.Neg = !PR.Neg;
    D.PredId = uint8_t(PR.Idx & 7);
    D.PredInv = PR.Neg ? 1 : 0;
    GuardUniform = PR.Cls == 'A';
    HadPred = true;
    Line = trimStr(Rest.drop_front(P));
    if (Line.empty()) {
      Err = "predicate guard without instruction";
      return false;
    }
  }
  // Mnemonic.
  size_t Sp = 0;
  while (Sp < Line.size() && !std::isspace(static_cast<unsigned char>(Line[Sp])))
    ++Sp;
  StringRef Mnem = Line.slice(0, Sp);
  StringRef Rest = trimStr(Line.drop_front(Sp));
  if (Mnem.empty()) {
    Err = "missing instruction mnemonic";
    return false;
  }
  std::string UpperMnem = upper(Mnem);
  std::vector<std::string> Parts;
  {
    size_t P = 0;
    while (P <= UpperMnem.size()) {
      size_t DPos = UpperMnem.find('.', P);
      if (DPos == std::string::npos) {
        Parts.push_back(UpperMnem.substr(P));
        break;
      }
      Parts.push_back(UpperMnem.substr(P, DPos - P));
      P = DPos + 1;
    }
  }
  if (Parts.empty() || Parts[0].empty()) {
    Err = "invalid instruction mnemonic";
    return false;
  }
  Ctx C;
  C.D = D;
  for (size_t I = 1; I < Parts.size(); ++I)
    if (Parts[I].empty()) {
      Err = "invalid instruction mnemonic";
      return false;
    }
  C.Mods.assign(Parts.begin() + 1, Parts.end());
  // Legacy spelling: IMAD.IDP4A.<...> == IDP4A.<...>.
  if (Parts[0] == "IMAD" && Parts.size() > 1 && Parts[1] == "IDP4A") {
    Parts[0] = "IDP4A";
    Parts.erase(Parts.begin() + 1);
    C.Mods.erase(C.Mods.begin());
  }
  std::vector<std::string> OpTexts;
  if (!splitOperands(Rest, OpTexts, Err))
    return false;
  for (const std::string &OT : OpTexts) {
    Opnd O;
    if (!parseOperand(OT, O, Err))
      return false;
    C.Ops.push_back(O);
  }
  if (!dispatch(C, Parts)) {
    Err = C.Err;
    return false;
  }
  C.D.Fmt = getOpcodeFormat(C.D.Opcode);
  if (isLutOpcodeParser(C.D.Opcode) && (CtrlFields & CF_Reuse)) {
    if (InputReuse != C.D.Reuse) {
      Err = "control reuse conflicts with LOP3 LUT high bits";
      return false;
    }
  }
  if (HadPred && C.D.PredId != 7) {
    bool UniformOp = isUniformFor(C.D);
    if (GuardUniform != UniformOp) {
      Err = std::string(C.D.Opcode < NumOpcodes ? getOpcodeName(C.D.Opcode)
                                                : "instruction") +
            " has the wrong guard predicate class";
      return false;
    }
  }
  if (!validateInst(C.D, Err))
    return false;
  Out = C.D;
  return true;
}

