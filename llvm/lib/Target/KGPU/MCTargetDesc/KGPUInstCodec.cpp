//===-- KGPUInstCodec.cpp - K-ISA bit exact codec and text support --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
//
//===----------------------------------------------------------------------===//

#include "KGPUInstCodec.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace llvm;
using namespace llvm::KGPU;

static const char *const OpcodeNames[NumOpcodes] = {
    "NOP",    "FFMA",   "FADD",    "FMUL",   "FADD.I",  "FMUL.I",   "FMNMX",
    "FSETP",  "FSETP.I","F2BF2",   "BF2F",   "F2I",     "I2F",      "MUFU",
    "IADD3",  "IADD.I", "IMAD",    "IMUL.I", "IMNMX",   "IMNMX.I",  "SHF",
    "SHF.I",  "LOP3",   "LOP.I",   "PRMT",   "PRMT.I",  "BITOP",    "ISETP",
    "ISETP.I","SEL",    "MOV.I",   "MOV.HI", "UR2R",    "S2R",      "SHFL",
    "UIADD3", "UIADD.I","UIMAD",   "UIMUL.I","ULOP3",   "ULOP.I",   "ULDC",
    "UMOV.I", "S2UR",   "R2UR",    "UISETP", "UISETP.I","VOTEU",    "UMSK",
    "BRA",    "CALL",   "RET",     "EXIT",   "LDG",     "LDG.UR",   "STG",
    "STG.UR", "ATOM",   "LDS",     "STS",    "MEMBAR",  "UTMA",     "UMMA",
    "SYS_CTRL_OP"};

static const InstFormat OpcodeFormats[NumOpcodes] = {
    InstFormat::I24, // 0 NOP
    InstFormat::R,   // 1 FFMA
    InstFormat::R,   // 2 FADD
    InstFormat::R,   // 3 FMUL
    InstFormat::I16, // 4 FADD.I
    InstFormat::I16, // 5 FMUL.I
    InstFormat::R,   // 6 FMNMX
    InstFormat::R,   // 7 FSETP
    InstFormat::I16, // 8 FSETP.I
    InstFormat::R,   // 9 F2BF2
    InstFormat::I16, // 10 BF2F
    InstFormat::I16, // 11 F2I
    InstFormat::I16, // 12 I2F
    InstFormat::I16, // 13 MUFU
    InstFormat::R,   // 14 IADD3
    InstFormat::I16, // 15 IADD.I
    InstFormat::R,   // 16 IMAD
    InstFormat::I16, // 17 IMUL.I
    InstFormat::R,   // 18 IMNMX
    InstFormat::I16, // 19 IMNMX.I
    InstFormat::R,   // 20 SHF
    InstFormat::I16, // 21 SHF.I
    InstFormat::R,   // 22 LOP3
    InstFormat::I16, // 23 LOP.I
    InstFormat::R,   // 24 PRMT
    InstFormat::I16, // 25 PRMT.I
    InstFormat::I16, // 26 BITOP
    InstFormat::R,   // 27 ISETP
    InstFormat::I16, // 28 ISETP.I
    InstFormat::R,   // 29 SEL
    InstFormat::I24, // 30 MOV.I
    InstFormat::I16, // 31 MOV.HI
    InstFormat::I16, // 32 UR2R
    InstFormat::I16, // 33 S2R
    InstFormat::I16, // 34 SHFL
    InstFormat::R,   // 35 UIADD3
    InstFormat::I16, // 36 UIADD.I
    InstFormat::R,   // 37 UIMAD
    InstFormat::I16, // 38 UIMUL.I
    InstFormat::R,   // 39 ULOP3
    InstFormat::I16, // 40 ULOP.I
    InstFormat::I16, // 41 ULDC
    InstFormat::I24, // 42 UMOV.I
    InstFormat::I16, // 43 S2UR
    InstFormat::I16, // 44 R2UR
    InstFormat::R,   // 45 UISETP
    InstFormat::I16, // 46 UISETP.I
    InstFormat::I16, // 47 VOTEU
    InstFormat::I16, // 48 UMSK
    InstFormat::I24, // 49 BRA
    InstFormat::I24, // 50 CALL
    InstFormat::I16, // 51 RET
    InstFormat::I24, // 52 EXIT
    InstFormat::I16, // 53 LDG
    InstFormat::R,   // 54 LDG.UR
    InstFormat::I16, // 55 STG
    InstFormat::R,   // 56 STG.UR
    InstFormat::R,   // 57 ATOM
    InstFormat::I16, // 58 LDS
    InstFormat::I16, // 59 STS
    InstFormat::I16, // 60 MEMBAR
    InstFormat::R,   // 61 UTMA
    InstFormat::I24, // 62 UMMA
    InstFormat::I16, // 63 SYS_CTRL_OP
};

static const char *const CmpNames[8] = {"LT", "LE", "EQ", "NE",
                                        "GT", "GE", "NUM", "NAN"};
static const char *const MufuNames[7] = {"EX2", "LG2", "RCP", "RSQ",
                                         "TANH", "SIN", "COS"};
static const char *const AtomNames[7] = {"ADD.I32", "ADD.F32", "MIN.S32",
                                         "MAX.S32", "MIN.U32", "MAX.U32",
                                         "EXCH"};
static const char *const BitopNames[5] = {"POPC", "FLO.U32", "FLO.S32",
                                          "BREV", "CTZ"};
static const char *const SizeNames[7] = {"U8", "S8", "U16", "S16",
                                         "32", "64", "128"};

static const char *const SrNames[13] = {
    "SR_LANEID", "SR_WARPID",  "SR_CTAID_X",   "SR_CTAID_Y",
    "SR_CTAID_Z","SR_TID_X",   "SR_SMID",      "SR_HW_WARP_SLOT",
    "SR_AMASK",  "SR_CLOCK_LO","SR_CLOCK_HI",  "SR_TC_ROW",
    "SR_TC_COL"};

static const char *ulopImmName(uint32_t Sub) {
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
  default: return nullptr;
  }
}

InstFormat llvm::KGPU::getOpcodeFormat(uint8_t Opcode) {
  return Opcode < NumOpcodes ? OpcodeFormats[Opcode] : InstFormat::R;
}

const char *llvm::KGPU::getOpcodeName(uint8_t Opcode) {
  return Opcode < NumOpcodes ? OpcodeNames[Opcode] : "UNKNOWN";
}

bool llvm::KGPU::isBranchOrCall(uint8_t Opcode) {
  return Opcode == 49 || Opcode == 50;
}

bool llvm::KGPU::isUniformGuardOpcode(uint8_t Opcode) {
  switch (Opcode) {
  case 0:  // NOP
  case 35: // UIADD3
  case 36: // UIADD.I
  case 37: // UIMAD
  case 38: // UIMUL.I
  case 39: // ULOP3
  case 40: // ULOP.I
  case 41: // ULDC
  case 42: // UMOV.I
  case 43: // S2UR
  case 44: // R2UR
  case 45: // UISETP
  case 46: // UISETP.I
  case 47: // VOTEU
  case 48: // UMSK
  case 49: // BRA
  case 50: // CALL
  case 51: // RET
  case 52: // EXIT
  case 60: // MEMBAR
  case 61: // UTMA
  case 62: // UMMA
    return true;
  case 63: // SYS_CTRL_OP: BAR/MBAR/SETMAXREG are uniform, LDTM/STTM are vector.
    return false;
  default:
    return false;
  }
}

static bool isLutOpcode(uint8_t Op) { return Op == 22 || Op == 39; }

static bool fail(std::string &Err, const char *Msg) {
  if (Err.empty())
    Err = Msg;
  return false;
}

// ---------------------------------------------------------------------------
// Validation & packing
// ---------------------------------------------------------------------------
static bool checkGPR(std::string &Err, uint32_t V, const char *Name) {
  if (V > 127) {
    Err = std::string(Name) + " out of range";
    return false;
  }
  return true;
}
static bool checkUR(std::string &Err, uint32_t V, const char *Name) {
  if (V > 31) {
    Err = std::string(Name) + " out of range";
    return false;
  }
  return true;
}
static bool checkPred(std::string &Err, uint32_t V, const char *Name) {
  if (V > 7) {
    Err = std::string(Name) + " out of range";
    return false;
  }
  return true;
}
static bool checkSimpleURField(std::string &Err, uint32_t V, const char *Name) {
  return checkUR(Err, V, Name);
}

static bool alignCheck(std::string &Err, uint8_t Opcode, uint32_t Size,
                       uint32_t Dst, const char *What) {
  uint8_t W = (Size == 5) ? 2 : ((Size == 6) ? 3 : 0);
  if (W >= 2 && Dst != 127) {
    uint32_t Span = (W == 3) ? 4 : 2;
    if ((Dst % Span) != 0) {
      Err = std::string(What) + " destination must be " + std::to_string(Span) +
            "-aligned";
      return false;
    }
  }
  return true;
}

static bool validateSYS(const DecodedInst &In, std::string &Err) {
  uint32_t Sub = In.Sub & 0xf;
  switch (Sub) {
  case 0: // LDTM.32
  case 2: // STTM.32
    if (!checkGPR(Err, In.Dst, "dst") || !checkGPR(Err, In.S0, "src0"))
      return false;
    if (In.Imm16 > 1)
      return fail(Err, "LDTM.32/STTM.32 reserved immediate bits");
    return true;
  case 1: // LDTM.128
  case 10: // STTM.128
    if (!checkGPR(Err, In.Dst, "dst") || !checkUR(Err, In.S0, "coord"))
      return false;
    if (In.Imm16 > 0x3f)
      return fail(Err, "LDTM.128/STTM.128 reserved immediate bits");
    if (In.Dst != 127 && (In.Dst % 4) != 0)
      return fail(Err, "LDTM.128/STTM.128 destination must be 4-aligned");
    return true;
  case 3: // BAR.SYNC
  case 4: // BAR.ARV
    if (In.Dst != 0 || In.S0 != 0)
      return fail(Err, "BAR reserved Dst/Src0 bits");
    if ((In.Imm16 & ~0x7ffU) != 0 || (In.Imm16 & 0x78U) != 0)
      return fail(Err, "BAR reserved immediate bits");
    if (((In.Imm16 >> 7) & 0xf) > 8)
      return fail(Err, "BAR count out of range");
    return true;
  case 5: // MBAR.INIT
    if (In.Dst != 0 || In.S0 != 0)
      return fail(Err, "MBAR.INIT reserved Dst/Src0 bits");
    if ((In.Imm16 & 0xf000U) != 0)
      return fail(Err, "MBAR.INIT reserved immediate bits");
    return true;
  case 6: // MBAR.ARRIVE
    if (In.Dst != 0 || In.S0 != 0)
      return fail(Err, "MBAR.ARRIVE reserved Dst/Src0 bits");
    if ((In.Imm16 & ~0x7U) != 0)
      return fail(Err, "MBAR.ARRIVE reserved immediate bits");
    return true;
  case 7: // MBAR.WAIT
    if (In.Dst != 0 || !checkUR(Err, In.S0, "phase"))
      return false;
    if ((In.Imm16 & ~0x7U) != 0)
      return fail(Err, "MBAR.WAIT reserved immediate bits");
    return true;
  case 8: // SETMAXREG.DEC
  case 9: // SETMAXREG.INC
    if (In.Dst != 0 || In.S0 != 0)
      return fail(Err, "SETMAXREG reserved Dst/Src0 bits");
    if ((In.Imm16 & ~0xffU) != 0)
      return fail(Err, "SETMAXREG reserved immediate bits");
    if (In.Imm16 < 8 || In.Imm16 > 128 || (In.Imm16 & 7) != 0)
      return fail(Err, "SETMAXREG target must be a multiple of 8 in 8..128");
    return true;
  default:
    return fail(Err, "unknown SYS_CTRL_OP subopcode");
  }
}

bool llvm::KGPU::validateInst(const DecodedInst &In, std::string &Err) {
  Err.clear();
  if (In.Opcode >= NumOpcodes)
    return fail(Err, "opcode out of range");
  if (In.WrSB == 6 || In.RdSB == 6)
    return fail(Err, "reserved scoreboard 6");
  if (In.Stall > 15 || In.Yield > 1 || In.WrSB > 7 || In.RdSB > 7 ||
      In.WaitMask > 63 || In.Reuse > 3 || In.PredInv > 1 || In.PredId > 7)
    return fail(Err, "control header field out of range");
  if (In.Fmt != getOpcodeFormat(In.Opcode))
    return fail(Err, "format mismatch");
  uint8_t Op = In.Opcode;
  uint32_t Dst = In.Dst, S0 = In.S0, S1 = In.S1, S2 = In.S2;
  uint32_t Sub = In.Sub, Imm16 = In.Imm16, Imm24 = In.Imm24;

  // Common scoreboard/RZ rule from kasm_cli verify_binary_hazards.
  if (Dst == 127 && In.WrSB != 7)
    return fail(Err, "RZ destination must not write a scoreboard");

  switch (Op) {
  case 0: // NOP
    if (Dst != 127 || Imm24 != 0 || Sub != 0)
      return fail(Err, "NOP reserved payload bits");
    return true;
  case 1: // FFMA
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    if ((Sub & 0x21) == 0x21)
      return fail(Err, "FFMA dual uniform sources");
    if ((Sub & 0x20) && !checkUR(Err, S1, "src1"))
      return false;
    if ((Sub & 0x01) && !checkUR(Err, S2, "src2"))
      return false;
    if (!(Sub & 0x20) && !checkGPR(Err, S1, "src1"))
      return false;
    if (!(Sub & 0x01) && !checkGPR(Err, S2, "src2"))
      return false;
    return true;
  case 2: // FADD: s1=RZ, bits2/5 reserved
    if (Sub & 0x24)
      return fail(Err, "FADD reserved sub bits");
    if (S1 != 127)
      return fail(Err, "FADD Src1 must be RZ");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    if ((Sub & 1) ? !checkUR(Err, S2, "src2") : !checkGPR(Err, S2, "src2"))
      return false;
    return true;
  case 3: // FMUL: s2=RZ, bit3 reserved
    if (Sub & 0x08)
      return fail(Err, "FMUL reserved sub bit");
    if (S2 != 127)
      return fail(Err, "FMUL Src2 must be RZ");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    if ((Sub & 1) ? !checkUR(Err, S1, "src1") : !checkGPR(Err, S1, "src1"))
      return false;
    return true;
  case 4: // FADD.I
  case 5: // FMUL.I
    if (Sub & ~0x3U)
      return fail(Err, "FADD.I/FMUL.I reserved sub bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 6: { // FMNMX
    if (Sub & ~0x3fU)
      return fail(Err, "FMNMX sub out of range");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    bool Is3 = (Sub & 0x10) != 0;
    if ((Sub & 0x01) ? !checkUR(Err, S1, "src1") : !checkGPR(Err, S1, "src1"))
      return false;
    if (!Is3) {
      if (Sub & 0x20)
        return fail(Err, "FMNMX 2-src reserved src2 UR bit");
      if (S2 != 127)
        return fail(Err, "FMNMX 2-src Src2 must be RZ");
    } else {
      if ((Sub & 0x20) && (Sub & 0x01))
        return fail(Err, "FMNMX dual uniform sources");
      if ((Sub & 0x20) ? !checkUR(Err, S2, "src2") : !checkGPR(Err, S2, "src2"))
        return false;
    }
    return true;
  }
  case 7: { // FSETP
    if (Sub & ~0xfU)
      return fail(Err, "FSETP reserved sub bits");
    if (!checkPred(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    if ((Sub & 1) ? !checkUR(Err, S1, "src1") : !checkGPR(Err, S1, "src1"))
      return false;
    if ((S2 & 0x40) != 0 || ((S2 >> 4) & 3) > 2)
      return fail(Err, "FSETP invalid predicate combiner");
    return true;
  }
  case 8: // FSETP.I
    if (Sub & ~0x7U)
      return fail(Err, "FSETP.I reserved sub bit");
    if (!checkPred(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 9: // F2BF2
    if (Sub != 0)
      return fail(Err, "F2BF2 reserved sub bits");
    if (S2 != 0)
      return fail(Err, "F2BF2 reserved Src2 bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0") ||
        !checkGPR(Err, S1, "src1"))
      return false;
    return true;
  case 10: // BF2F
    if ((Sub & ~0x1U) != 0 || Imm16 != 0)
      return fail(Err, "BF2F reserved bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 11: // F2I
    if ((Sub & ~0x3U) != 0 || Imm16 != 0)
      return fail(Err, "F2I reserved bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 12: // I2F
    if ((Sub & ~0x1U) != 0 || Imm16 != 0)
      return fail(Err, "I2F reserved bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 13: // MUFU
    if (Sub > 6 || Imm16 != 0)
      return fail(Err, "MUFU subopcode out of range");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 14: // IADD3
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0") ||
        !checkGPR(Err, S1, "src1"))
      return false;
    if ((Sub & 1) ? !checkUR(Err, S2, "src2") : !checkGPR(Err, S2, "src2"))
      return false;
    return true;
  case 15: // IADD.I
    if (Sub & ~0x7U)
      return fail(Err, "IADD.I reserved sub bit");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 16: // IMAD
    if ((Sub & 0x20) && (Sub & 0x01))
      return fail(Err, "IMAD dual uniform sources");
    if ((Sub & 0x08) == 0 && (Sub & 0x10) != 0)
      return fail(Err, "IMAD U8S8 requires IDP4A");
    if ((Sub & 0x20) ? !checkUR(Err, S1, "src1") : !checkGPR(Err, S1, "src1"))
      return false;
    if ((Sub & 0x01) ? !checkUR(Err, S2, "src2") : !checkGPR(Err, S2, "src2"))
      return false;
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 17: // IMUL.I
    if ((Sub & ~0x3U) != 0)
      return fail(Err, "IMUL.I reserved sub bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 18: // IMNMX
    if ((Sub & ~0x7U) != 0 || S2 != 0)
      return fail(Err, "IMNMX reserved bits");
    if ((Sub & 1) ? !checkUR(Err, S1, "src1") : !checkGPR(Err, S1, "src1"))
      return false;
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 19: // IMNMX.I
    if ((Sub & ~0x3U) != 0)
      return fail(Err, "IMNMX.I reserved sub bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 20: { // SHF
    if (Sub & 0x30)
      return fail(Err, "SHF reserved sub bits");
    uint32_t Mode = (Sub >> 1) & 3;
    if (Mode == 3)
      return fail(Err, "SHF invalid shift mode");
    if ((Sub & 8) && Mode == 2)
      return fail(Err, "SHF funnel with SHR.S32 is illegal");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    if ((Sub & 1) ? !checkUR(Err, S1, "shape") : !checkGPR(Err, S1, "shape"))
      return false;
    if (Sub & 8) {
      if (!checkGPR(Err, S2, "hi"))
        return false;
    } else if (S2 != 0) {
      return fail(Err, "SHF non-funnel reserved Src2 bits");
    }
    return true;
  }
  case 21: // SHF.I
    if (Sub > 2)
      return fail(Err, "SHF.I invalid mode");
    if (Imm16 > 31)
      return fail(Err, "SHF.I immediate must be 0..31");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 22: // LOP3
  case 39: // ULOP3
    if (Op == 22) {
      if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0") ||
          !checkGPR(Err, S1, "src1") || !checkGPR(Err, S2, "src2"))
        return false;
    } else {
      if (!checkUR(Err, Dst, "dst") || !checkUR(Err, S0, "src0") ||
          !checkUR(Err, S1, "src1") || !checkUR(Err, S2, "src2"))
        return false;
    }
    return true;
  case 23: // LOP.I
    if (Sub > 3)
      return fail(Err, "LOP.I sub out of range");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 24: // PRMT
    if (Sub & ~1U)
      return fail(Err, "PRMT reserved sub bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0") ||
        !checkGPR(Err, S1, "src1"))
      return false;
    if ((Sub & 1) ? !checkUR(Err, S2, "src2") : !checkGPR(Err, S2, "src2"))
      return false;
    return true;
  case 25: // PRMT.I
    if (Sub != 0)
      return fail(Err, "PRMT.I reserved sub bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 26: // BITOP
    if (Sub > 4 || Imm16 != 0)
      return fail(Err, "BITOP invalid subopcode or reserved immediate");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 27: { // ISETP
    if (Sub & 0x20)
      return fail(Err, "ISETP reserved sub bit");
    if (!checkPred(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    if ((Sub & 1) ? !checkUR(Err, S1, "src1") : !checkGPR(Err, S1, "src1"))
      return false;
    if ((S2 & 0x40) != 0 || ((S2 >> 4) & 3) > 2)
      return fail(Err, "ISETP invalid predicate combiner");
    return true;
  }
  case 28: // ISETP.I
    if (!checkPred(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 29: // SEL
    if (Sub & ~1U)
      return fail(Err, "SEL reserved sub bits");
    if ((S2 & 0x70) != 0)
      return fail(Err, "SEL reserved predicate combiner bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    if ((Sub & 1) ? !checkUR(Err, S1, "src1") : !checkGPR(Err, S1, "src1"))
      return false;
    return true;
  case 30: // MOV.I
    if (Sub & ~1U)
      return fail(Err, "MOV.I reserved sub bits");
    if (!checkGPR(Err, Dst, "dst"))
      return false;
    return true;
  case 31: // MOV.HI
    if (Sub != 1)
      return fail(Err, "MOV.HI sub must be 1");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 32: // UR2R
    if (Sub != 0 || Imm16 != 0)
      return fail(Err, "UR2R reserved bits");
    if (!checkGPR(Err, Dst, "dst") || !checkUR(Err, S0, "src0"))
      return false;
    return true;
  case 33: // S2R
  case 43: // S2UR
    if (Sub != 0 || S0 != 0 || Imm16 >= 13)
      return fail(Err, "S2R/S2UR invalid special register or reserved bits");
    if (Op == 33) {
      if (!checkGPR(Err, Dst, "dst"))
        return false;
    } else if (!checkUR(Err, Dst, "dst"))
      return false;
    return true;
  case 34: { // SHFL
    if (Sub & ~0x7U)
      return fail(Err, "SHFL reserved sub bits");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    if (Sub & 4) {
      if (Imm16 > 31)
        return fail(Err, "SHFL immediate must be 0..31");
    } else if (Imm16 > 127) {
      return fail(Err, "SHFL lane register bits out of range");
    }
    return true;
  }
  case 35: { // UIADD3
    if (Sub & 1)
      return fail(Err, "UIADD3 reserved sub bit0");
    if (!checkUR(Err, Dst, "dst") || !checkUR(Err, S0, "src0") ||
        !checkUR(Err, S1, "src1") || !checkUR(Err, S2, "src2"))
      return false;
    return true;
  }
  case 36: // UIADD.I
    if (Sub & ~0x7U)
      return fail(Err, "UIADD.I reserved sub bit");
    if (!checkUR(Err, Dst, "dst") || !checkUR(Err, S0, "src0"))
      return false;
    return true;
  case 37: // UIMAD
    if (Sub & ~0x6U)
      return fail(Err, "UIMAD reserved sub bits");
    if (!checkUR(Err, Dst, "dst") || !checkUR(Err, S0, "src0") ||
        !checkUR(Err, S1, "src1") || !checkUR(Err, S2, "src2"))
      return false;
    return true;
  case 38: // UIMUL.I
    if (Sub & ~0x3U)
      return fail(Err, "UIMUL.I reserved sub bits");
    if (!checkUR(Err, Dst, "dst") || !checkUR(Err, S0, "src0"))
      return false;
    return true;
  case 40: // ULOP.I
    if (Sub == 6 || Sub == 7 || Sub >= 12)
      return fail(Err, "ULOP.I invalid subopcode");
    if (!checkUR(Err, Dst, "dst") || !checkUR(Err, S0, "src0"))
      return false;
    return true;
  case 41: // ULDC
    if (Sub != 0 || Imm16 > 0x3ff)
      return fail(Err, "ULDC reserved sub bits or offset out of range");
    if (!checkUR(Err, Dst, "dst") || !checkUR(Err, S0, "base"))
      return false;
    return true;
  case 42: // UMOV.I
    if (Sub > 1)
      return fail(Err, "UMOV reserved sub bits");
    if (Sub == 1 && Imm24 > 0xffff)
      return fail(Err, "UMOV.HI immediate must fit 16 bits");
    if (!checkUR(Err, Dst, "dst"))
      return false;
    return true;
  case 44: // R2UR
    if (Sub != 0 || Imm16 != 0)
      return fail(Err, "R2UR reserved bits");
    if (!checkUR(Err, Dst, "dst") || !checkGPR(Err, S0, "src0"))
      return false;
    return true;
  case 45: { // UISETP
    if (Sub & 0xf0)
      return fail(Err, "UISETP reserved sub bits");
    if (!checkUR(Err, Dst, "dst") || !checkUR(Err, S0, "src0") ||
        !checkUR(Err, S1, "src1"))
      return false;
    if ((S2 & 0x40) != 0 || ((S2 >> 4) & 3) > 2)
      return fail(Err, "UISETP invalid predicate combiner");
    return true;
  }
  case 46: // UISETP.I
    if (!checkUR(Err, Dst, "dst") || !checkUR(Err, S0, "src0"))
      return false;
    return true;
  case 47: { // VOTEU
    if (Sub > 2 || S0 != 0)
      return fail(Err, "VOTEU invalid subopcode or reserved Src0");
    if ((Imm16 & 0xff80U) != 0)
      return fail(Err, "VOTEU reserved immediate bits");
    if (!checkUR(Err, Dst, "dst"))
      return false;
    return true;
  }
  case 48: { // UMSK
    if (Sub > 2)
      return fail(Err, "UMSK invalid subopcode");
    if (Sub == 0) {
      if (S0 != 0 || (Imm16 & 0xfff0U) != 0)
        return fail(Err, "UMSK.AND reserved bits");
      if (!checkUR(Err, Dst, "dst"))
        return false;
    } else {
      if (Dst != 0 || Imm16 != 0)
        return fail(Err, "UMSK.ELS/SET reserved bits");
      if (!checkUR(Err, S0, "src0"))
        return false;
    }
    return true;
  }
  case 49: // BRA
    if (Dst != 0 || Sub > 2)
      return fail(Err, "BRA invalid subopcode or reserved Dst");
    return true;
  case 50: // CALL
    if (Sub != 0)
      return fail(Err, "CALL reserved sub bits");
    if (!checkUR(Err, Dst, "link"))
      return false;
    return true;
  case 51: // RET
    if (Dst != 0 || Imm16 != 0 || Sub != 0)
      return fail(Err, "RET reserved bits");
    if (!checkUR(Err, S0, "link"))
      return false;
    return true;
  case 52: // EXIT
    if (Dst != 0 || Imm24 != 0 || Sub != 0)
      return fail(Err, "EXIT reserved payload bits");
    return true;
  case 53: // LDG
  case 55: // STG
  case 58: // LDS
  case 59: { // STS
    if (!checkGPR(Err, Dst, "dst/data") || !checkGPR(Err, S0, "base"))
      return false;
    uint32_t Sz = Sub & 7;
    bool IsLoad = (Op == 53 || Op == 58);
    if (Sz == 7)
      return fail(Err, "memory access size 7 is undefined");
    if (!IsLoad && (Sz == 1 || Sz == 3))
      return fail(Err, "store size must be whole-word access");
    if (Op == 53 || Op == 55) {
      if (Sub & ~0xfU)
        return fail(Err, "LDG/STG reserved sub bits");
    } else if (Sub & ~0x7U) {
      return fail(Err, "LDS/STS reserved policy bits");
    }
    if (!alignCheck(Err, Op, Sz, Dst, IsLoad ? "load" : "store"))
      return false;
    return true;
  }
  case 54: // LDG.UR
  case 56: { // STG.UR
    if (Sub & ~0xfU)
      return fail(Err, "LDG.UR/STG.UR reserved sub bits");
    uint32_t Sz = Sub & 7;
    if (Sz == 7)
      return fail(Err, "memory access size 7 is undefined");
    if (Op == 56 && (Sz == 1 || Sz == 3))
      return fail(Err, "store size must be whole-word access");
    if (!checkGPR(Err, Dst, "dst/data") || !checkUR(Err, S0, "base") ||
        !checkGPR(Err, S1, "index"))
      return false;
    if (S2 > 127)
      return fail(Err, "LDG.UR/STG.UR offset out of range");
    if (!alignCheck(Err, Op, Sz, Dst, Op == 54 ? "load" : "store"))
      return false;
    return true;
  }
  case 57: { // ATOM
    if ((Sub & 0x30U) != 0)
      return fail(Err, "ATOM reserved sub bits");
    if (((Sub >> 1) & 7) > 6)
      return fail(Err, "ATOM operation 7 is undefined");
    if (!checkGPR(Err, Dst, "dst") || !checkGPR(Err, S0, "addr") ||
        !checkGPR(Err, S1, "val") || !checkUR(Err, S2, "base"))
      return false;
    return true;
  }
  case 60: // MEMBAR
    if (Dst != 0 || S0 != 0 || Imm16 != 0 || Sub > 1)
      return fail(Err, "MEMBAR invalid subopcode or reserved bits");
    return true;
  case 61: { // UTMA
    if (Sub & 0x20)
      return fail(Err, "UTMA reserved sub bit");
    if (!checkUR(Err, S0, "addr") || !checkUR(Err, S1, "stride") ||
        !checkUR(Err, S2, "box"))
      return false;
    if (Dst > 127)
      return fail(Err, "UTMA smem row field out of range");
    return true;
  }
  case 62: { // UMMA
    if ((Dst & 0x7) != 0)
      return fail(Err, "UMMA reserved Dst bits");
    uint32_t Notify = (Dst >> 6) & 1;
    uint32_t Mbar = (Dst >> 3) & 7;
    if (!Notify && Mbar != 0)
      return fail(Err, "UMMA MBAR id without notify");
    if (Imm24 & 0xc00000U)
      return fail(Err, "UMMA reserved immediate bits");
    if (Sub > 7)
      return fail(Err, "UMMA sub out of range");
    return true;
  }
  case 63:
    return validateSYS(In, Err);
  default:
    return fail(Err, "unimplemented opcode");
  }
}

bool llvm::KGPU::encodeWord(const DecodedInst &In, uint64_t &Word,
                            std::string &Err) {
  if (!validateInst(In, Err))
    return false;
  uint64_t W = 0;
  W |= uint64_t(In.Stall & 0xf) << 60;
  W |= uint64_t(In.Yield & 1) << 59;
  W |= uint64_t(In.WrSB & 7) << 56;
  W |= uint64_t(In.RdSB & 7) << 53;
  W |= uint64_t(In.WaitMask & 0x3f) << 47;
  W |= uint64_t(In.Reuse & 3) << 45;
  W |= uint64_t(In.PredInv & 1) << 44;
  W |= uint64_t(In.PredId & 7) << 41;
  W |= uint64_t(In.Opcode & 0x7f) << 34;
  uint64_t Payload = 0;
  switch (In.Fmt) {
  case InstFormat::R:
    Payload = (uint64_t(In.Dst & 0x7f) << 27) |
              (uint64_t(In.S0 & 0x7f) << 20) |
              (uint64_t(In.S1 & 0x7f) << 13) |
              (uint64_t(In.S2 & 0x7f) << 6) | (In.Sub & 0x3f);
    break;
  case InstFormat::I16:
    Payload = (uint64_t(In.Dst & 0x7f) << 27) |
              (uint64_t(In.S0 & 0x7f) << 20) |
              (uint64_t(In.Imm16 & 0xffff) << 4) | (In.Sub & 0xf);
    break;
  case InstFormat::I24:
    Payload = (uint64_t(In.Dst & 0x7f) << 27) |
              (uint64_t(In.Imm24 & 0xffffff) << 3) | (In.Sub & 0x7);
    break;
  }
  W |= Payload & 0x3ffffffffULL;
  Word = W;
  return true;
}

bool llvm::KGPU::decodeWord(uint64_t Word, DecodedInst &Out, std::string &Err) {
  Err.clear();
  uint32_t Op = uint32_t((Word >> 34) & 0x7f);
  if (Op >= NumOpcodes)
    return fail(Err, "opcode field out of range");
  Out = DecodedInst();
  Out.Opcode = uint8_t(Op);
  Out.Fmt = getOpcodeFormat(Out.Opcode);
  Out.Stall = uint8_t((Word >> 60) & 0xf);
  Out.Yield = uint8_t((Word >> 59) & 1);
  Out.WrSB = uint8_t((Word >> 56) & 7);
  Out.RdSB = uint8_t((Word >> 53) & 7);
  Out.WaitMask = uint8_t((Word >> 47) & 0x3f);
  Out.Reuse = uint8_t((Word >> 45) & 3);
  Out.PredInv = uint8_t((Word >> 44) & 1);
  Out.PredId = uint8_t((Word >> 41) & 7);
  uint32_t P0 = uint32_t((Word >> 27) & 0x7f);
  uint32_t P1 = uint32_t((Word >> 20) & 0x7f);
  uint32_t P2 = uint32_t((Word >> 13) & 0x7f);
  Out.Dst = P0;
  switch (Out.Fmt) {
  case InstFormat::R:
    Out.S0 = P1;
    Out.S1 = P2;
    Out.S2 = uint32_t((Word >> 6) & 0x7f);
    Out.Sub = uint32_t(Word & 0x3f);
    break;
  case InstFormat::I16:
    Out.S0 = P1;
    Out.Imm16 = uint32_t((Word >> 4) & 0xffff);
    Out.Sub = uint32_t(Word & 0xf);
    break;
  case InstFormat::I24:
    Out.Imm24 = uint32_t((Word >> 3) & 0xffffff);
    Out.Sub = uint32_t(Word & 0x7);
    break;
  }
  return validateInst(Out, Err);
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------
static std::string regName(char Cls, uint32_t Idx) {
  std::string S;
  if (Cls == 'R') {
    if (Idx == 127)
      return "RZ";
    S = "R" + std::to_string(Idx);
  } else if (Cls == 'U') {
    if (Idx == 31)
      return "URZ";
    S = "UR" + std::to_string(Idx);
  } else if (Cls == 'P') {
    if (Idx == 7)
      return "PT";
    S = "P" + std::to_string(Idx);
  } else {
    if (Idx == 7)
      return "UPT";
    S = "UP" + std::to_string(Idx);
  }
  return S;
}

static std::string negAbs(char Cls, uint32_t Idx, bool Neg, bool Abs) {
  std::string R = regName(Cls, Idx);
  if (!Neg && !Abs)
    return R;
  std::string T;
  if (Neg)
    T += "-";
  if (Abs)
    T += "|";
  T += R;
  if (Abs)
    T += "|";
  return T;
}

static std::string predName(uint32_t Idx, bool Inv, bool Uniform) {
  std::string S;
  if (Inv)
    S += "!";
  if (Idx == 7)
    S += Uniform ? "UPT" : "PT";
  else {
    S += Uniform ? "UP" : "P";
    S += std::to_string(Idx);
  }
  return S;
}

static std::string signed16(uint32_t V) {
  int32_t X = static_cast<int16_t>(V & 0xffff);
  return std::to_string(X);
}
static std::string unsigned16(uint32_t V) {
  return std::to_string(V & 0xffff);
}
static std::string signed24(uint32_t V) {
  int32_t X = static_cast<int32_t>(V << 8);
  X >>= 8;
  return std::to_string(X);
}
static std::string signed7(uint32_t V) {
  int32_t X = static_cast<int32_t>(V << 25);
  X >>= 25;
  return std::to_string(X);
}

std::string llvm::KGPU::formatBranchTarget(const DecodedInst &In) {
  int32_t Slots = static_cast<int32_t>(In.Imm24 << 8) >> 8;
  long long Bytes = static_cast<long long>(Slots) * 8;
  char Buf[32];
  std::snprintf(Buf, sizeof(Buf), "%+lld", Bytes);
  return Buf;
}

static bool isDefaultHeader(const DecodedInst &In) {
  bool Lut = isLutOpcode(In.Opcode);
  return In.Stall == 1 && In.Yield == 0 && In.WrSB == 7 && In.RdSB == 7 &&
         In.WaitMask == 0 && (Lut || In.Reuse == 0);
}

static std::string controlText(const DecodedInst &In) {
  char Buf[96];
  std::snprintf(Buf, sizeof(Buf),
                "[stall=%u, wrsb=%u, rdsb=%u, wait=0x%02X",
                unsigned(In.Stall), unsigned(In.WrSB), unsigned(In.RdSB),
                unsigned(In.WaitMask));
  std::string S = Buf;
  if (In.Yield)
    S += ", yield";
  if (!isLutOpcode(In.Opcode))
    S += ", reuse=" + std::to_string(unsigned(In.Reuse));
  S += "]";
  return S;
}

static std::string formatBody(const DecodedInst &In) {
  uint8_t Op = In.Opcode;
  std::string S;
  bool UniformGuard = isUniformGuardOpcode(Op);
  if (Op == 63) {
    uint32_t Sub = In.Sub & 0xf;
    // LDTM/STTM are vector-destination operations; barriers are uniform.
    if (Sub == 0 || Sub == 1 || Sub == 2 || Sub == 10)
      UniformGuard = false;
    else
      UniformGuard = true;
  }
  if (In.PredId != 7 || In.PredInv) {
    S += "@";
    S += predName(In.PredId, In.PredInv, UniformGuard);
    S += " ";
  }
  auto Reg = [](char C, uint32_t I) { return regName(C, I); };
  auto MemGP = [&](uint32_t Base, uint32_t Off) {
    return "[" + Reg('R', Base) + " + " + signed16(Off) + "]";
  };
  auto MemUR = [&](uint32_t Base, uint32_t Idx, uint32_t S2) {
    int32_t Off = (static_cast<int32_t>(S2 << 25) >> 25) * 4;
    return "[" + regName('U', Base) + " + R" + std::to_string(Idx) + " + " +
           std::to_string(Off) + "]";
  };
  auto ScaleSuffix = [&](uint32_t Sub, int Shift) {
    uint32_t Sc = (Sub >> Shift) & 3;
    if (Sc == 1)
      return std::string(".X2");
    if (Sc == 2)
      return std::string(".X4");
    if (Sc == 3)
      return std::string(".X16");
    return std::string();
  };

  switch (Op) {
  case 0:
    S += "nop";
    return S;
  case 1: // FFMA
    S += "FFMA " + Reg('R', In.Dst) + ", " +
         negAbs('R', In.S0, In.Sub & 2, In.Sub & 16) + ", ";
    if (In.Sub & 32)
      S += negAbs('U', In.S1, In.Sub & 4, false);
    else
      S += negAbs('R', In.S1, In.Sub & 4, false);
    S += ", ";
    if (In.Sub & 1)
      S += negAbs('U', In.S2, In.Sub & 8, false);
    else
      S += negAbs('R', In.S2, In.Sub & 8, false);
    return S;
  case 2: // FADD
    S += "FADD " + Reg('R', In.Dst) + ", " +
         negAbs('R', In.S0, In.Sub & 2, In.Sub & 16) + ", ";
    if (In.Sub & 1)
      S += negAbs('U', In.S2, In.Sub & 8, false);
    else
      S += negAbs('R', In.S2, In.Sub & 8, false);
    return S;
  case 3: // FMUL
    S += "FMUL " + Reg('R', In.Dst) + ", " +
         negAbs('R', In.S0, In.Sub & 2, In.Sub & 16) + ", ";
    if (In.Sub & 1)
      S += negAbs('U', In.S1, In.Sub & 4, In.Sub & 32);
    else
      S += negAbs('R', In.S1, In.Sub & 4, In.Sub & 32);
    return S;
  case 4:
  case 5:
    S += (Op == 4 ? "FADD.I " : "FMUL.I ") + Reg('R', In.Dst) + ", " +
         negAbs('R', In.S0, In.Sub & 1, In.Sub & 2) + ", " +
         signed16(In.Imm16);
    return S;
  case 6: { // FMNMX
    bool Is3 = (In.Sub & 16) != 0;
    S += Is3 ? "FMNMX3." : "FMNMX.";
    S += (In.Sub & 2) ? "MAX " : "MIN ";
    S += Reg('R', In.Dst) + ", " +
         negAbs('R', In.S0, false, In.Sub & 4) + ", ";
    if (In.Sub & 1)
      S += negAbs('U', In.S1, false, In.Sub & 8);
    else
      S += negAbs('R', In.S1, false, In.Sub & 8);
    if (Is3) {
      S += ", ";
      S += (In.Sub & 32) ? regName('U', In.S2) : regName('R', In.S2);
    }
    return S;
  }
  case 7: { // FSETP
    uint32_t Cmp = (In.Sub >> 1) & 7;
    uint32_t Comb = (In.S2 >> 4) & 3;
    S += "FSETP.";
    S += CmpNames[Cmp];
    if (Comb == 1)
      S += ".OR";
    else if (Comb == 2)
      S += ".XOR";
    S += " " + predName(In.Dst, false, false) + ", " + Reg('R', In.S0) + ", ";
    if (In.Sub & 1)
      S += regName('U', In.S1);
    else
      S += regName('R', In.S1);
    S += ", " + predName(In.S2 & 7, (In.S2 & 8) != 0, false);
    return S;
  }
  case 8: // FSETP.I
    S += "FSETP." + std::string(CmpNames[In.Sub & 7]) + ".I " +
         predName(In.Dst, false, false) + ", " + Reg('R', In.S0) + ", " +
         signed16(In.Imm16);
    return S;
  case 9: // F2BF2
    S += "F2BF2 " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", " +
         Reg('R', In.S1);
    return S;
  case 10: // BF2F
    S += (In.Sub & 1) ? "BF2F.HI " : "BF2F.LO ";
    S += Reg('R', In.Dst) + ", " + Reg('R', In.S0);
    return S;
  case 11: // F2I
    S += "F2I.";
    S += (In.Sub & 1) ? "U32." : "S32.";
    S += (In.Sub & 2) ? "RTZ " : "RNE ";
    S += Reg('R', In.Dst) + ", " + Reg('R', In.S0);
    return S;
  case 12: // I2F
    S += (In.Sub & 1) ? "I2F.U32 " : "I2F.S32 ";
    S += Reg('R', In.Dst) + ", " + Reg('R', In.S0);
    return S;
  case 13: // MUFU
    S += "MUFU." + std::string(MufuNames[In.Sub & 7]) + " " +
         Reg('R', In.Dst) + ", " + Reg('R', In.S0);
    return S;
  case 14: // IADD3
    S += "IADD3" + ScaleSuffix(In.Sub, 4) + " " + Reg('R', In.Dst) + ", " +
         negAbs('R', In.S0, In.Sub & 2, false) + ", " +
         negAbs('R', In.S1, In.Sub & 4, false) + ", ";
    if (In.Sub & 1)
      S += negAbs('U', In.S2, In.Sub & 8, false);
    else
      S += negAbs('R', In.S2, In.Sub & 8, false);
    return S;
  case 15: // IADD.I
    S += "IADD.I" + ScaleSuffix(In.Sub, 1) + " " + Reg('R', In.Dst) + ", " +
         negAbs('R', In.S0, In.Sub & 1, false) + ", " +
         signed16(In.Imm16);
    return S;
  case 16: { // IMAD / IDP4A
    bool IsIdp = (In.Sub & 8) != 0;
    S += IsIdp ? "IDP4A" : "IMAD";
    if (In.Sub & 2)
      S += ".HI";
    if (In.Sub & 4)
      S += ".U32";
    if (IsIdp) {
      S += (In.Sub & 16) ? ".U8.S8" : ".S8.S8";
    }
    S += " " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", ";
    S += (In.Sub & 32) ? regName('U', In.S1) : regName('R', In.S1);
    S += ", ";
    S += (In.Sub & 1) ? regName('U', In.S2) : regName('R', In.S2);
    return S;
  }
  case 17: { // IMUL.I
    S += "IMUL.I";
    if (In.Sub & 1)
      S += ".HI";
    if (In.Sub & 2)
      S += ".U32";
    S += " " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", " +
         ((In.Sub & 2) ? unsigned16(In.Imm16) : signed16(In.Imm16));
    return S;
  }
  case 18: // IMNMX
    S += "IMNMX.";
    S += (In.Sub & 2) ? "MAX" : "MIN";
    if (In.Sub & 4)
      S += ".U32";
    S += " " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", ";
    S += (In.Sub & 1) ? regName('U', In.S1) : regName('R', In.S1);
    return S;
  case 19: // IMNMX.I
    S += "IMNMX.I.";
    S += (In.Sub & 1) ? "MAX" : "MIN";
    if (In.Sub & 2)
      S += ".U32";
    S += " " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", " +
         signed16(In.Imm16);
    return S;
  case 20: { // SHF
    uint32_t Mode = (In.Sub >> 1) & 3;
    S += "SHF.";
    S += (Mode == 0) ? "SHL" : ((Mode == 1) ? "SHR.U32" : "SHR.S32");
    S += " " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", ";
    S += (In.Sub & 1) ? regName('U', In.S1) : regName('R', In.S1);
    if (In.Sub & 8)
      S += ", " + Reg('R', In.S2);
    return S;
  }
  case 21: { // SHF.I
    S += "SHF.I";
    if (In.Sub == 1)
      S += ".SHR.U32";
    else if (In.Sub == 2)
      S += ".SHR.S32";
    S += " " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", " +
         std::to_string(In.Imm16);
    return S;
  }
  case 22:
  case 39: { // LOP3 / ULOP3
    char C = (Op == 22) ? 'R' : 'U';
    uint32_t Lut = ((uint32_t(In.Reuse) & 3) << 6) | (In.Sub & 0x3f);
    S += (Op == 22 ? "LOP3 " : "ULOP3 ") + Reg(C, In.Dst) + ", " +
         Reg(C, In.S0) + ", " + Reg(C, In.S1) + ", " + Reg(C, In.S2) + ", " +
         std::to_string(Lut);
    return S;
  }
  case 23: { // LOP.I
    static const char *N[4] = {"AND", "OR", "XOR", "AND_NOT"};
    S += "LOP.I." + std::string(N[In.Sub & 3]) + " " + Reg('R', In.Dst) +
         ", " + Reg('R', In.S0) + ", " + unsigned16(In.Imm16);
    return S;
  }
  case 24: // PRMT
    S += "PRMT " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", " +
         Reg('R', In.S1) + ", ";
    S += (In.Sub & 1) ? regName('U', In.S2) : regName('R', In.S2);
    return S;
  case 25: // PRMT.I
    S += "PRMT.I " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", " +
         unsigned16(In.Imm16);
    return S;
  case 26: // BITOP
    S += "BITOP." + std::string(BitopNames[In.Sub & 7]) + " " +
         Reg('R', In.Dst) + ", " + Reg('R', In.S0);
    return S;
  case 27: { // ISETP
    uint32_t Cmp = (In.Sub >> 1) & 7;
    uint32_t Comb = (In.S2 >> 4) & 3;
    S += "ISETP." + std::string(CmpNames[Cmp]);
    if (In.Sub & 16)
      S += ".U32";
    if (Comb == 1)
      S += ".OR";
    else if (Comb == 2)
      S += ".XOR";
    S += " " + predName(In.Dst, false, false) + ", " + Reg('R', In.S0) + ", ";
    S += (In.Sub & 1) ? regName('U', In.S1) : regName('R', In.S1);
    S += ", " + predName(In.S2 & 7, (In.S2 & 8) != 0, false);
    return S;
  }
  case 28: { // ISETP.I
    S += "ISETP.I." + std::string(CmpNames[In.Sub & 7]);
    if (In.Sub & 8)
      S += ".U32";
    S += " " + predName(In.Dst, false, false) + ", " + Reg('R', In.S0) + ", " +
         signed16(In.Imm16);
    return S;
  }
  case 29: // SEL
    S += "SEL " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", ";
    S += (In.Sub & 1) ? regName('U', In.S1) : regName('R', In.S1);
    S += ", " + predName(In.S2 & 7, (In.S2 & 8) != 0, false);
    return S;
  case 30: // MOV.I
    S += (In.Sub & 1) ? "MOV.I.U " : "MOV.I ";
    S += Reg('R', In.Dst) + ", " +
         ((In.Sub & 1) ? std::to_string(In.Imm24)
                       : signed24(In.Imm24));
    return S;
  case 31: // MOV.HI
    S += "MOV.HI " + Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", " +
         unsigned16(In.Imm16);
    return S;
  case 32: // UR2R
    S += "UR2R " + Reg('R', In.Dst) + ", " + regName('U', In.S0);
    return S;
  case 33: // S2R
    S += "S2R " + Reg('R', In.Dst) + ", " + SrNames[In.Imm16 & 0xf];
    return S;
  case 34: { // SHFL
    static const char *M[4] = {"IDX", "XOR", "UP", "DOWN"};
    S += "SHFL." + std::string(M[In.Sub & 3]) + " " + Reg('R', In.Dst) +
         ", " + Reg('R', In.S0) + ", ";
    if (In.Sub & 4)
      S += std::to_string(In.Imm16);
    else
      S += regName('R', In.Imm16);
    return S;
  }
  case 35: { // UIADD3
    S += "UIADD3" + ScaleSuffix(In.Sub, 4) + " " + Reg('U', In.Dst) + ", " +
         negAbs('U', In.S0, In.Sub & 2, false) + ", " +
         negAbs('U', In.S1, In.Sub & 4, false) + ", " +
         negAbs('U', In.S2, In.Sub & 8, false);
    return S;
  }
  case 36: // UIADD.I
    S += "UIADD.I" + ScaleSuffix(In.Sub, 1) + " " + Reg('U', In.Dst) + ", " +
         negAbs('U', In.S0, In.Sub & 1, false) + ", " + signed16(In.Imm16);
    return S;
  case 37: { // UIMAD
    S += "UIMAD";
    if (In.Sub & 2)
      S += ".HI";
    if (In.Sub & 4)
      S += ".U32";
    S += " " + Reg('U', In.Dst) + ", " + Reg('U', In.S0) + ", " +
         Reg('U', In.S1) + ", " + Reg('U', In.S2);
    return S;
  }
  case 38: { // UIMUL.I
    S += "UIMUL.I";
    if (In.Sub & 1)
      S += ".HI";
    if (In.Sub & 2)
      S += ".U32";
    S += " " + Reg('U', In.Dst) + ", " + Reg('U', In.S0) + ", " +
         ((In.Sub & 2) ? unsigned16(In.Imm16) : signed16(In.Imm16));
    return S;
  }
  case 40: { // ULOP.I
    const char *N = ulopImmName(In.Sub);
    S += "ULOP.I." + std::string(N ? N : "AND") + " " + Reg('U', In.Dst) +
         ", " + Reg('U', In.S0) + ", " + unsigned16(In.Imm16);
    return S;
  }
  case 41: // ULDC
    S += "ULDC " + regName('U', In.Dst) + ", [" + regName('U', In.S0) +
         " + " + std::to_string(In.Imm16) + "]";
    return S;
  case 42:
    if (In.Sub & 1)
      S += "UMOV.HI " + regName('U', In.Dst) + ", " +
           std::to_string(In.Imm24 & 0xffff);
    else
      S += "UMOV.I " + regName('U', In.Dst) + ", " + signed24(In.Imm24);
    return S;
  case 43: // S2UR
    S += "S2UR " + regName('U', In.Dst) + ", " + SrNames[In.Imm16 & 0xf];
    return S;
  case 44: // R2UR
    S += "R2UR " + regName('U', In.Dst) + ", " + Reg('R', In.S0);
    return S;
  case 45: { // UISETP
    uint32_t Cmp = In.Sub & 7;
    uint32_t Comb = (In.S2 >> 4) & 3;
    S += "UISETP." + std::string(CmpNames[Cmp]);
    if (In.Sub & 8)
      S += ".U32";
    if (Comb == 1)
      S += ".OR";
    else if (Comb == 2)
      S += ".XOR";
    S += " " + predName(In.Dst, false, true) + ", " + regName('U', In.S0) +
         ", " + regName('U', In.S1) + ", " +
         predName(In.S2 & 7, (In.S2 & 8) != 0, true);
    return S;
  }
  case 46: { // UISETP.I
    S += "UISETP.I." + std::string(CmpNames[In.Sub & 7]);
    if (In.Sub & 8)
      S += ".U32";
    S += " " + predName(In.Dst, false, true) + ", " + regName('U', In.S0) +
         ", " + ((In.Sub & 8) ? unsigned16(In.Imm16) : signed16(In.Imm16));
    return S;
  }
  case 47: { // VOTEU
    S += "VOTEU";
    if (In.Sub == 1)
      S += ".ALL";
    else if (In.Sub == 2)
      S += ".EQ";
    uint32_t Up = (In.Imm16 >> 4) & 7;
    S += " " + regName('U', In.Dst) + ", " +
         (Up == 7 ? "UPT" : "UP" + std::to_string(Up)) + ", " +
         predName(In.Imm16 & 7, (In.Imm16 & 8) != 0, false);
    return S;
  }
  case 48: // UMSK
    if (In.Sub == 0)
      S += "UMSK.AND " + regName('U', In.Dst) + ", " +
           predName(In.Imm16 & 7, (In.Imm16 & 8) != 0, false);
    else
      S += std::string(In.Sub == 1 ? "UMSK.ELS " : "UMSK.SET ") +
           regName('U', In.S0);
    return S;
  case 49: { // BRA
    S += "BRA";
    if (In.Sub == 1)
      S += ".EMP";
    else if (In.Sub == 2)
      S += ".NEMP";
    S += " ";
    S += In.HasTargetSymbol ? In.TargetSymbol : formatBranchTarget(In);
    return S;
  }
  case 50: { // CALL
    S += "CALL " + regName('U', In.Dst) + ", ";
    S += In.HasTargetSymbol ? In.TargetSymbol : formatBranchTarget(In);
    return S;
  }
  case 51: // RET
    S += "RET " + regName('U', In.S0);
    return S;
  case 52:
    S += "exit";
    return S;
  case 53:
  case 55:
  case 58:
  case 59: { // LDG/STG/LDS/STS
    const char *Base = (Op == 53 || Op == 55) ? (Op == 53 ? "LDG" : "STG")
                                               : (Op == 58 ? "LDS" : "STS");
    S += Base;
    if ((Op == 53 || Op == 55) && (In.Sub & 8))
      S += (Op == 53) ? ".CG" : ".WT";
    S += ".";
    S += SizeNames[In.Sub & 7];
    S += " " + Reg('R', In.Dst) + ", " + MemGP(In.S0, In.Imm16);
    return S;
  }
  case 54:
  case 56: { // LDG.UR / STG.UR
    S += (Op == 54) ? "LDG.UR" : "STG.UR";
    if (In.Sub & 8)
      S += (Op == 54) ? ".CG" : ".WT";
    S += ".";
    S += SizeNames[In.Sub & 7];
    S += " " + Reg('R', In.Dst) + ", " + MemUR(In.S0, In.S1, In.S2);
    return S;
  }
  case 57: { // ATOM
    S += "ATOM." + std::string(AtomNames[(In.Sub >> 1) & 7]) + " " +
         Reg('R', In.Dst) + ", " + Reg('R', In.S0) + ", " + Reg('R', In.S1) +
         ", ";
    if (In.Sub & 1)
      S += regName('U', In.S2);
    else
      S += "!" + regName('U', In.S2);
    return S;
  }
  case 60:
    S += (In.Sub & 1) ? "MEMBAR.GPU" : "MEMBAR.CTA";
    return S;
  case 61: { // UTMA
    uint32_t Smem = ((In.Dst & 0x7f) << 4) | ((In.Sub >> 1) & 0xf);
    S += (In.Sub & 1) ? "UTMA.ST " : "UTMA.LD ";
    S += std::to_string(Smem) + ", " + regName('U', In.S0) + ", " +
         regName('U', In.S1) + ", " + regName('U', In.S2);
    return S;
  }
  case 62: { // UMMA
    S += "UMMA";
    if (In.Sub & 2)
      S += ".INT8";
    if (In.Sub & 4)
      S += ".Z";
    uint32_t RowA = In.Imm24 & 0x7ff;
    uint32_t RowB = (In.Imm24 >> 11) & 0x7ff;
    S += " TMEM" + std::to_string(In.Sub & 1) + ", " +
         std::to_string(RowA) + ", " + std::to_string(RowB);
    if ((In.Dst >> 6) & 1)
      S += ", MBAR" + std::to_string((In.Dst >> 3) & 7);
    return S;
  }
  case 63: { // SYS_CTRL_OP
    uint32_t Sub = In.Sub & 0xf;
    switch (Sub) {
    case 0:
    case 2: {
      S += (Sub == 0) ? "LDTM.32 " : "STTM.32 ";
      S += Reg('R', In.Dst) + ", [" + Reg('R', In.S0) + " + " +
           std::to_string(In.Imm16) + "]";
      return S;
    }
    case 1:
    case 10: {
      S += (Sub == 1) ? "LDTM.128 " : "STTM.128 ";
      S += Reg('R', In.Dst) + ", [" + regName('U', In.S0) + " + " +
           std::to_string(In.Imm16) + "]";
      return S;
    }
    case 3:
    case 4:
      S += (Sub == 3) ? "BAR.SYNC " : "BAR.ARV ";
      S += std::to_string(In.Imm16 & 7) + ", " +
           std::to_string((In.Imm16 >> 7) & 0xf);
      return S;
    case 5:
      S += "MBAR.INIT " + std::to_string(In.Imm16 & 7) + ", " +
           std::to_string((In.Imm16 >> 3) & 0x1ff);
      return S;
    case 6:
      S += "MBAR.ARRIVE " + std::to_string(In.Imm16 & 7);
      return S;
    case 7:
      S += "MBAR.WAIT " + std::to_string(In.Imm16 & 7) + ", " +
           regName('U', In.S0);
      return S;
    case 8:
    case 9:
      S += (Sub == 8) ? "SETMAXREG.DEC " : "SETMAXREG.INC ";
      S += std::to_string(In.Imm16 & 0xff);
      return S;
    default:
      S += "SYS_CTRL_OP";
      return S;
    }
  }
  default:
    S += "UNKNOWN";
    return S;
  }
}

std::string llvm::KGPU::formatInst(const DecodedInst &In, bool Exact) {
  std::string S;
  if (Exact || !isDefaultHeader(In)) {
    S += controlText(In);
    S += " ";
  }
  S += formatBody(In);
  return S;
}

bool llvm::KGPU::applyPCRel24(uint64_t &Word, int64_t ByteDelta,
                             std::string &Err) {
  if ((ByteDelta % 8) != 0)
    return fail(Err, "branch target is not 8-byte aligned");
  int64_t SlotDelta = ByteDelta / 8;
  if (SlotDelta < -8388608 || SlotDelta > 8388607)
    return fail(Err, "branch target out of PC-relative range");
  Word &= ~(uint64_t(0xffffff) << 3);
  Word |= (uint64_t(SlotDelta) & 0xffffffULL) << 3;
  return true;
}

// The text parser lives in a separate translation unit to keep this file
// focused on the architectural codec/formatter.
