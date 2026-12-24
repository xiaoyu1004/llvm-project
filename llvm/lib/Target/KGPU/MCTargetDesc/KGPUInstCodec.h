//===-- KGPUInstCodec.h - K-ISA bit exact codec and text formatter --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_MCTARGETDESC_KGPUINSTCODEC_H
#define LLVM_LIB_TARGET_KGPU_MCTARGETDESC_KGPUINSTCODEC_H

#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <string>

namespace llvm {
namespace KGPU {

constexpr unsigned NumOpcodes = 64;

enum class InstFormat : uint8_t { R = 0, I16 = 1, I24 = 2 };

struct DecodedInst {
  uint8_t Opcode = 0;
  InstFormat Fmt = InstFormat::R;
  uint32_t Dst = 0;
  uint32_t S0 = 0;
  uint32_t S1 = 0;
  uint32_t S2 = 0;
  uint32_t Imm16 = 0;
  uint32_t Imm24 = 0;
  uint32_t Sub = 0;

  uint8_t Stall = 1;
  uint8_t Yield = 0;
  uint8_t WrSB = 7;
  uint8_t RdSB = 7;
  uint8_t WaitMask = 0;
  uint8_t Reuse = 0;
  uint8_t PredInv = 0;
  uint8_t PredId = 7;

  // Set by the text parser when a branch/call uses a symbolic target.
  std::string TargetSymbol;
  bool HasTargetSymbol = false;
  bool HasControl = false;
};

InstFormat getOpcodeFormat(uint8_t Opcode);
const char *getOpcodeName(uint8_t Opcode);

// Detect and validate every architectural encoding constraint.
bool validateInst(const DecodedInst &In, std::string &Err);
// Pack fields into the 64-bit instruction word.
bool encodeWord(const DecodedInst &In, uint64_t &Word, std::string &Err);
// Unpack and validate a 64-bit instruction word.
bool decodeWord(uint64_t Word, DecodedInst &Out, std::string &Err);

// Parse a single KASM instruction line (no label, no directive).  Leading or
// trailing control block `[stall=.., yield, wrsb=.., rdsb=.., wait=0x..,
// reuse=..]` and an optional `@[!]pred` guard are accepted; mnemonic modifiers
// may be in any order and are case-insensitive.  If RequireControl is true the
// instruction must have an explicit control block.
bool parseKasmLine(StringRef Line, DecodedInst &Out, bool RequireControl,
                   std::string &Err);

// Canonical KASM rendering.  When Exact is true the complete control block is
// always emitted so that encode(decode(word)) is lossless without defaults.
std::string formatInst(const DecodedInst &In, bool Exact);
// Format a branch/call displacement (signed immediate byte offset).
std::string formatBranchTarget(const DecodedInst &In);
// Helper used by the MC backend when patching a PC-relative fixup.
bool applyPCRel24(uint64_t &Word, int64_t ByteDelta, std::string &Err);

bool isUniformGuardOpcode(uint8_t Opcode);
bool isBranchOrCall(uint8_t Opcode);

} // namespace KGPU
} // namespace llvm

#endif
