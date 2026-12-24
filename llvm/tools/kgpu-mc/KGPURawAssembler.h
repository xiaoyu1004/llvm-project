//===-- KGPURawAssembler.h - Raw K-ISA assembler/disassembler ----*- C++ -*-===//
#ifndef LLVM_TOOLS_KGPU_MC_KGPURAWASSEMBLER_H
#define LLVM_TOOLS_KGPU_MC_KGPURAWASSEMBLER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <string>
#include <vector>

namespace kgpumc {

/// Assemble KASM text into a flat K-ISA raw image.  Only same-image local
/// labels and resolved PC-relative fixups are accepted; external symbols and
/// unresolved relocations are reported as errors.
bool assembleToRaw(llvm::StringRef Text, bool RequireControl,
                   std::vector<uint8_t> &Out, std::string &Err);

/// Decode a flat K-ISA raw image into exact-mode KASM text, one instruction per
/// line, with an explicit control block on every instruction.
bool disassembleExact(llvm::ArrayRef<uint8_t> Bytes, std::string &Out,
                      std::string &Err);

} // namespace kgpumc

#endif
