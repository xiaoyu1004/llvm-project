//===-- KGPUControl.h - K-ISA control header scheduler/verifier -*- C++ -*-===//
//
// C++ port of the control-header layout, operand-cache hints, stall
// relaxation, scoreboard allocation and independent raw verifier.
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIB_TARGET_KGPU_MCTARGETDESC_KGPUCONTROL_H
#define LLVM_LIB_TARGET_KGPU_MCTARGETDESC_KGPUCONTROL_H

#include "KGPUInstCodec.h"
#include "llvm/ADT/ArrayRef.h"
#include <cstdint>
#include <string>
#include <vector>

namespace llvm {
namespace KGPU {

struct RegRange {
  std::string Cls; // "v", "u", "p", "up", "am"
  int Lo = 0;
  int Hi = 0;
};

struct SemInst {
  DecodedInst D;
  std::string Name;
  std::vector<RegRange> Reads;
  std::vector<RegRange> Writes;
  int LatClass = 0;
  int Occupancy = 1;
  int VecWidth = 0;
  bool IsMem = false;
  bool IsBarrier = false;
  bool IsBranch = false;
  bool IsTerminator = false;
};

struct ScheduleStats {
  uint64_t Instructions = 0;
  uint64_t Constraints = 0;
  uint64_t WaitBits = 0;
  uint64_t StallSum = 0;
  uint64_t MaxStall = 0;
  uint64_t RelaxedRounds = 0;
  uint64_t ReuseAnnotations = 0;
};

// Semantic analysis matching the documented §9 machine model.
SemInst analyzeInst(const DecodedInst &D);

// CFG successors over the instruction layout.
std::vector<std::vector<int>> buildCFG(const std::vector<DecodedInst> &Insts);

// Annotate operand-cache Reuse bits; returns number of hints set.
int annotateReuse(std::vector<DecodedInst> &Insts);

// Fill Stall/WrSB/RdSB/WaitMask and Reuse in place.  Instructions with
// HasControl set keep their explicit control fields.  Returns false and sets
// Err if a safe schedule cannot be produced.
bool scheduleControls(std::vector<DecodedInst> &Insts, ScheduleStats &Stats,
                      std::string &Err);

// Independent raw-image verifier: illegal encodings, branch targets, resource
// limits, fixed-latency separation, WAR windows, scoreboard dataflow, fences,
// barriers and terminating paths.
bool verifyImage(ArrayRef<uint64_t> Words, std::string &Err);
bool verifyImage(ArrayRef<uint8_t> Bytes, std::string &Err);

// Brute-force path enumeration/replay over a small CFG, used as an independent
// cross-check of the verifier.  MaxPaths bounds the path count.
bool replayEnumeratedPaths(ArrayRef<uint64_t> Words, uint64_t MaxPaths,
                           std::string &Err);

} // namespace KGPU
} // namespace llvm

#endif
