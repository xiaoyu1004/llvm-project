//===-- KGPUSchedSupport.h - K-GPU bank and resource model -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_KGPU_KGPUSCHEDSUPPORT_H
#define LLVM_LIB_TARGET_KGPU_KGPUSCHEDSUPPORT_H

#include "KGPUInstrInfo.h"
#include "llvm/CodeGen/MachineInstr.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace llvm {
namespace KGPU {

/// Physical vector register bank view of one machine instruction.
struct KGPUBankInfo {
  std::array<unsigned, 4> SrcCount = {0, 0, 0, 0};
  std::array<unsigned, 4> DstCount = {0, 0, 0, 0};
  unsigned SrcBanks = 0;
  unsigned DstBanks = 0;
  unsigned Rounds = 1;
  bool DualRound = false;

  static KGPUBankInfo analyze(const MachineInstr &MI);
  std::string describe() const;
};

enum class KGPUPipeClass {
  NOP,
  ScalarFast,
  ScalarMul,
  VectorFP,
  VectorPred,
  VectorSFU,
  VectorMem,
  SharedMem,
  UDP,
  UIMul,
  R2UR,
  Branch,
  Barrier,
  Atomic,
  SharedWarp,
};

/// Static issue/resource description of one instruction.
struct KGPUOpModel {
  std::string Name;
  KGPUPipeClass Pipe = KGPUPipeClass::ScalarFast;
  KGPUBankInfo Banks;
  unsigned Latency = 1;
  unsigned Occupancy = 1;
  unsigned WriteStart = 5;
  unsigned WriteLen = 4;
  bool DualRound = false;
  bool IsLoad = false;
  bool IsStore = false;
  bool IsMem = false;
  bool IsAtomic = false;
  bool IsBarrier = false;
  bool IsBranch = false;
  bool IsTerminator = false;
  bool IsSFU = false;
  bool IsVector = false;
  bool IsUDP = false;
  unsigned Width = 32;
  unsigned URBusyCycle = 0;
  unsigned PredBusyStart = 0;

  static KGPUOpModel analyze(const MachineInstr &MI);
  bool writesUR() const;
  bool writesPred() const;
};

/// Per-block resource calendar using the issue cycle T of each instruction as
/// the origin.  The calendar is only used for ordering and diagnostics; final
/// safety waits are still verified from the control header on raw bytes.
class KGPUResourceCalendar {
public:
  explicit KGPUResourceCalendar(unsigned MaxCycles = 16384);

  unsigned earliestIssue(unsigned Start, const KGPUOpModel &M) const;
  void reserve(unsigned T, const KGPUOpModel &M);
  unsigned reservedCycles() const { return NextCycle; }

private:
  unsigned MaxCycles;
  unsigned NextCycle = 0;
  std::vector<uint8_t> VecPipeBusy;
  std::vector<uint8_t> URReadBusy;
  std::vector<uint8_t> URWriteBusy;
  std::vector<uint8_t> PredBusy;
  std::vector<uint8_t> MemCommandBusy;
  std::array<std::vector<uint8_t>, 4> ReadBankBusy;
  std::array<std::vector<uint8_t>, 4> WriteBankBusy;
  std::vector<uint8_t> MemLoadSlots;
  std::array<std::vector<uint8_t>, 4> ResultQueue;

  void ensure(unsigned N);
  bool freeAt(unsigned T, const KGPUOpModel &M) const;
  bool freeReadBank(unsigned Bank, unsigned From, unsigned To) const;
  bool freeWriteBank(unsigned Bank, unsigned From, unsigned To) const;
};

} // namespace KGPU
} // namespace llvm

#endif // LLVM_LIB_TARGET_KGPU_KGPUSCHEDSUPPORT_H
