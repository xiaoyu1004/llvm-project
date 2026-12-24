//===-- KGPUSchedSupport.cpp - K-GPU bank and resource model -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUSchedSupport.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>

using namespace llvm;

namespace llvm {
namespace KGPU {

static bool isGPR(unsigned Reg) {
  return Register(Reg).isValid() && Reg != KGPU::RZ &&
         KGPU::GPR32RegClass.contains(Register(Reg));
}

static unsigned gprEncoding(const MachineInstr &MI, unsigned Reg) {
  if (const MachineFunction *MF = MI.getMF())
    if (const TargetRegisterInfo *TRI = MF->getSubtarget().getRegisterInfo())
      return TRI->getEncodingValue(Register(Reg).asMCReg());
  return Reg & 127;
}

KGPUBankInfo KGPUBankInfo::analyze(const MachineInstr &MI) {
  KGPUBankInfo Out;
  SmallVector<unsigned, 8> SrcSeen;
  SmallVector<unsigned, 8> DstSeen;
  auto AddSrc = [&](unsigned R) {
    if (!isGPR(R))
      return;
    unsigned Enc = gprEncoding(MI, R);
    for (unsigned E : SrcSeen)
      if (E == Enc)
        return;
    SrcSeen.push_back(Enc);
    Out.SrcCount[Enc & 3]++;
    Out.SrcBanks |= 1u << (Enc & 3);
  };
  auto AddDst = [&](unsigned R) {
    if (!isGPR(R))
      return;
    unsigned Enc = gprEncoding(MI, R);
    for (unsigned E : DstSeen)
      if (E == Enc)
        return;
    DstSeen.push_back(Enc);
    Out.DstCount[Enc & 3]++;
    Out.DstBanks |= 1u << (Enc & 3);
  };
  for (const MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.getReg())
      continue;
    unsigned R = MO.getReg().asMCReg().id();
    if (MO.isDef())
      AddDst(R);
    else
      AddSrc(R);
  }
  for (MCPhysReg R : MI.getDesc().implicit_uses())
    AddSrc(R);
  for (MCPhysReg R : MI.getDesc().implicit_defs())
    AddDst(R);
  unsigned Max = 0;
  for (unsigned C : Out.SrcCount)
    Max = std::max(Max, C);
  Out.Rounds = std::max(1u, Max);
  Out.DualRound = Max > 1;
  return Out;
}

std::string KGPUBankInfo::describe() const {
  std::string S = "banks=";
  for (unsigned B = 0; B < 4; ++B) {
    if (B)
      S += ",";
    S += std::to_string(SrcCount[B]);
  }
  S += " rounds=" + std::to_string(Rounds);
  S += DualRound ? " dual" : " single";
  return S;
}

static KGPUOpModel baseModel(unsigned Opcode, const char *Name) {
  KGPUOpModel M;
  M.Name = Name ? Name : "";
  M.Pipe = KGPUPipeClass::ScalarFast;
  M.Latency = 6;
  M.Occupancy = 4;
  M.WriteStart = 5;
  M.WriteLen = 4;
  M.IsVector = true;
  switch (Opcode) {
  case KGPU::NOP:
    M.Pipe = KGPUPipeClass::NOP;
    M.Latency = 1;
    M.Occupancy = 1;
    M.WriteLen = 0;
    M.IsVector = false;
    break;
  case KGPU::EXIT:
    M.Pipe = KGPUPipeClass::Barrier;
    M.Latency = 1;
    M.Occupancy = 1;
    M.WriteLen = 0;
    M.IsVector = false;
    M.IsTerminator = true;
    break;
  case KGPU::BRA:
    M.Pipe = KGPUPipeClass::Branch;
    M.Latency = 3;
    M.Occupancy = 1;
    M.WriteLen = 0;
    M.IsVector = false;
    M.IsBranch = true;
    M.IsTerminator = true;
    break;
  case KGPU::ULDC:
  case KGPU::S2UR:
  case KGPU::UMOVI:
  case KGPU::UMOVHI:
  case KGPU::UIADD3:
  case KGPU::UIADDI:
  case KGPU::ULOP3:
  case KGPU::ULOPI:
  case KGPU::UISETP:
  case KGPU::UISETPI:
  case KGPU::VOTEU:
  case KGPU::VOTEU_R:
  case KGPU::UMSK:
    M.Pipe = KGPUPipeClass::UDP;
    M.Latency = 3;
    M.Occupancy = 1;
    M.WriteStart = 2;
    M.WriteLen = 1;
    M.URBusyCycle = 2;
    M.IsVector = false;
    M.IsUDP = true;
    break;
  case KGPU::UIMAD:
  case KGPU::UIMULI:
    M.Pipe = KGPUPipeClass::UIMul;
    M.Latency = 4;
    M.Occupancy = 1;
    M.WriteStart = 3;
    M.WriteLen = 1;
    M.URBusyCycle = 3;
    M.IsVector = false;
    M.IsUDP = true;
    break;
  case KGPU::R2UR:
    M.Pipe = KGPUPipeClass::R2UR;
    M.Latency = 8;
    M.Occupancy = 1;
    M.WriteStart = 7;
    M.WriteLen = 1;
    M.URBusyCycle = 7;
    M.IsVector = false;
    M.IsUDP = true;
    break;
  case KGPU::IMAD_RR:
  case KGPU::IMAD_UR:
  case KGPU::IMAD_RU:
  case KGPU::IMULI:
    M.Pipe = KGPUPipeClass::ScalarMul;
    M.Latency = 8;
    M.Occupancy = 4;
    M.WriteStart = 7;
    M.WriteLen = 4;
    break;
  case KGPU::FADD_R:
  case KGPU::FADD_UR:
  case KGPU::FP_FADD:
  case KGPU::FP_FMUL:
  case KGPU::FP_FFMA:
  case KGPU::FP_FMNMX:
  case KGPU::FP_F2BF2:
  case KGPU::FP_F2I:
  case KGPU::FP_I2F:
    M.Pipe = KGPUPipeClass::VectorFP;
    M.Latency = 10;
    M.Occupancy = 4;
    M.WriteStart = 9;
    M.WriteLen = 4;
    break;
  case KGPU::ISETP_R:
  case KGPU::ISETP_UR:
  case KGPU::ISETPI:
  case KGPU::FP_FSETP:
  case KGPU::FP_FSETP_I:
    M.Pipe = KGPUPipeClass::VectorPred;
    M.Latency = 8;
    M.Occupancy = 4;
    M.WriteStart = 5;
    M.WriteLen = 0;
    M.PredBusyStart = 5;
    break;
  case KGPU::FP_MUFU:
    M.Pipe = KGPUPipeClass::VectorSFU;
    M.Latency = 34;
    M.Occupancy = 8;
    M.WriteStart = 5;
    M.WriteLen = 4;
    M.IsSFU = true;
    break;
  case KGPU::FP_BF2F:
    M.Pipe = KGPUPipeClass::ScalarFast;
    M.Latency = 6;
    M.Occupancy = 4;
    M.WriteStart = 5;
    M.WriteLen = 4;
    break;
  case KGPU::LDG:
  case KGPU::LDG_UR:
  case KGPU::LDG_SZ:
    M.Pipe = KGPUPipeClass::VectorMem;
    M.Latency = 8;
    M.Occupancy = 4;
    M.WriteStart = 5;
    M.WriteLen = 4;
    M.IsLoad = true;
    M.IsMem = true;
    M.Width = 32;
    break;
  case KGPU::LDG_W2:
    M.Pipe = KGPUPipeClass::VectorMem;
    M.Latency = 12;
    M.Occupancy = 8;
    M.WriteStart = 5;
    M.WriteLen = 4;
    M.IsLoad = true;
    M.IsMem = true;
    M.Width = 64;
    break;
  case KGPU::LDG_W4:
    M.Pipe = KGPUPipeClass::VectorMem;
    M.Latency = 20;
    M.Occupancy = 16;
    M.WriteStart = 5;
    M.WriteLen = 4;
    M.IsLoad = true;
    M.IsMem = true;
    M.Width = 128;
    break;
  case KGPU::STG:
  case KGPU::STG_UR:
  case KGPU::STG_SZ:
    M.Pipe = KGPUPipeClass::VectorMem;
    M.Latency = 1;
    M.Occupancy = 4;
    M.WriteStart = 0;
    M.WriteLen = 0;
    M.IsStore = true;
    M.IsMem = true;
    M.Width = 32;
    break;
  case KGPU::STG_W2:
    M.Pipe = KGPUPipeClass::VectorMem;
    M.Latency = 2;
    M.Occupancy = 8;
    M.WriteStart = 0;
    M.WriteLen = 0;
    M.IsStore = true;
    M.IsMem = true;
    M.Width = 64;
    break;
  case KGPU::STG_W4:
    M.Pipe = KGPUPipeClass::VectorMem;
    M.Latency = 4;
    M.Occupancy = 16;
    M.WriteStart = 0;
    M.WriteLen = 0;
    M.IsStore = true;
    M.IsMem = true;
    M.Width = 128;
    break;
  case KGPU::LDS_SZ:
  case KGPU::LDS_W2:
  case KGPU::LDS_W4:
    M.Pipe = KGPUPipeClass::SharedMem;
    M.Latency = Opcode == KGPU::LDS_W4 ? 16
                  : (Opcode == KGPU::LDS_W2 ? 8 : 4);
    M.Occupancy = Opcode == KGPU::LDS_W4 ? 16
                   : (Opcode == KGPU::LDS_W2 ? 8 : 4);
    M.WriteStart = 5;
    M.WriteLen = 4;
    M.IsLoad = true;
    M.IsMem = true;
    M.Width = Opcode == KGPU::LDS_W4 ? 128
               : (Opcode == KGPU::LDS_W2 ? 64 : 32);
    break;
  case KGPU::STS_SZ:
  case KGPU::STS_W2:
  case KGPU::STS_W4:
    M.Pipe = KGPUPipeClass::SharedMem;
    M.Latency = Opcode == KGPU::STS_W4 ? 4
                  : (Opcode == KGPU::STS_W2 ? 2 : 1);
    M.Occupancy = Opcode == KGPU::STS_W4 ? 16
                   : (Opcode == KGPU::STS_W2 ? 8 : 4);
    M.WriteStart = 0;
    M.WriteLen = 0;
    M.IsStore = true;
    M.IsMem = true;
    M.Width = Opcode == KGPU::STS_W4 ? 128
               : (Opcode == KGPU::STS_W2 ? 64 : 32);
    break;
  case KGPU::SHFL_IDX:
  case KGPU::SHFL_XOR:
  case KGPU::SHFL_UP:
  case KGPU::SHFL_DN:
    M.Pipe = KGPUPipeClass::SharedWarp;
    M.Latency = 6;
    M.Occupancy = 4;
    M.WriteStart = 5;
    M.WriteLen = 4;
    break;
  case KGPU::ATOM_RMW:
    M.Pipe = KGPUPipeClass::Atomic;
    M.Latency = 20;
    M.Occupancy = 4;
    M.WriteStart = 5;
    M.WriteLen = 4;
    M.IsLoad = true;
    M.IsStore = true;
    M.IsMem = true;
    M.IsAtomic = true;
    break;
  case KGPU::MBAR_INIT:
  case KGPU::MBAR_ARRIVE:
  case KGPU::MBAR_WAIT:
  case KGPU::UTMA_LD:
  case KGPU::UTMA_ST:
  case KGPU::UMMA:
  case KGPU::SETMAXREG:
  case KGPU::LDTM32:
  case KGPU::STTM32:
  case KGPU::LDTM128:
  case KGPU::STTM128:
  case KGPU::MEMBAR:
  case KGPU::BAR_SYNC:
    M.Pipe = KGPUPipeClass::Barrier;
    M.Latency = 1;
    M.Occupancy = 1;
    M.WriteStart = 0;
    M.WriteLen = 0;
    M.IsBarrier = true;
    M.IsMem = Opcode == KGPU::MEMBAR;
    M.IsVector = false;
    break;
  default:
    break;
  }
  return M;
}

KGPUOpModel KGPUOpModel::analyze(const MachineInstr &MI) {
  unsigned Op = MI.getOpcode();
  const char *Name = "";
  if (const MachineFunction *MF = MI.getMF())
    Name = MF->getSubtarget().getInstrInfo()->getName(Op).data();
  KGPUOpModel M = baseModel(Op, Name);
  M.Banks = KGPUBankInfo::analyze(MI);
  M.DualRound = M.Banks.DualRound;
  if (M.DualRound && M.Pipe != KGPUPipeClass::VectorMem &&
      M.Pipe != KGPUPipeClass::UDP && M.Pipe != KGPUPipeClass::UIMul &&
      M.Pipe != KGPUPipeClass::R2UR && !M.IsMem) {
    M.Latency += 4;
    M.WriteStart += 4;
  }
  if (M.Pipe == KGPUPipeClass::VectorMem || M.Pipe == KGPUPipeClass::SharedMem)
    M.IsVector = true;
  if (M.Pipe == KGPUPipeClass::UDP || M.Pipe == KGPUPipeClass::UIMul ||
      M.Pipe == KGPUPipeClass::R2UR || M.Pipe == KGPUPipeClass::Barrier ||
      M.Pipe == KGPUPipeClass::NOP || M.Pipe == KGPUPipeClass::Branch)
    M.IsVector = false;
  return M;
}

bool KGPUOpModel::writesUR() const { return URBusyCycle != 0; }
bool KGPUOpModel::writesPred() const { return PredBusyStart != 0; }

KGPUResourceCalendar::KGPUResourceCalendar(unsigned Max) : MaxCycles(Max) {
  ensure(64);
}

void KGPUResourceCalendar::ensure(unsigned N) {
  if (N > MaxCycles)
    N = MaxCycles;
  auto Grow = [&](std::vector<uint8_t> &V) {
    if (V.size() < N)
      V.resize(N, 0);
  };
  Grow(VecPipeBusy);
  Grow(URReadBusy);
  Grow(URWriteBusy);
  Grow(PredBusy);
  Grow(MemCommandBusy);
  for (unsigned B = 0; B < 4; ++B) {
    Grow(ReadBankBusy[B]);
    Grow(WriteBankBusy[B]);
    Grow(ResultQueue[B]);
  }
  Grow(MemLoadSlots);
}

bool KGPUResourceCalendar::freeReadBank(unsigned Bank, unsigned From,
                                        unsigned To) const {
  const auto &V = ReadBankBusy[Bank];
  for (unsigned C = From; C < To; ++C)
    if (C < V.size() && V[C])
      return false;
  return true;
}

bool KGPUResourceCalendar::freeWriteBank(unsigned Bank, unsigned From,
                                         unsigned To) const {
  const auto &V = WriteBankBusy[Bank];
  const auto &Q = ResultQueue[Bank];
  for (unsigned C = From; C < To; ++C) {
    if (C < V.size() && V[C])
      return false;
    if (C < Q.size() && Q[C] >= 16)
      return false;
  }
  return true;
}

static bool anyBusy(const std::vector<uint8_t> &V, unsigned From, unsigned To) {
  for (unsigned C = From; C < To; ++C)
    if (C < V.size() && V[C])
      return true;
  return false;
}

bool KGPUResourceCalendar::freeAt(unsigned T, const KGPUOpModel &M) const {
  if (T >= MaxCycles)
    return false;
  unsigned Occ = std::max(1u, M.Occupancy);
  if (anyBusy(VecPipeBusy, T, T + Occ))
    return false;
  for (unsigned B = 0; B < 4; ++B) {
    unsigned Cnt = M.Banks.SrcCount[B];
    if (Cnt) {
      unsigned From = T + 1;
      unsigned To = From + 4 * Cnt;
      if (!freeReadBank(B, From, To))
        return false;
    }
  }
  if (M.WriteLen) {
    for (unsigned B = 0; B < 4; ++B) {
      if (!M.Banks.DstCount[B])
        continue;
      unsigned From = T + M.WriteStart;
      unsigned To = From + M.WriteLen;
      if (!freeWriteBank(B, From, To))
        return false;
    }
  }
  if (M.writesUR()) {
    unsigned C = T + M.URBusyCycle;
    if (C < URWriteBusy.size() && URWriteBusy[C])
      return false;
    if (C < URReadBusy.size() && URReadBusy[C])
      return false;
  }
  if (M.writesPred()) {
    unsigned C = T + M.PredBusyStart;
    if (C < PredBusy.size() && PredBusy[C])
      return false;
  }
  if (M.IsStore || M.IsAtomic) {
    if (T < MemCommandBusy.size() && MemCommandBusy[T])
      return false;
  }
  if (M.IsLoad) {
    for (unsigned C = T; C < T + 8; ++C)
      if (C < MemLoadSlots.size() && MemLoadSlots[C] >= 8)
        return false;
  }
  return true;
}

unsigned KGPUResourceCalendar::earliestIssue(unsigned Start,
                                             const KGPUOpModel &M) const {
  unsigned Limit = std::min(MaxCycles, Start + 4096);
  for (unsigned T = Start; T < Limit; ++T)
    if (freeAt(T, M))
      return T;
  return Limit;
}

void KGPUResourceCalendar::reserve(unsigned T, const KGPUOpModel &M) {
  unsigned Need = T + std::max(1u, M.Occupancy) + 64;
  if (Need > MaxCycles)
    Need = MaxCycles;
  ensure(Need);
  unsigned Occ = std::max(1u, M.Occupancy);
  for (unsigned C = T; C < T + Occ && C < VecPipeBusy.size(); ++C)
    VecPipeBusy[C] = 1;
  for (unsigned B = 0; B < 4; ++B) {
    unsigned Cnt = M.Banks.SrcCount[B];
    if (Cnt) {
      for (unsigned C = T + 1; C < T + 1 + 4 * Cnt && C < ReadBankBusy[B].size();
           ++C)
        ReadBankBusy[B][C] = 1;
    }
  }
  if (M.WriteLen) {
    for (unsigned B = 0; B < 4; ++B) {
      if (!M.Banks.DstCount[B])
        continue;
      for (unsigned C = T + M.WriteStart;
           C < T + M.WriteStart + M.WriteLen && C < WriteBankBusy[B].size();
           ++C) {
        WriteBankBusy[B][C] = 1;
        if (C < ResultQueue[B].size() && ResultQueue[B][C] < 255)
          ResultQueue[B][C]++;
      }
    }
  }
  if (M.writesUR() && T + M.URBusyCycle < URWriteBusy.size())
    URWriteBusy[T + M.URBusyCycle] = 1;
  if (M.writesPred() && T + M.PredBusyStart < PredBusy.size())
    PredBusy[T + M.PredBusyStart] = 1;
  if ((M.IsStore || M.IsAtomic) && T < MemCommandBusy.size())
    MemCommandBusy[T] = 1;
  if (M.IsLoad) {
    for (unsigned C = T; C < T + 8 && C < MemLoadSlots.size(); ++C)
      if (MemLoadSlots[C] < 255)
        MemLoadSlots[C]++;
  }
  NextCycle = std::max(NextCycle, T + std::max(1u, M.Occupancy));
}

} // namespace KGPU
} // namespace llvm
