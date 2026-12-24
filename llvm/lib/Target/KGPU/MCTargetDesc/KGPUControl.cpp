//===-- KGPUControl.cpp - K-ISA control scheduler and verifier -----------===//

#include "KGPUControl.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace llvm;
using namespace llvm::KGPU;

namespace {

constexpr int LAT_NONE = 0;
constexpr int LAT_INT = 1;
constexpr int LAT_IMUL = 2;
constexpr int LAT_FP = 3;
constexpr int LAT_PRED = 4;
constexpr int LAT_VARIABLE = 5;
constexpr int LAT_ASYNC = 6;
constexpr int LAT_CTRL = 7;
constexpr int LAT_UDP = 8;
constexpr int LAT_UIMAD = 9;

constexpr int MAX_STALL = 15;
constexpr int NUM_SB = 6;
constexpr int SB_MASK = (1 << NUM_SB) - 1;
constexpr int NO_SB = 7;
constexpr int RZ = 127;
constexpr int URZ = 31;
constexpr int PT = 7;
constexpr int UPT = 7;
constexpr int SFU_OCCUPANCY = 8;

constexpr int SR_AMASK = 0x08;
constexpr int SYS_LDTM32 = 0x0;
constexpr int SYS_LDTM128 = 0x1;
constexpr int SYS_STTM32 = 0x2;
constexpr int SYS_BAR_SYNC = 0x3;
constexpr int SYS_BAR_ARV = 0x4;
constexpr int SYS_MBAR_INIT = 0x5;
constexpr int SYS_MBAR_ARRIVE = 0x6;
constexpr int SYS_MBAR_WAIT = 0x7;
constexpr int SYS_SETMAXREG_DEC = 0x8;
constexpr int SYS_SETMAXREG_INC = 0x9;
constexpr int SYS_STTM128 = 0xA;

const std::string REG_V = "v";
const std::string REG_U = "u";
const std::string REG_P = "p";
const std::string REG_UP = "up";
const std::string REG_AMASK = "am";
const std::string FENCE_KEY = "__fence__";

int pipeOccupancy(int Lat) {
  switch (Lat) {
  case LAT_NONE: return 1;
  case LAT_INT: return 4;
  case LAT_IMUL: return 4;
  case LAT_FP: return 4;
  case LAT_PRED: return 4;
  case LAT_VARIABLE: return 4;
  case LAT_ASYNC: return 1;
  case LAT_CTRL: return 1;
  case LAT_UDP: return 1;
  case LAT_UIMAD: return 1;
  default: return 1;
  }
}

int fixedLatencyBase(int Lat) {
  switch (Lat) {
  case LAT_INT: return 6;
  case LAT_IMUL: return 8;
  case LAT_FP: return 10;
  case LAT_PRED: return 8;
  case LAT_UDP: return 3;
  case LAT_UIMAD: return 4;
  case LAT_CTRL: return 3;
  default: return 0;
  }
}

int occupancyOf(const SemInst &S) {
  if (S.Name == "MUFU")
    return SFU_OCCUPANCY;
  return pipeOccupancy(S.LatClass);
}

int memSize(const SemInst &S) {
  const std::string &N = S.Name;
  if (N == "LDG" || N == "STG" || N == "LDS" || N == "STS" ||
      N == "LDG.UR" || N == "STG.UR")
    return S.D.Sub & 7;
  return 4;
}

int sizeNbytes(int Sz) {
  switch (Sz & 7) {
  case 0: case 1: return 1;
  case 2: case 3: return 2;
  case 4: return 4;
  case 5: return 8;
  case 6: return 16;
  default: return 4;
  }
}

int sizeNregs(int Sz) { return std::max(1, sizeNbytes(Sz) / 4); }

int sizeVecWidth(int Sz) {
  switch (Sz & 7) {
  case 0: case 1: case 2: case 3: return 0;
  case 4: return 1;
  case 5: return 2;
  case 6: return 3;
  default: return 0;
  }
}

bool isSys(const SemInst &S) { return S.Name == "SYS_CTRL_OP"; }
int sysSub(const SemInst &S) { return isSys(S) ? (S.D.Sub & 0xF) : -1; }

bool sysUsesVector(const SemInst &S) {
  int Sub = sysSub(S);
  return Sub == SYS_LDTM32 || Sub == SYS_LDTM128 || Sub == SYS_STTM32 ||
         Sub == SYS_STTM128;
}

int sysVectorCount(const SemInst &S) {
  int Sub = sysSub(S);
  return (Sub == SYS_LDTM128 || Sub == SYS_STTM128) ? 4 : 1;
}

RegRange regRange(const std::string &Cls, int Lo, int Hi) {
  return RegRange{Cls, Lo, Hi};
}

bool isZeroReg(const std::string &Cls, int Reg) {
  return (Cls == REG_V && Reg == RZ) || (Cls == REG_U && Reg == URZ);
}

void regKeys(const SemInst &S, std::vector<std::string> &Reads,
             std::vector<std::string> &Writes) {
  Reads.clear();
  Writes.clear();
  for (const RegRange &R : S.Reads) {
    if (isZeroReg(R.Cls, R.Lo))
      continue;
    for (int I = R.Lo; I <= R.Hi; ++I) {
      if (!isZeroReg(R.Cls, I))
        Reads.push_back(R.Cls + std::to_string(I));
    }
  }
  for (const RegRange &R : S.Writes) {
    if (isZeroReg(R.Cls, R.Lo))
      continue;
    for (int I = R.Lo; I <= R.Hi; ++I) {
      if (!isZeroReg(R.Cls, I))
        Writes.push_back(R.Cls + std::to_string(I));
    }
  }
}

bool writesScoreboard(const SemInst &S) {
  const std::string &N = S.Name;
  if (N == "LDG" || N == "LDG.UR" || N == "LDS" || N == "SHFL" ||
      N == "ATOM" || N == "MUFU" || N == "MEMBAR")
    return true;
  int Sub = sysSub(S);
  return Sub == SYS_LDTM32 || Sub == SYS_LDTM128;
}

bool readsScoreboard(const SemInst &S) {
  const std::string &N = S.Name;
  if (N == "STG" || N == "STG.UR" || N == "STS")
    return true;
  int Sub = sysSub(S);
  return Sub == SYS_STTM32 || Sub == SYS_STTM128;
}

bool dualRound(const SemInst &S) {
  std::vector<int> Srcs;
  for (const RegRange &R : S.Reads) {
    if (R.Cls == REG_V && R.Lo != RZ)
      Srcs.push_back(R.Lo);
  }
  std::sort(Srcs.begin(), Srcs.end());
  Srcs.erase(std::unique(Srcs.begin(), Srcs.end()), Srcs.end());
  if (Srcs.size() < 2)
    return false;
  std::set<int> Banks;
  for (int R : Srcs)
    Banks.insert(R % 4);
  return Banks.size() != Srcs.size();
}

int fixedLatency(const SemInst &S) {
  int Base = fixedLatencyBase(S.LatClass);
  if (Base && dualRound(S))
    Base += 4;
  return Base;
}

int sourceReadSlots(const SemInst &S) {
  const std::string &N = S.Name;
  if ((N == "STG" || N == "STG.UR" || N == "STS") &&
      (S.D.Sub & 7) == 6)
    return 8;
  if (sysSub(S) == SYS_STTM128)
    return 8;
  return occupancyOf(S);
}

int readsSourceWidth(const SemInst &S) {
  if (!readsScoreboard(S))
    return 0;
  return std::max(occupancyOf(S), 1);
}

int preferredSB(const SemInst &S, bool IsWrite) {
  std::string Name = S.Name;
  int Sub = sysSub(S);
  if (Sub >= 0) {
    switch (Sub) {
    case SYS_LDTM32: Name = "LDTM.32"; break;
    case SYS_LDTM128: Name = "LDTM.128"; break;
    case SYS_STTM32: Name = "STTM.32"; break;
    case SYS_STTM128: Name = "STTM.128"; break;
    case SYS_BAR_SYNC: Name = "BAR.SYNC"; break;
    case SYS_BAR_ARV: Name = "BAR.ARV"; break;
    case SYS_MBAR_INIT: Name = "MBAR.INIT"; break;
    case SYS_MBAR_ARRIVE: Name = "MBAR.ARRIVE"; break;
    case SYS_MBAR_WAIT: Name = "MBAR.WAIT"; break;
    case SYS_SETMAXREG_DEC: Name = "SETMAXREG.DEC"; break;
    case SYS_SETMAXREG_INC: Name = "SETMAXREG.INC"; break;
    default: break;
    }
  }
  if (Name == "LDG" || Name == "LDG.UR")
    return 0;
  if (Name == "ATOM")
    return 1;
  if (Name == "LDS" || Name == "LDTM.32" || Name == "LDTM.128" ||
      Name == "SHFL")
    return 2;
  if (Name == "MUFU")
    return 3;
  if (Name == "STG" || Name == "STG.UR" || Name == "STS" ||
      Name == "STTM.32" || Name == "STTM.128")
    return 4;
  if (Name == "MEMBAR")
    return 5;
  return IsWrite ? 0 : 5;
}

void addVec(std::vector<RegRange> &Out, int Reg, int NRegs) {
  if (Reg != RZ)
    Out.push_back(regRange(REG_V, Reg, Reg + NRegs - 1));
}

void addU(std::vector<RegRange> &Out, int Reg) {
  if ((Reg & 0x1F) != URZ)
    Out.push_back(regRange(REG_U, Reg & 0x1F, Reg & 0x1F));
}

bool guardIsUniform(const SemInst &S) {
  if (S.IsBarrier || S.IsBranch || S.IsTerminator)
    return true;
  if (S.Name == "UTMA" || S.Name == "UMMA" || S.Name == "MEMBAR")
    return true;
  static const std::set<std::string> Ops = {
      "UIADD3", "UIADD.I", "UIMAD", "UIMUL.I", "ULOP3", "ULOP.I", "ULDC",
      "UMOV.I", "S2UR", "R2UR", "UISETP", "UISETP.I", "VOTEU", "UMSK"};
  if (Ops.count(S.Name))
    return true;
  for (const RegRange &R : S.Reads)
    if (R.Cls == REG_V || R.Cls == REG_P)
      return false;
  for (const RegRange &R : S.Writes)
    if (R.Cls == REG_V || R.Cls == REG_P)
      return false;
  return true;
}

bool readsAmask(const SemInst &S) {
  if (S.Name == "VOTEU" || S.Name == "R2UR")
    return true;
  if (S.Name == "S2R" || S.Name == "S2UR")
    return (S.D.Imm16 & 0x1F) == SR_AMASK;
  if (S.Name == "UMSK" || S.Name == "NOP")
    return false;
  for (const RegRange &R : S.Reads)
    if (R.Cls == REG_V || R.Cls == REG_P)
      return true;
  for (const RegRange &R : S.Writes)
    if (R.Cls == REG_V || R.Cls == REG_P)
      return true;
  return false;
}

struct Constraint {
  int Producer = 0;
  int Consumer = 0;
  int Required = 0;
};

struct Pend {
  std::map<std::string, int> Pand;
  std::map<std::string, int> PRd;
  int Outstanding = 0;

  bool merge(const Pend &Other) {
    bool Changed = false;
    for (const auto &KV : Other.Pand) {
      int New = Pand[KV.first] | KV.second;
      if (New != Pand[KV.first]) {
        Pand[KV.first] = New;
        Changed = true;
      }
    }
    for (const auto &KV : Other.PRd) {
      int New = PRd[KV.first] | KV.second;
      if (New != PRd[KV.first]) {
        PRd[KV.first] = New;
        Changed = true;
      }
    }
    int NewOut = (Outstanding | Other.Outstanding) & SB_MASK;
    if (NewOut != Outstanding) {
      Outstanding = NewOut;
      Changed = true;
    }
    return Changed;
  }
};

int maxStallOrOccupancy(const std::vector<SemInst> &Sem,
                        const std::vector<DecodedInst> &Insts, int U) {
  if (Insts[U].Stall == 0)
    return occupancyOf(Sem[U]);
  return Insts[U].Stall;
}

bool hasIntersection(const std::vector<std::string> &A,
                     const std::vector<std::string> &B) {
  for (const std::string &X : A) {
    for (const std::string &Y : B)
      if (X == Y)
        return true;
  }
  return false;
}

std::vector<Constraint> buildConstraints(
    const std::vector<SemInst> &Sem, const std::vector<DecodedInst> &Insts,
    const std::vector<std::vector<int>> &Cfg) {
  std::vector<Constraint> Out;
  int N = static_cast<int>(Insts.size());
  std::vector<std::string> Reads, Writes, R2, W2;
  for (int I = 0; I < N; ++I) {
    regKeys(Sem[I], Reads, Writes);
    int Latency = fixedLatency(Sem[I]);
    if (Writes.empty() || !Latency)
      continue;
    std::vector<int> Best(N, -1);
    Best[I] = 0;
    std::deque<int> Frontier;
    Frontier.push_back(I);
    while (!Frontier.empty()) {
      int U = Frontier.front();
      Frontier.pop_front();
      int Elapsed = Best[U];
      for (int V : Cfg[U]) {
        int Gap = Elapsed +
                  std::max(1, maxStallOrOccupancy(Sem, Insts, U));
        if (V == I && Gap > 0) {
          if (hasIntersection(Writes, Reads))
            Out.push_back(Constraint{I, I, Latency});
          continue;
        }
        if (Best[V] != -1 && Best[V] <= Gap)
          continue;
        Best[V] = Gap;
        regKeys(Sem[V], R2, W2);
        if (hasIntersection(Writes, R2) || hasIntersection(Writes, W2)) {
          Out.push_back(Constraint{I, V, Latency});
          continue;
        }
        if (Gap >= Latency)
          continue;
        Frontier.push_back(V);
      }
    }
  }
  for (int I = 0; I < N; ++I) {
    regKeys(Sem[I], Reads, Writes);
    if (Reads.empty())
      continue;
    int Need = std::max(occupancyOf(Sem[I]), sourceReadSlots(Sem[I]));
    if (Need <= 1)
      continue;
    std::vector<int> Best(N, -1);
    Best[I] = 0;
    std::deque<int> Frontier;
    Frontier.push_back(I);
    while (!Frontier.empty()) {
      int U = Frontier.front();
      Frontier.pop_front();
      int Elapsed = Best[U];
      for (int V : Cfg[U]) {
        int Gap = Elapsed +
                  std::max(1, maxStallOrOccupancy(Sem, Insts, U));
        if (Best[V] != -1 && Best[V] <= Gap)
          continue;
        Best[V] = Gap;
        regKeys(Sem[V], R2, W2);
        if (V != I && hasIntersection(Reads, W2)) {
          Out.push_back(Constraint{I, V, Need});
          continue;
        }
        if (Gap >= Need)
          continue;
        Frontier.push_back(V);
      }
    }
  }
  return Out;
}

bool minGapPath(const std::vector<std::vector<int>> &Cfg,
                const std::vector<int> &Stall, int Producer, int Consumer,
                int &GapOut, std::vector<int> &PathOut) {
  const int INF = 1 << 30;
  int N = static_cast<int>(Cfg.size());
  if (Producer == Consumer) {
    std::vector<int> Best(N, INF);
    using P = std::pair<int, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> Heap;
    for (int V : Cfg[Producer]) {
      int Cand = std::max(1, Stall[Producer]);
      if (Cand < Best[V]) {
        Best[V] = Cand;
        Heap.push({Cand, V});
      }
    }
    while (!Heap.empty()) {
      auto [Gap, U] = Heap.top();
      Heap.pop();
      if (U == Producer) {
        GapOut = Gap;
        PathOut = {Producer};
        return true;
      }
      if (Gap > Best[U])
        continue;
      for (int V : Cfg[U]) {
        int Cand = Gap + std::max(1, Stall[U]);
        if (Cand < Best[V]) {
          Best[V] = Cand;
          Heap.push({Cand, V});
        }
      }
    }
    return false;
  }
  std::vector<int> Best(N, INF), Prev(N, -1);
  using P = std::pair<int, int>;
  std::priority_queue<P, std::vector<P>, std::greater<P>> Heap;
  Best[Producer] = 0;
  Heap.push({0, Producer});
  while (!Heap.empty()) {
    auto [Gap, U] = Heap.top();
    Heap.pop();
    if (U == Consumer) {
      PathOut.clear();
      int Node = Consumer;
      while (Node != Producer) {
        PathOut.push_back(Prev[Node]);
        Node = Prev[Node];
      }
      std::reverse(PathOut.begin(), PathOut.end());
      GapOut = Gap;
      return true;
    }
    if (Gap > Best[U])
      continue;
    for (int V : Cfg[U]) {
      int Cand = Gap + std::max(1, Stall[U]);
      if (Cand < Best[V]) {
        Best[V] = Cand;
        Prev[V] = U;
        Heap.push({Cand, V});
      }
    }
  }
  return false;
}

bool minGap(const std::vector<std::vector<int>> &Cfg,
            const std::vector<int> &Stall, int Producer, int Consumer,
            int &GapOut) {
  std::vector<int> Path;
  return minGapPath(Cfg, Stall, Producer, Consumer, GapOut, Path);
}

bool relaxStalls(const std::vector<SemInst> &Sem,
                 std::vector<DecodedInst> &Insts,
                 const std::vector<Constraint> &Constraints,
                 const std::vector<bool> &Manual,
                 const std::vector<std::vector<int>> &Cfg,
                 uint64_t &RoundsOut, std::string &Err) {
  int N = static_cast<int>(Insts.size());
  std::vector<int> Stall(N);
  for (int I = 0; I < N; ++I)
    Stall[I] = Manual[I] ? std::max(1, int(Insts[I].Stall))
                         : std::max(1, occupancyOf(Sem[I]));
  uint64_t Rounds = 0;
  uint64_t Limit = 4 * static_cast<uint64_t>(std::max(N, 1)) + 64;
  while (true) {
    ++Rounds;
    if (Rounds > Limit) {
      Err = "stall relaxation did not converge within the cycle bound";
      return false;
    }
    bool Changed = false;
    for (const Constraint &C : Constraints) {
      int Gap = 0;
      std::vector<int> Path;
      if (!minGapPath(Cfg, Stall, C.Producer, C.Consumer, Gap, Path))
        continue;
      if (Gap >= C.Required)
        continue;
      int Remaining = C.Required - Gap;
      for (auto It = Path.rbegin(); It != Path.rend(); ++It) {
        if (Remaining <= 0)
          break;
        int Node = *It;
        if (Manual[Node])
          continue;
        int Room = MAX_STALL - Stall[Node];
        if (Room <= 0)
          continue;
        int Add = std::min(Room, Remaining);
        Stall[Node] += Add;
        Remaining -= Add;
      }
      if (Remaining > 0) {
        Err = "needed separation cannot fit in 15-cycle Stall fields; "
              "insert an explicit NOP";
        return false;
      }
      Changed = true;
    }
    if (!Changed)
      break;
  }
  for (int I = 0; I < N; ++I)
    if (!Manual[I])
      Insts[I].Stall = Stall[I];
  RoundsOut = Rounds;
  return true;
}

int allocateSB(std::set<int> &InUse, int Preferred,
               const std::vector<int> &Pool, std::string &Err) {
  if (std::find(Pool.begin(), Pool.end(), Preferred) != Pool.end() &&
      !InUse.count(Preferred))
    return Preferred;
  for (int S : Pool)
    if (!InUse.count(S))
      return S;
  Err = "all scoreboards in pool are live";
  return -1;
}

int oldestInUse(const std::set<int> &InUse, const std::vector<int> &Pool,
                std::string &Err) {
  int Best = -1;
  for (int S : Pool)
    if (InUse.count(S) && (Best < 0 || S < Best))
      Best = S;
  if (Best < 0)
    Err = "no outstanding scoreboard to reclaim";
  return Best;
}

void clearSB(std::map<std::string, int> &M, int SB) {
  int Mask = ~(1 << SB) & SB_MASK;
  for (auto It = M.begin(); It != M.end();) {
    It->second &= Mask;
    if (!It->second)
      It = M.erase(It);
    else
      ++It;
  }
}

void clearLive(std::map<std::string, int> &M, int Live) {
  int Mask = ~Live & SB_MASK;
  for (auto It = M.begin(); It != M.end();) {
    It->second &= Mask;
    if (!It->second)
      It = M.erase(It);
    else
      ++It;
  }
}

bool assignScoreboards(const std::vector<SemInst> &Sem,
                       std::vector<DecodedInst> &Insts,
                       const std::vector<std::vector<int>> &Cfg,
                       const std::vector<bool> &Manual, std::string &Err) {
  int N = static_cast<int>(Insts.size());
  if (!N)
    return true;
  std::vector<Pend> Entries(N);
  std::vector<bool> Has(N, false);
  std::deque<int> Work;
  std::vector<bool> Queued(N, false);
  Has[0] = true;
  Work.push_back(0);
  Queued[0] = true;
  uint64_t Steps = 0;
  uint64_t Limit = 64 * static_cast<uint64_t>(std::max(N, 1));
  std::vector<std::string> Reads, Writes;
  const std::vector<int> WrPool = {0, 1, 2, 3, 5};
  const std::vector<int> RdPool = {4};

  while (!Work.empty()) {
    ++Steps;
    if (Steps > Limit) {
      Err = "scoreboard dataflow did not converge";
      return false;
    }
    int Idx = Work.front();
    Work.pop_front();
    Queued[Idx] = false;
    Pend Cur = Has[Idx] ? Entries[Idx] : Pend();
    const SemInst &SI = Sem[Idx];
    DecodedInst &D = Insts[Idx];
    regKeys(SI, Reads, Writes);

    int Live = 0;
    std::set<std::string> Touched(Reads.begin(), Reads.end());
    Touched.insert(Writes.begin(), Writes.end());
    for (const std::string &R : Touched) {
      auto It = Cur.Pand.find(R);
      if (It != Cur.Pand.end())
        Live |= It->second;
    }
    for (const std::string &W : Writes) {
      auto It = Cur.PRd.find(W);
      if (It != Cur.PRd.end())
        Live |= It->second;
    }
    if (SI.IsMem || SI.Name == "UTMA" || SI.Name == "UMMA" ||
        SI.Name == "MEMBAR") {
      auto It = Cur.Pand.find(FENCE_KEY);
      if (It != Cur.Pand.end())
        Live |= It->second;
    }
    if (SI.Name == "EXIT" || SI.Name == "RET" || SI.IsBarrier) {
      for (const auto &KV : Cur.Pand)
        Live |= KV.second;
      for (const auto &KV : Cur.PRd)
        Live |= KV.second;
      Live |= Cur.Outstanding;
      Live |= D.WaitMask;
    }
    Live &= SB_MASK;
    if (!Manual[Idx])
      D.WaitMask = Live;
    clearLive(Cur.Pand, Live);
    clearLive(Cur.PRd, Live);
    Cur.Outstanding &= (~Live) & SB_MASK;

    std::set<int> InUse;
    for (const auto &KV : Cur.Pand)
      for (int B = 0; B < NUM_SB; ++B)
        if (KV.second & (1 << B))
          InUse.insert(B);

    if (writesScoreboard(SI) && D.Dst != RZ) {
      std::string LocalErr;
      int SB = allocateSB(InUse, preferredSB(SI, true), WrPool, LocalErr);
      if (SB < 0) {
        SB = oldestInUse(InUse, WrPool, LocalErr);
        if (SB < 0) {
          Err = LocalErr;
          return false;
        }
        if (!Manual[Idx])
          D.WaitMask |= (1 << SB);
        clearSB(Cur.Pand, SB);
        InUse.clear();
        for (const auto &KV : Cur.Pand)
          for (int B = 0; B < NUM_SB; ++B)
            if (KV.second & (1 << B))
              InUse.insert(B);
      }
      if (!Manual[Idx])
        D.WrSB = SB;
      InUse.insert(SB);
    } else if (!Manual[Idx]) {
      D.WrSB = NO_SB;
    }

    if (readsScoreboard(SI)) {
      if (readsSourceWidth(SI) > occupancyOf(SI)) {
        Err = SI.Name + " reads more source data than one scoreboard can cover";
        return false;
      }
      if (!Manual[Idx])
        D.RdSB = preferredSB(SI, false);
    } else if (!Manual[Idx]) {
      D.RdSB = NO_SB;
    }

    Pend Out = Cur;
    if (writesScoreboard(SI) && D.WrSB != NO_SB) {
      int Bit = 1 << D.WrSB;
      Out.Outstanding |= Bit;
      if (SI.Name == "MEMBAR") {
        Out.Pand[FENCE_KEY] |= Bit;
      } else {
        for (const std::string &W : Writes)
          Out.Pand[W] |= Bit;
      }
    }
    if (readsScoreboard(SI) && D.RdSB != NO_SB) {
      int Bit = 1 << D.RdSB;
      for (const std::string &R : Reads)
        if (!R.empty() && R[0] == 'v')
          Out.PRd[R] |= Bit;
    }
    for (int Succ : Cfg[Idx]) {
      if (!Has[Succ]) {
        Entries[Succ] = Out;
        Has[Succ] = true;
        if (!Queued[Succ]) {
          Work.push_back(Succ);
          Queued[Succ] = true;
        }
      } else if (Entries[Succ].merge(Out)) {
        if (!Queued[Succ]) {
          Work.push_back(Succ);
          Queued[Succ] = true;
        }
      }
    }
  }
  return true;
}

} // namespace

SemInst llvm::KGPU::analyzeInst(const DecodedInst &D) {
  SemInst S;
  S.D = D;
  S.Name = getOpcodeName(D.Opcode);
  auto VecDst = [&](int NRegs = 1) { addVec(S.Writes, D.Dst, NRegs); };
  auto VecSrc = [&](int Reg, int NRegs = 1) { addVec(S.Reads, Reg, NRegs); };
  auto AddU = [&](int Reg) { addU(S.Reads, Reg); };
  auto AddUWrite = [&](int Reg) { addU(S.Writes, Reg); };
  auto AddP = [&](int Reg, bool UP = false) {
    S.Reads.push_back(regRange(UP ? REG_UP : REG_P, Reg, Reg));
  };
  auto AddPWrite = [&](int Reg, bool UP = false) {
    S.Writes.push_back(regRange(UP ? REG_UP : REG_P, Reg, Reg));
  };
  auto Fixed = [&](int Lat) {
    S.LatClass = Lat;
    S.Occupancy = pipeOccupancy(Lat);
  };

  const std::string &N = S.Name;
  int Sub = D.Sub;

  if (N == "FFMA" || N == "FADD" || N == "FMUL") {
    VecDst();
    VecSrc(D.S0);
    int Src1UR = (Sub >> 5) & 1;
    int Src2UR = Sub & 1;
    if (N == "FFMA") {
      if (Src1UR)
        AddU(D.S1);
      else
        VecSrc(D.S1);
      if (Src2UR)
        AddU(D.S2);
      else
        VecSrc(D.S2);
    } else if (N == "FADD") {
      if (Src2UR)
        AddU(D.S2);
      else
        VecSrc(D.S2);
    } else {
      if (Sub & 1)
        AddU(D.S1);
      else
        VecSrc(D.S1);
    }
    Fixed(LAT_FP);
  } else if (N == "FADD.I" || N == "FMUL.I") {
    VecDst();
    VecSrc(D.S0);
    Fixed(LAT_FP);
  } else if (N == "FMNMX") {
    VecDst();
    VecSrc(D.S0);
    int Src1UR = Sub & 1;
    int Src2UR = (Sub >> 5) & 1;
    int Is3 = (Sub >> 4) & 1;
    if (Src1UR)
      AddU(D.S1);
    else
      VecSrc(D.S1);
    if (Is3) {
      if (Src2UR)
        AddU(D.S2);
      else
        VecSrc(D.S2);
    }
    Fixed(LAT_FP);
  } else if (N == "F2BF2") {
    VecDst();
    VecSrc(D.S0);
    VecSrc(D.S1);
    Fixed(LAT_FP);
  } else if (N == "BF2F") {
    VecDst();
    VecSrc(D.S0);
    Fixed(LAT_INT);
  } else if (N == "F2I" || N == "I2F") {
    VecDst();
    VecSrc(D.S0);
    Fixed(LAT_FP);
  } else if (N == "MUFU") {
    VecDst();
    VecSrc(D.S0);
    S.LatClass = LAT_VARIABLE;
    S.Occupancy = SFU_OCCUPANCY;
  } else if (N == "FSETP" || N == "FSETP.I") {
    AddPWrite(D.Dst & 7);
    if (N == "FSETP") {
      VecSrc(D.S0);
      if (Sub & 1)
        AddU(D.S1);
      else
        VecSrc(D.S1);
      int Ps = D.S2 & 7;
      if (Ps != PT)
        AddP(Ps);
    } else {
      VecSrc(D.S0);
    }
    Fixed(LAT_PRED);
  } else if (N == "ISETP" || N == "ISETP.I") {
    AddPWrite(D.Dst & 7);
    VecSrc(D.S0);
    if (N == "ISETP") {
      if (Sub & 1)
        AddU(D.S1);
      else
        VecSrc(D.S1);
      int Ps = D.S2 & 7;
      if (Ps != PT)
        AddP(Ps);
    }
    Fixed(LAT_PRED);
  } else if (N == "SEL") {
    VecDst();
    VecSrc(D.S0);
    if (Sub & 1)
      AddU(D.S1);
    else
      VecSrc(D.S1);
    int Ps = D.S2 & 7;
    if (Ps != PT)
      AddP(Ps);
    Fixed(LAT_INT);
  } else if (N == "IADD3" || N == "IMAD" || N == "IMNMX" || N == "SHF" ||
             N == "LOP3" || N == "PRMT") {
    VecDst();
    VecSrc(D.S0);
    int Src1UR = (N == "IMAD" || N == "IMNMX" || N == "SHF") && (Sub & 1);
    if (N == "IADD3") {
      VecSrc(D.S1);
      if (Sub & 1)
        AddU(D.S2);
      else
        VecSrc(D.S2);
    } else if (N == "IMAD") {
      if ((Sub >> 5) & 1)
        AddU(D.S1);
      else
        VecSrc(D.S1);
      if (Sub & 1)
        AddU(D.S2);
      else
        VecSrc(D.S2);
    } else if (N == "IMNMX") {
      if (Src1UR)
        AddU(D.S1);
      else
        VecSrc(D.S1);
    } else if (N == "SHF") {
      if (Src1UR)
        AddU(D.S1);
      else
        VecSrc(D.S1);
      if ((Sub >> 3) & 1)
        VecSrc(D.S2);
    } else if (N == "LOP3") {
      VecSrc(D.S1);
      VecSrc(D.S2);
    } else if (N == "PRMT") {
      VecSrc(D.S1);
      if (Sub & 1)
        AddU(D.S2);
      else
        VecSrc(D.S2);
    }
    Fixed(N == "IMAD" ? LAT_IMUL : LAT_INT);
  } else if (N == "IADD.I" || N == "IMUL.I" || N == "IMNMX.I" ||
             N == "SHF.I" || N == "LOP.I" || N == "PRMT.I" ||
             N == "BITOP") {
    VecDst();
    VecSrc(D.S0);
    Fixed(N == "IMUL.I" ? LAT_IMUL : LAT_INT);
  } else if (N == "MOV.I" || N == "MOV.HI" || N == "UR2R" || N == "S2R") {
    VecDst();
    if (N == "MOV.HI")
      VecSrc(D.S0);
    else if (N == "UR2R")
      AddU(D.S0);
    Fixed(LAT_INT);
  } else if (N == "SHFL") {
    VecDst();
    VecSrc(D.S0);
    if (!((Sub >> 2) & 1)) {
      int Reg = D.Imm16 & 0x7F;
      if (Reg != RZ)
        S.Reads.push_back(regRange(REG_V, Reg, Reg));
    }
    S.LatClass = LAT_VARIABLE;
    S.Occupancy = pipeOccupancy(LAT_VARIABLE);
  } else if (N == "UIADD3" || N == "UIMAD" || N == "ULOP3") {
    AddUWrite(D.Dst);
    AddU(D.S0);
    AddU(D.S1);
    AddU(D.S2);
    Fixed(N == "UIMAD" ? LAT_UIMAD : LAT_UDP);
  } else if (N == "UIADD.I" || N == "UIMUL.I" || N == "ULOP.I" ||
             N == "ULDC") {
    AddUWrite(D.Dst);
    AddU(D.S0);
    Fixed(N == "UIMUL.I" ? LAT_UIMAD : LAT_UDP);
  } else if (N == "UMOV.I") {
    AddUWrite(D.Dst);
    if (Sub & 1)
      AddU(D.Dst);
    Fixed(LAT_UDP);
  } else if (N == "S2UR") {
    AddUWrite(D.Dst);
    if ((D.Imm16 & 0x1F) == SR_AMASK)
      S.Reads.push_back(regRange(REG_AMASK, 0, 0));
    Fixed(LAT_UDP);
  } else if (N == "R2UR") {
    AddUWrite(D.Dst);
    VecSrc(D.S0);
    S.LatClass = LAT_PRED;
    S.Occupancy = pipeOccupancy(LAT_UDP);
  } else if (N == "UISETP" || N == "UISETP.I") {
    int UP = D.Dst & 7;
    if (UP != UPT)
      AddPWrite(UP, true);
    AddU(D.S0);
    if (N == "UISETP") {
      AddU(D.S1);
      int Ps = D.S2 & 7;
      if (Ps != UPT)
        AddP(Ps, true);
    }
    Fixed(LAT_UDP);
  } else if (N == "VOTEU") {
    AddUWrite(D.Dst);
    int Ps = D.Imm16 & 7;
    int UP = (D.Imm16 >> 4) & 7;
    if (Ps != PT)
      AddP(Ps);
    if (UP != UPT)
      AddPWrite(UP, true);
    Fixed(LAT_UDP);
  } else if (N == "UMSK") {
    int Mode = Sub & 3;
    S.Writes.push_back(regRange(REG_AMASK, 0, 0));
    S.Reads.push_back(regRange(REG_AMASK, 0, 0));
    if (Mode == 0) {
      AddUWrite(D.Dst);
      int Ps = D.Imm16 & 7;
      if (Ps != PT)
        AddP(Ps);
    }
    AddU(D.S0);
    Fixed(LAT_UDP);
  } else if (N == "BRA" || N == "CALL" || N == "RET" || N == "EXIT") {
    S.IsBranch = (N == "BRA" || N == "CALL" || N == "RET");
    S.IsTerminator = (N == "EXIT");
    if (N == "BRA" && ((Sub & 3) == 1 || (Sub & 3) == 2))
      S.Reads.push_back(regRange(REG_AMASK, 0, 0));
    if (N == "CALL")
      AddUWrite(D.Dst);
    else if (N == "RET")
      AddU(D.S0);
    S.LatClass = LAT_CTRL;
    S.Occupancy = 1;
  } else if (N == "LDG" || N == "LDG.UR") {
    int NRegs = sizeNregs(memSize(S));
    VecDst(NRegs);
    if (N == "LDG")
      VecSrc(D.S0);
    else {
      AddU(D.S0);
      VecSrc(D.S1);
    }
    S.IsMem = true;
    S.VecWidth = sizeVecWidth(memSize(S));
    S.LatClass = LAT_VARIABLE;
    S.Occupancy = pipeOccupancy(LAT_VARIABLE);
  } else if (N == "STG" || N == "STG.UR") {
    int NRegs = sizeNregs(memSize(S));
    VecSrc(D.Dst, NRegs);
    if (N == "STG")
      VecSrc(D.S0);
    else {
      AddU(D.S0);
      VecSrc(D.S1);
    }
    S.IsMem = true;
    S.VecWidth = sizeVecWidth(memSize(S));
    S.LatClass = LAT_VARIABLE;
    S.Occupancy = pipeOccupancy(LAT_VARIABLE);
  } else if (N == "ATOM") {
    VecDst();
    VecSrc(D.S0);
    VecSrc(D.S1);
    if (Sub & 1)
      AddU(D.S2);
    S.IsMem = true;
    S.LatClass = LAT_VARIABLE;
    S.Occupancy = pipeOccupancy(LAT_VARIABLE);
  } else if (N == "LDS" || N == "STS") {
    int NRegs = sizeNregs(memSize(S));
    if (N == "LDS")
      VecDst(NRegs);
    else
      VecSrc(D.Dst, NRegs);
    VecSrc(D.S0);
    S.IsMem = true;
    S.VecWidth = sizeVecWidth(memSize(S));
    S.LatClass = LAT_VARIABLE;
    S.Occupancy = pipeOccupancy(LAT_VARIABLE);
  } else if (N == "MEMBAR") {
    S.IsMem = true;
    S.IsBarrier = true;
    S.LatClass = LAT_VARIABLE;
    S.Occupancy = pipeOccupancy(LAT_VARIABLE);
  } else if (N == "UTMA") {
    AddU(D.S0);
    AddU(D.S1);
    AddU(D.S2);
    S.LatClass = LAT_ASYNC;
    S.Occupancy = pipeOccupancy(LAT_ASYNC);
  } else if (N == "UMMA") {
    S.LatClass = LAT_ASYNC;
    S.Occupancy = pipeOccupancy(LAT_ASYNC);
  } else if (N == "SYS_CTRL_OP") {
    int Sub4 = sysSub(S);
    if (Sub4 == SYS_LDTM32 || Sub4 == SYS_LDTM128) {
      int NRegs = sysVectorCount(S);
      VecDst(NRegs);
      if (Sub4 == SYS_LDTM32)
        VecSrc(D.S0);
      else
        AddU(D.S0);
      S.LatClass = LAT_VARIABLE;
      S.VecWidth = (NRegs == 4) ? 3 : 1;
    } else if (Sub4 == SYS_STTM32 || Sub4 == SYS_STTM128) {
      int NRegs = sysVectorCount(S);
      VecSrc(D.Dst, NRegs);
      if (Sub4 == SYS_STTM32)
        VecSrc(D.S0);
      else
        AddU(D.S0);
      S.LatClass = LAT_VARIABLE;
      S.VecWidth = (NRegs == 4) ? 3 : 1;
    } else if (Sub4 == SYS_BAR_SYNC || Sub4 == SYS_BAR_ARV) {
      S.IsBarrier = true;
      S.LatClass = LAT_ASYNC;
    } else if (Sub4 == SYS_MBAR_INIT) {
      S.LatClass = LAT_ASYNC;
    } else if (Sub4 == SYS_MBAR_ARRIVE) {
      S.IsBarrier = true;
      S.LatClass = LAT_ASYNC;
    } else if (Sub4 == SYS_MBAR_WAIT) {
      AddU(D.S0);
      S.IsBarrier = true;
      S.LatClass = LAT_ASYNC;
    } else if (Sub4 == SYS_SETMAXREG_DEC || Sub4 == SYS_SETMAXREG_INC) {
      S.IsBarrier = (Sub4 == SYS_SETMAXREG_INC);
      S.LatClass = LAT_CTRL;
    }
    S.Occupancy = (Sub4 == SYS_LDTM32 || Sub4 == SYS_LDTM128 ||
                   Sub4 == SYS_STTM32 || Sub4 == SYS_STTM128) ? 4 : 1;
    S.IsMem = (Sub4 == SYS_LDTM32 || Sub4 == SYS_LDTM128 ||
               Sub4 == SYS_STTM32 || Sub4 == SYS_STTM128);
  } else if (N == "NOP") {
    S.LatClass = LAT_NONE;
    S.Occupancy = 1;
  }

  if (D.PredId != PT) {
    bool U = guardIsUniform(S);
    S.Reads.push_back(regRange(U ? REG_UP : REG_P, D.PredId, D.PredId));
  }
  if (readsAmask(S)) {
    bool Have = false;
    for (const RegRange &R : S.Reads)
      if (R.Cls == REG_AMASK) { Have = true; break; }
    if (!Have)
      S.Reads.push_back(regRange(REG_AMASK, 0, 0));
  }
  return S;
}

std::vector<std::vector<int>>
llvm::KGPU::buildCFG(const std::vector<DecodedInst> &Insts) {
  int N = static_cast<int>(Insts.size());
  std::vector<std::vector<int>> Cfg(N);
  for (int I = 0; I < N; ++I) {
    SemInst S = analyzeInst(Insts[I]);
    bool CanSkip = Insts[I].PredId != PT || Insts[I].PredInv;
    if (S.Name == "EXIT" || S.Name == "RET") {
      if (CanSkip && I + 1 < N)
        Cfg[I].push_back(I + 1);
      continue;
    }
    if (S.IsBranch) {
      int Target = -1;
      if (S.Name == "BRA" || S.Name == "CALL") {
        int Delta = Insts[I].Imm24 & 0xFFFFFF;
        if (Delta & 0x800000)
          Delta |= ~0xFFFFFF;
        Target = I + Delta;
      }
      if (Target >= 0 && Target < N)
        Cfg[I].push_back(Target);
      bool MaskBra = S.Name == "BRA" && ((Insts[I].Sub & 3) == 1 ||
                                         (Insts[I].Sub & 3) == 2);
      if ((CanSkip || S.Name == "CALL" || MaskBra) && I + 1 < N) {
        if (std::find(Cfg[I].begin(), Cfg[I].end(), I + 1) == Cfg[I].end())
          Cfg[I].push_back(I + 1);
      }
      continue;
    }
    if (I + 1 < N)
      Cfg[I].push_back(I + 1);
  }
  return Cfg;
}

static std::set<int> labelTargets(const std::vector<DecodedInst> &Insts) {
  std::set<int> Targets;
  int N = static_cast<int>(Insts.size());
  for (int I = 0; I < N; ++I) {
    SemInst S = analyzeInst(Insts[I]);
    if ((S.Name == "BRA" || S.Name == "CALL") && S.IsBranch) {
      int Delta = Insts[I].Imm24 & 0xFFFFFF;
      if (Delta & 0x800000)
        Delta |= ~0xFFFFFF;
      int Target = I + Delta;
      if (Target >= 0 && Target < N)
        Targets.insert(Target);
    }
  }
  return Targets;
}

static std::optional<int> srcSlot(const DecodedInst &D, const SemInst &S,
                                  int Slot) {
  if (S.Name == "LOP3" || S.Name == "ULOP3")
    return std::nullopt;
  static const std::set<std::string> NonVec = {
      "UIADD3", "UIMAD", "ULOP3", "UISETP", "UTMA", "UMMA",
      "LDG.UR", "STG.UR", "ATOM"};
  if (NonVec.count(S.Name))
    return std::nullopt;
  if (D.Fmt != InstFormat::R || S.IsMem || S.IsBarrier)
    return std::nullopt;
  int Field = (Slot == 0) ? D.S0 : D.S1;
  if (Field == RZ)
    return std::nullopt;
  if (Slot == 1) {
    if (S.Name == "FFMA" || S.Name == "IMAD") {
      if ((D.Sub >> 5) & 1)
        return std::nullopt;
    } else if (S.Name == "FMUL" || S.Name == "FMNMX" ||
               S.Name == "FSETP" || S.Name == "IMNMX" ||
               S.Name == "SHF" || S.Name == "ISETP" || S.Name == "SEL") {
      if (D.Sub & 1)
        return std::nullopt;
    }
  }
  return Field;
}

int llvm::KGPU::annotateReuse(std::vector<DecodedInst> &Insts) {
  int Count = 0;
  int N = static_cast<int>(Insts.size());
  std::set<int> Targets = labelTargets(Insts);
  for (int I = 0; I + 1 < N; ++I) {
    DecodedInst &Cur = Insts[I];
    DecodedInst &Nxt = Insts[I + 1];
    SemInst SC = analyzeInst(Cur);
    SemInst SN = analyzeInst(Nxt);
    if (Targets.count(I + 1))
      continue;
    if (SC.Name == "LOP3" || SC.Name == "ULOP3" || SN.Name == "LOP3" ||
        SN.Name == "ULOP3")
      continue;
    if (Cur.Yield || SC.IsTerminator)
      continue;
    if (SC.Name == "BRA" || SC.Name == "CALL" || SC.Name == "RET" ||
        SN.Name == "BRA" || SN.Name == "CALL" || SN.Name == "RET")
      continue;
    if (SC.IsBranch || SC.IsBarrier || SN.IsBarrier)
      continue;
    for (int Slot = 0; Slot < 2; ++Slot) {
      auto A = srcSlot(Cur, SC, Slot);
      auto B = srcSlot(Nxt, SN, Slot);
      if (!A || !B || *A != *B)
        continue;
      bool Written = false;
      for (const RegRange &R : SC.Writes)
        if (R.Cls == REG_V && R.Lo <= *A && *A <= R.Hi)
          Written = true;
      if (Written)
        continue;
      if (!(Cur.Reuse & (1 << Slot))) {
        Cur.Reuse |= (1 << Slot);
        ++Count;
      }
    }
  }
  return Count;
}

bool llvm::KGPU::scheduleControls(std::vector<DecodedInst> &Insts,
                                  ScheduleStats &Stats, std::string &Err) {
  Err.clear();
  Stats = ScheduleStats();
  int N = static_cast<int>(Insts.size());
  if (!N)
    return true;
  std::vector<bool> Manual(N, false);
  for (int I = 0; I < N; ++I) {
    Manual[I] = Insts[I].HasControl;
    if (!Manual[I]) {
      Insts[I].Stall = 1;
      Insts[I].WaitMask = 0;
      Insts[I].WrSB = NO_SB;
      Insts[I].RdSB = NO_SB;
    }
  }
  std::vector<SemInst> Sem(N);
  for (int I = 0; I < N; ++I)
    Sem[I] = analyzeInst(Insts[I]);
  std::vector<std::vector<int>> Cfg = buildCFG(Insts);
  std::vector<Constraint> Constraints = buildConstraints(Sem, Insts, Cfg);
  uint64_t Rounds = 0;
  if (!relaxStalls(Sem, Insts, Constraints, Manual, Cfg, Rounds, Err))
    return false;
  if (!assignScoreboards(Sem, Insts, Cfg, Manual, Err))
    return false;
  Stats.Instructions = N;
  Stats.Constraints = Constraints.size();
  Stats.RelaxedRounds = Rounds;
  for (int I = 0; I < N; ++I) {
    Stats.StallSum += std::max(1, int(Insts[I].Stall));
    Stats.MaxStall = std::max<uint64_t>(Stats.MaxStall,
                                        std::max(1, int(Insts[I].Stall)));
  }
  return true;
}

namespace {

bool failVer(std::string &Err, const std::string &Msg) {
  if (Err.empty())
    Err = Msg;
  return false;
}

int sextValue(int Value, int Bits) {
  int Shift = 32 - Bits;
  return (Value << Shift) >> Shift;
}

bool checkResourceAndStructure(const std::vector<SemInst> &Sem,
                               const std::vector<DecodedInst> &Insts,
                               const std::vector<std::vector<int>> &Cfg,
                               std::string &Err) {
  int N = static_cast<int>(Insts.size());
  for (int I = 0; I < N; ++I) {
    const SemInst &S = Sem[I];
    const DecodedInst &D = Insts[I];
    if (D.PredId != PT && D.PredId > 7)
      return failVer(Err, "invalid predicate guard id");
    if (D.WrSB == 6 || D.RdSB == 6)
      return failVer(Err, "scoreboard 6 is reserved");
    if (D.Dst == RZ && D.WrSB != NO_SB)
      return failVer(Err, "RZ destination must not bind a write scoreboard");
    if (D.Stall == 0)
      return failVer(Err, "Stall=0 is not encodable");
    for (const RegRange &R : S.Reads)
      if (R.Cls == REG_V && (R.Lo < 0 || R.Hi >= RZ))
        return failVer(Err, "vector source tuple crosses RZ");
    for (const RegRange &R : S.Writes)
      if (R.Cls == REG_V && (R.Lo < 0 || R.Hi >= RZ))
        return failVer(Err, "vector destination tuple crosses RZ");
    if (S.Name == "RET" && (D.S0 & 0x1F) == URZ)
      return failVer(Err, "RET without a resolved link register");
    if (S.Name == "BRA" || S.Name == "CALL") {
      int Delta = sextValue(D.Imm24 & 0xFFFFFF, 24);
      int Target = I + Delta;
      if (Target < 0 || Target >= N)
        return failVer(Err, "branch/call target leaves the image");
    }
    if (S.Name == "UMMA") {
      int RowA = D.Imm24 & 0x7FF;
      int RowB = (D.Imm24 >> 11) & 0x7FF;
      if (RowA > 2047 || RowB > 2047)
        return failVer(Err, "UMMA row tuple out of bounds");
    }
  }
  // Every reachable instruction must have a terminating path to EXIT or RET.
  if (N) {
    std::vector<bool> Reach(N, false);
    std::deque<int> Q;
    Reach[0] = true;
    Q.push_back(0);
    while (!Q.empty()) {
      int U = Q.front();
      Q.pop_front();
      for (int V : Cfg[U])
        if (!Reach[V]) {
          Reach[V] = true;
          Q.push_back(V);
        }
    }
    std::vector<std::vector<int>> Rev(N);
    for (int U = 0; U < N; ++U)
      for (int V : Cfg[U])
        Rev[V].push_back(U);
    std::vector<bool> CanTerm(N, false);
    for (int I = 0; I < N; ++I) {
      if (Sem[I].Name == "EXIT" || Sem[I].Name == "RET") {
        CanTerm[I] = true;
        Q.push_back(I);
      }
    }
    while (!Q.empty()) {
      int U = Q.front();
      Q.pop_front();
      for (int V : Rev[U])
        if (!CanTerm[V]) {
          CanTerm[V] = true;
          Q.push_back(V);
        }
    }
    for (int I = 0; I < N; ++I)
      if (Reach[I] && !CanTerm[I])
        return failVer(Err, "reachable path has no terminating EXIT/RET");
  }
  return true;
}

bool shortestDistances(const std::vector<std::vector<int>> &Cfg,
                       const std::vector<int> &Stall, int Src,
                       std::vector<int> &Dist, bool PositiveCycle) {
  int N = static_cast<int>(Cfg.size());
  const int INF = 1 << 28;
  Dist.assign(N, INF);
  if (!PositiveCycle) {
    Dist[Src] = 0;
    for (int Iter = 0; Iter < N; ++Iter) {
      bool Changed = false;
      for (int U = 0; U < N; ++U) {
        if (Dist[U] >= INF)
          continue;
        for (int V : Cfg[U]) {
          int Cand = Dist[U] + std::max(1, Stall[U]);
          if (Cand < Dist[V]) {
            Dist[V] = Cand;
            Changed = true;
          }
        }
      }
      if (!Changed)
        break;
    }
    return true;
  }
  // Positive cycle through Src: begin from its successors.
  for (int V : Cfg[Src]) {
    int Cand = std::max(1, Stall[Src]);
    if (Cand < Dist[V])
      Dist[V] = Cand;
  }
  for (int Iter = 0; Iter < N; ++Iter) {
    bool Changed = false;
    for (int U = 0; U < N; ++U) {
      if (Dist[U] >= INF)
        continue;
      for (int V : Cfg[U]) {
        int Cand = Dist[U] + std::max(1, Stall[U]);
        if (Cand < Dist[V]) {
          Dist[V] = Cand;
          Changed = true;
        }
      }
    }
    if (!Changed)
      break;
  }
  return true;
}

bool verifyConstraintsIndependent(const std::vector<SemInst> &Sem,
                                  const std::vector<DecodedInst> &Insts,
                                  const std::vector<std::vector<int>> &Cfg,
                                  std::string &Err) {
  int N = static_cast<int>(Insts.size());
  std::vector<int> Stall(N);
  for (int I = 0; I < N; ++I) {
    Stall[I] = std::max(1, int(Insts[I].Stall));
    int Occ = occupancyOf(Sem[I]);
    if (Stall[I] < Occ)
      return failVer(Err, "Stall below pipe occupancy");
  }
  std::vector<std::string> Reads, Writes, R2, W2;
  std::vector<int> Dist;
  for (int I = 0; I < N; ++I) {
    regKeys(Sem[I], Reads, Writes);
    int Latency = fixedLatency(Sem[I]);
    if (!Writes.empty() && Latency > 0) {
      shortestDistances(Cfg, Stall, I, Dist, false);
      for (int J = 0; J < N; ++J) {
        if (J != I && Dist[J] >= (1 << 27))
          continue;
        regKeys(Sem[J], R2, W2);
        if (!hasIntersection(Writes, R2) && !hasIntersection(Writes, W2))
          continue;
        int Gap = 0;
        if (J == I) {
          std::vector<int> Cycle;
          shortestDistances(Cfg, Stall, I, Cycle, true);
          if (Cycle[I] >= (1 << 27))
            continue;
          Gap = Cycle[I];
        } else {
          Gap = Dist[J];
        }
        if (Gap < Latency)
          return failVer(Err, "fixed-latency RAW/WAW separation violated");
      }
    }
    int Need = std::max(occupancyOf(Sem[I]), sourceReadSlots(Sem[I]));
    if (!Reads.empty() && Need > 1) {
      shortestDistances(Cfg, Stall, I, Dist, false);
      for (int J = 0; J < N; ++J) {
        if (J == I || Dist[J] >= (1 << 27))
          continue;
        regKeys(Sem[J], R2, W2);
        if (hasIntersection(Reads, W2) && Dist[J] < Need)
          return failVer(Err, "WAR source-read window violated");
      }
    }
  }
  return true;
}

bool verifyScoreboards(const std::vector<SemInst> &Sem,
                       const std::vector<DecodedInst> &Insts,
                       const std::vector<std::vector<int>> &Cfg,
                       std::string &Err) {
  int N = static_cast<int>(Insts.size());
  if (!N)
    return true;
  std::vector<Pend> Entries(N);
  std::vector<bool> Has(N, false);
  std::deque<int> Work;
  std::vector<bool> Queued(N, false);
  Has[0] = true;
  Work.push_back(0);
  Queued[0] = true;
  uint64_t Steps = 0;
  uint64_t Limit = 64 * static_cast<uint64_t>(std::max(N, 1));
  std::vector<std::string> Reads, Writes;
  while (!Work.empty()) {
    if (++Steps > Limit)
      return failVer(Err, "verifier scoreboard dataflow did not converge");
    int Idx = Work.front();
    Work.pop_front();
    Queued[Idx] = false;
    Pend Cur = Has[Idx] ? Entries[Idx] : Pend();
    const SemInst &S = Sem[Idx];
    const DecodedInst &D = Insts[Idx];
    regKeys(S, Reads, Writes);
    int Live = 0;
    std::set<std::string> Touched(Reads.begin(), Reads.end());
    Touched.insert(Writes.begin(), Writes.end());
    for (const std::string &R : Touched) {
      auto It = Cur.Pand.find(R);
      if (It != Cur.Pand.end())
        Live |= It->second;
    }
    for (const std::string &W : Writes) {
      auto It = Cur.PRd.find(W);
      if (It != Cur.PRd.end())
        Live |= It->second;
    }
    if (S.IsMem || S.Name == "UTMA" || S.Name == "UMMA" ||
        S.Name == "MEMBAR") {
      auto It = Cur.Pand.find(FENCE_KEY);
      if (It != Cur.Pand.end())
        Live |= It->second;
    }
    if (S.Name == "EXIT" || S.Name == "RET" || S.IsBarrier) {
      for (const auto &KV : Cur.Pand)
        Live |= KV.second;
      for (const auto &KV : Cur.PRd)
        Live |= KV.second;
      Live |= Cur.Outstanding;
    }
    Live &= SB_MASK;
    int Missing = Live & ~D.WaitMask & SB_MASK;
    if (Missing)
      return failVer(Err, "WaitMask leaves a live scoreboard in flight");
    int Wait = int(D.WaitMask) & SB_MASK;
    clearLive(Cur.Pand, Wait);
    clearLive(Cur.PRd, Wait);
    Cur.Outstanding &= ~Wait & SB_MASK;
    std::set<int> InUse;
    for (const auto &KV : Cur.Pand)
      for (int B = 0; B < NUM_SB; ++B)
        if (KV.second & (1 << B))
          InUse.insert(B);
    if (writesScoreboard(S) && D.Dst != RZ) {
      if (D.WrSB >= NUM_SB)
        return failVer(Err, "variable-latency writer has no valid WrSB");
      if (InUse.count(D.WrSB))
        return failVer(Err, "WrSB collides with another in-flight result");
      int Bit = 1 << D.WrSB;
      if (S.Name == "MEMBAR")
        Cur.Pand[FENCE_KEY] |= Bit;
      else
        for (const std::string &W : Writes)
          Cur.Pand[W] |= Bit;
      Cur.Outstanding |= Bit;
    } else if (D.WrSB != NO_SB && D.Dst != RZ) {
      return failVer(Err, "non-writer binds a WrSB");
    }
    if (readsScoreboard(S)) {
      if (D.RdSB >= NUM_SB)
        return failVer(Err, "variable-latency reader has no valid RdSB");
      int Bit = 1 << D.RdSB;
      for (const std::string &R : Reads)
        if (!R.empty() && R[0] == 'v')
          Cur.PRd[R] |= Bit;
    } else if (D.RdSB != NO_SB) {
      return failVer(Err, "non-reader binds a RdSB");
    }
    for (int Succ : Cfg[Idx]) {
      if (!Has[Succ]) {
        Entries[Succ] = Cur;
        Has[Succ] = true;
        if (!Queued[Succ]) {
          Work.push_back(Succ);
          Queued[Succ] = true;
        }
      } else if (Entries[Succ].merge(Cur)) {
        if (!Queued[Succ]) {
          Work.push_back(Succ);
          Queued[Succ] = true;
        }
      }
    }
  }
  return true;
}

} // namespace

bool llvm::KGPU::verifyImage(ArrayRef<uint64_t> Words, std::string &Err) {
  Err.clear();
  if (Words.empty())
    return failVer(Err, "empty raw image");
  int N = static_cast<int>(Words.size());
  std::vector<DecodedInst> Insts(N);
  for (int I = 0; I < N; ++I) {
    std::string DErr;
    if (!decodeWord(Words[I], Insts[I], DErr))
      return failVer(Err, "word " + std::to_string(I) + ": " + DErr);
  }
  std::vector<SemInst> Sem(N);
  for (int I = 0; I < N; ++I)
    Sem[I] = analyzeInst(Insts[I]);
  std::vector<std::vector<int>> Cfg = buildCFG(Insts);
  if (!checkResourceAndStructure(Sem, Insts, Cfg, Err))
    return false;
  if (!verifyConstraintsIndependent(Sem, Insts, Cfg, Err))
    return false;
  if (!verifyScoreboards(Sem, Insts, Cfg, Err))
    return false;
  return true;
}

bool llvm::KGPU::verifyImage(ArrayRef<uint8_t> Bytes, std::string &Err) {
  Err.clear();
  if (Bytes.empty())
    return failVer(Err, "empty raw image");
  if (Bytes.size() % 8 != 0)
    return failVer(Err, "raw image size is not a multiple of 8");
  std::vector<uint64_t> Words(Bytes.size() / 8, 0);
  for (size_t I = 0; I < Words.size(); ++I) {
    for (unsigned J = 0; J < 8; ++J)
      Words[I] |= uint64_t(Bytes[I * 8 + J]) << (8 * J);
  }
  return verifyImage(ArrayRef<uint64_t>(Words), Err);
}

bool llvm::KGPU::replayEnumeratedPaths(ArrayRef<uint64_t> Words,
                                       uint64_t MaxPaths, std::string &Err) {
  Err.clear();
  if (Words.empty())
    return failVer(Err, "empty raw image");
  int N = static_cast<int>(Words.size());
  std::vector<DecodedInst> Insts(N);
  for (int I = 0; I < N; ++I) {
    std::string DErr;
    if (!decodeWord(Words[I], Insts[I], DErr))
      return failVer(Err, "word " + std::to_string(I) + ": " + DErr);
  }
  std::vector<SemInst> Sem(N);
  for (int I = 0; I < N; ++I)
    Sem[I] = analyzeInst(Insts[I]);
  std::vector<int> Stall(N);
  for (int I = 0; I < N; ++I)
    Stall[I] = std::max(1, int(Insts[I].Stall));
  for (int I = 0; I < N; ++I) {
    if (Stall[I] < occupancyOf(Sem[I]))
      return failVer(Err, "Stall below pipe occupancy");
    if (Insts[I].PredId != PT && Insts[I].PredId > 7)
      return failVer(Err, "invalid predicate guard id");
    if (Insts[I].WrSB == 6 || Insts[I].RdSB == 6)
      return failVer(Err, "scoreboard 6 is reserved");
    if (Insts[I].Dst == RZ && Insts[I].WrSB != NO_SB)
      return failVer(Err, "RZ destination must not bind a write scoreboard");
    for (const RegRange &R : Sem[I].Reads)
      if (R.Cls == REG_V && R.Hi >= RZ)
        return failVer(Err, "vector source tuple crosses RZ");
    for (const RegRange &R : Sem[I].Writes)
      if (R.Cls == REG_V && R.Hi >= RZ)
        return failVer(Err, "vector destination tuple crosses RZ");
  }
  std::vector<std::vector<int>> Cfg = buildCFG(Insts);
  for (int I = 0; I < N; ++I) {
    if (Sem[I].Name == "BRA" || Sem[I].Name == "CALL") {
      int Delta = sextValue(Insts[I].Imm24 & 0xFFFFFF, 24);
      int Target = I + Delta;
      if (Target < 0 || Target >= N)
        return failVer(Err, "branch/call target leaves the image");
    }
    if (Sem[I].Name == "RET" && (Insts[I].S0 & 0x1F) == URZ)
      return failVer(Err, "RET without a resolved link register");
  }
  uint64_t Paths = 0;
  std::vector<int> Path;
  std::vector<bool> InPath(N, false);
  std::vector<std::string> R1, W1, R2, W2;
  auto checkPair = [&](int AIdx, int BIdx, int Gap) -> bool {
    regKeys(Sem[AIdx], R1, W1);
    regKeys(Sem[BIdx], R2, W2);
    int Lat = fixedLatency(Sem[AIdx]);
    if (!W1.empty() && Lat > 0 &&
        (hasIntersection(W1, R2) || hasIntersection(W1, W2)) &&
        Gap < Lat)
      return failVer(Err, "CFG replay: fixed-latency gap too small");
    int Need = std::max(occupancyOf(Sem[AIdx]), sourceReadSlots(Sem[AIdx]));
    if (!R1.empty() && Need > 1 && AIdx != BIdx &&
        hasIntersection(R1, W2) && Gap < Need)
      return failVer(Err, "CFG replay: WAR gap too small");
    return true;
  };
  std::function<bool(int)> Dfs = [&](int U) -> bool {
    if (Paths >= MaxPaths)
      return true;
    Path.push_back(U);
    InPath[U] = true;
    // Check the linear path constraints (all earlier producers to current node).
    int Gap = 0;
    for (int Pos = static_cast<int>(Path.size()) - 2; Pos >= 0; --Pos) {
      Gap += std::max(1, Stall[Path[Pos]]);
      if (!checkPair(Path[Pos], U, Gap))
        return false;
    }
    bool AnyEdge = false;
    for (int V : Cfg[U]) {
      AnyEdge = true;
      if (InPath[V]) {
        // Close a simple cycle back to V: accumulate stalls to V.
        int CycleGap = 0;
        auto It = std::find(Path.begin(), Path.end(), V);
        for (auto P = It; P != Path.end(); ++P)
          CycleGap += std::max(1, Stall[*P]);
        for (auto P = It; P != Path.end(); ++P) {
          if (!checkPair(*P, V, CycleGap))
            return false;
          CycleGap -= std::max(1, Stall[*P]);
        }
        ++Paths;
        continue;
      }
      if (!Dfs(V))
        return false;
    }
    if (!AnyEdge)
      ++Paths;
    InPath[U] = false;
    Path.pop_back();
    return true;
  };
  if (!Dfs(0))
    return false;
  if (Paths == 0)
    return failVer(Err, "CFG has no reachable terminating path");
  return true;
}

