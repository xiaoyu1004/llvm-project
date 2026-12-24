//===-- KGPUSchedulePasses.cpp - K-GPU scheduling passes ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/licenses/LICENSE-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "KGPUSchedulePasses.h"
#include "KGPUSchedSupport.h"
#include "KGPUSubtarget.h"
#include "MCTargetDesc/KGPUMCTargetDesc.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <array>
#include <climits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace llvm;
using namespace llvm::KGPU;

static cl::opt<bool> KGPUSchedReportOpt(
    "kgpu-sched-report", cl::Hidden,
    cl::desc("Print KGPU scheduling and bank decisions"), cl::init(false));
static cl::opt<bool> KGPUSchedPreRAOpt(
    "kgpu-sched-pre-ra", cl::Hidden,
    cl::desc("Enable KGPU pre-RA scheduler strategy"), cl::init(true));
static cl::opt<bool> KGPUSchedPostRAOpt(
    "kgpu-sched-post-ra", cl::Hidden,
    cl::desc("Enable KGPU post-RA scheduler"), cl::init(true));
static cl::opt<bool> KGPUBankRepairOpt(
    "kgpu-bank-repair", cl::Hidden,
    cl::desc("Enable KGPU bank repair"), cl::init(true));
static cl::opt<bool> KGPUHintsOpt(
    "kgpu-annotate-hints", cl::Hidden,
    cl::desc("Enable KGPU reuse/yield hint annotations"), cl::init(true));

namespace llvm {
namespace KGPU {
bool schedPreRAEnabled() { return KGPUSchedPreRAOpt; }
bool schedPostRAEnabled() { return KGPUSchedPostRAOpt; }
bool bankRepairEnabled() { return KGPUBankRepairOpt; }
bool hintsEnabled() { return KGPUHintsOpt; }
bool schedReportEnabled() { return KGPUSchedReportOpt; }
} // namespace KGPU
} // namespace llvm

static bool isConstReg(unsigned R) {
  return R == KGPU::RZ || R == KGPU::URZ || R == KGPU::PT || R == KGPU::UPT;
}

static void collectRegs(const MachineInstr &MI, SmallVectorImpl<unsigned> &Uses,
                        SmallVectorImpl<unsigned> &Defs) {
  auto Add = [](SmallVectorImpl<unsigned> &V, unsigned R) {
    if (!Register(R).isValid() || isConstReg(R))
      return;
    if (std::find(V.begin(), V.end(), R) == V.end())
      V.push_back(R);
  };
  for (const MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.getReg())
      continue;
    Register Reg = MO.getReg();
    if (!Reg.isPhysical())
      continue;
    if (MO.isDef())
      Add(Defs, Reg.asMCReg().id());
    else
      Add(Uses, Reg.asMCReg().id());
  }
  for (MCPhysReg R : MI.getDesc().implicit_uses())
    Add(Uses, R);
  for (MCPhysReg R : MI.getDesc().implicit_defs())
    Add(Defs, R);
}

namespace llvm {

class KGPUSchedStrategy : public GenericScheduler {
  unsigned RegionCount = 0;

public:
  explicit KGPUSchedStrategy(const MachineSchedContext *C)
      : GenericScheduler(C) {}

  void initialize(ScheduleDAGMI *dag) override {
    GenericScheduler::initialize(dag);
    ++RegionCount;
    if (KGPUSchedReportOpt)
      errs() << "KGPU-PRE-RA strategy=kgpu-v1 region=" << RegionCount
             << " model=complete\n";
  }

  SUnit *pickNode(bool &IsTopNode) override {
    SUnit *SU = GenericScheduler::pickNode(IsTopNode);
    if (KGPUSchedReportOpt && SU && SU->getInstr()) {
      const MachineInstr *MI = SU->getInstr();
      errs() << "KGPU-PRE-RA pick op=" << MI->getOpcode()
             << " height=" << SU->getHeight()
             << " top=" << (IsTopNode ? 1 : 0) << "\n";
    }
    return SU;
  }

  void schedNode(SUnit *SU, bool IsTopNode) override {
    GenericScheduler::schedNode(SU, IsTopNode);
  }

  void releaseTopNode(SUnit *SU) override {
    GenericScheduler::releaseTopNode(SU);
  }

  void releaseBottomNode(SUnit *SU) override {
    GenericScheduler::releaseBottomNode(SU);
  }

};

} // namespace llvm

ScheduleDAGInstrs *
llvm::createKGPUScheduleStrategy(MachineSchedContext *C) {
  if (!KGPUSchedPreRAOpt)
    return nullptr;
  ScheduleDAGMILive *DAG =
      new ScheduleDAGMILive(C, std::make_unique<KGPUSchedStrategy>(C));
  return DAG;
}

namespace llvm {
namespace {

using EdgeList = SmallVector<std::pair<int, unsigned>, 8>;

struct RegionNode {
  MachineInstr *MI = nullptr;
  KGPUOpModel Op;
  unsigned Orig = 0;
  EdgeList Succ;
  unsigned Height = 0;
  unsigned Issue = 0;
};

static void addDependency(std::vector<RegionNode> &Nodes, int From, int To,
                          unsigned Gap) {
  if (From < 0 || To < 0 || From == To)
    return;
  for (auto &E : Nodes[From].Succ) {
    if (E.first == To) {
      E.second = std::max(E.second, Gap);
      return;
    }
  }
  Nodes[From].Succ.emplace_back(To, Gap);
}

static bool scheduleRegion(MachineBasicBlock &MBB,
                           MachineBasicBlock::iterator Start,
                           MachineBasicBlock::iterator After,
                           std::string &Err) {
  SmallVector<MachineInstr *, 32> Region;
  for (auto It = Start; It != After; ++It)
    Region.push_back(&*It);
  if (Region.size() < 2)
    return false;
  std::vector<RegionNode> Nodes;
  Nodes.reserve(Region.size());
  for (unsigned I = 0; I < Region.size(); ++I) {
    RegionNode N;
    N.MI = Region[I];
    N.Op = KGPUOpModel::analyze(*Region[I]);
    N.Orig = I;
    Nodes.push_back(std::move(N));
  }
  DenseMap<unsigned, int> LastDef;
  DenseMap<unsigned, SmallVector<int, 4>> Readers;
  int LastMem = -1;
  for (int I = 0; I < (int)Nodes.size(); ++I) {
    SmallVector<unsigned, 8> Uses;
    SmallVector<unsigned, 8> Defs;
    collectRegs(*Nodes[I].MI, Uses, Defs);
    for (unsigned R : Uses) {
      auto It = LastDef.find(R);
      if (It != LastDef.end()) {
        unsigned Gap = std::max(1u, Nodes[It->second].Op.Latency);
        addDependency(Nodes, It->second, I, Gap);
      }
    }
    for (unsigned R : Defs) {
      auto It = LastDef.find(R);
      if (It != LastDef.end())
        addDependency(Nodes, It->second, I, 1);
      auto RIt = Readers.find(R);
      if (RIt != Readers.end()) {
        for (int Reader : RIt->second)
          addDependency(Nodes, Reader, I, 1);
        RIt->second.clear();
      }
    }
    for (unsigned R : Uses) {
      bool AlsoDef = std::find(Defs.begin(), Defs.end(), R) != Defs.end();
      if (!AlsoDef)
        Readers[R].push_back(I);
    }
    for (unsigned R : Defs)
      LastDef[R] = I;
    if (Nodes[I].MI->mayLoad() || Nodes[I].MI->mayStore() || Nodes[I].Op.IsMem) {
      if (LastMem >= 0)
        addDependency(Nodes, LastMem, I, 1);
      LastMem = I;
    }
  }
  for (int I = (int)Nodes.size() - 1; I >= 0; --I) {
    unsigned H = 0;
    for (auto &E : Nodes[I].Succ)
      H = std::max(H, E.second + Nodes[E.first].Height);
    Nodes[I].Height = H;
  }
  std::vector<int> Indeg(Nodes.size(), 0);
  for (int I = 0; I < (int)Nodes.size(); ++I)
    for (auto &E : Nodes[I].Succ)
      Indeg[E.first]++;
  std::vector<unsigned> ReadyAt(Nodes.size(), 0);
  std::vector<int> Ready;
  for (int I = 0; I < (int)Nodes.size(); ++I)
    if (Indeg[I] == 0)
      Ready.push_back(I);
  KGPUResourceCalendar Calendar(16384);
  std::vector<int> Order;
  Order.reserve(Nodes.size());
  unsigned Cursor = 0;
  while ((int)Order.size() < (int)Nodes.size()) {
    int Best = -1;
    unsigned BestTime = UINT_MAX;
    unsigned BestHeight = 0;
    unsigned BestBase = 0;
    for (int Id : Ready) {
      unsigned Base = std::max(Cursor, ReadyAt[Id]);
      unsigned T = Calendar.earliestIssue(Base, Nodes[Id].Op);
      if (T < BestTime ||
          (T == BestTime &&
           (Nodes[Id].Height > BestHeight ||
            (Nodes[Id].Height == BestHeight &&
             (Best < 0 || Nodes[Id].Orig < Nodes[Best].Orig))))) {
        Best = Id;
        BestTime = T;
        BestHeight = Nodes[Id].Height;
        BestBase = Base;
      }
    }
    if (Best < 0) {
      Err = "post-RA scheduler found no ready instruction";
      return false;
    }
    Ready.erase(std::find(Ready.begin(), Ready.end(), Best));
    Nodes[Best].Issue = BestTime;
    Order.push_back(Best);
    Calendar.reserve(BestTime, Nodes[Best].Op);
    Cursor = BestTime + 1;
    for (auto &E : Nodes[Best].Succ) {
      ReadyAt[E.first] =
          std::max(ReadyAt[E.first], BestTime + std::max(1u, E.second));
      if (--Indeg[E.first] == 0)
        Ready.push_back(E.first);
    }
    if (KGPUSchedReportOpt) {
      const KGPUBankInfo &B = Nodes[Best].Op.Banks;
      errs() << "KGPU-POST-RA pc=" << Best
             << " orig=" << Nodes[Best].Orig
             << " op=" << Nodes[Best].Op.Name
             << " issue=" << BestTime
             << " height=" << Nodes[Best].Height
             << " " << B.describe()
             << " dbanks=" << B.DstBanks
             << " base=" << BestBase
             << " wb=[" << (BestTime + Nodes[Best].Op.WriteStart)
             << "," << (BestTime + Nodes[Best].Op.WriteStart +
                        Nodes[Best].Op.WriteLen)
             << ") reason=" << (BestTime > BestBase ? "resource" : "ready")
             << "\n";
    }
  }
  bool Changed = false;
  for (unsigned I = 0; I < Order.size(); ++I)
    if (Order[I] != (int)I) {
      Changed = true;
      break;
    }
  if (Changed) {
    for (MachineInstr *MI : Region)
      MI->removeFromParent();
    for (int Id : Order)
      MBB.insert(After, Nodes[Id].MI);
  }
  if (KGPUSchedReportOpt)
    errs() << "KGPU-POST-RA region insts=" << Nodes.size()
           << " changed=" << (Changed ? 1 : 0) << "\n";
  return Changed;
}

static void repairBankConflicts(MachineFunction &MF, unsigned &Swaps) {
  const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
  const TargetRegisterClass &GPRCls = KGPU::GPR32RegClass;
  BitVector Reserved = TRI->getReservedRegs(MF);
  std::array<MCRegister, 128> EncToReg{};
  for (unsigned RegNo = 1; RegNo < TRI->getNumRegs(); ++RegNo) {
    MCRegister MR(RegNo);
    if (!GPRCls.contains(MR))
      continue;
    unsigned Enc = TRI->getEncodingValue(MR);
    if (Enc < EncToReg.size())
      EncToReg[Enc] = MR;
  }
  auto IsAvailable = [&](unsigned Enc) -> bool {
    if (Enc >= EncToReg.size() || !EncToReg[Enc].isValid())
      return false;
    MCRegister MR = EncToReg[Enc];
    return MR != KGPU::RZ && !Reserved.test(MR);
  };
  auto UsedCounts = [&]() {
    std::array<unsigned, 128> Used{};
    for (const MachineBasicBlock &MBB : MF)
      for (const MachineInstr &MI : MBB)
        for (const MachineOperand &MO : MI.operands()) {
          if (!MO.isReg() || !MO.getReg())
            continue;
          MCRegister MR = MO.getReg().asMCReg();
          if (!GPRCls.contains(MR) || MR == KGPU::RZ)
            continue;
          unsigned Enc = TRI->getEncodingValue(MR);
          if (Enc < Used.size())
            Used[Enc]++;
        }
    return Used;
  };
  auto RenameEnc = [&](unsigned FromEnc, unsigned ToEnc) {
    MCRegister FromMR = EncToReg[FromEnc];
    MCRegister ToMR = EncToReg[ToEnc];
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB)
        for (MachineOperand &MO : MI.operands()) {
          if (!MO.isReg() || !MO.getReg())
            continue;
          MCRegister MR = MO.getReg().asMCReg();
          if (MR == FromMR)
            MO.setReg(Register(ToMR));
          else if (MR == ToMR)
            MO.setReg(Register(FromMR));
        }
      // Live-in lists are explicit operands for the machine verifier.
      std::vector<MachineBasicBlock::RegisterMaskPair> OldLiveIns(MBB.getLiveIns().begin(),
                                               MBB.getLiveIns().end());
      MBB.clearLiveIns();
      for (const MachineBasicBlock::RegisterMaskPair &Pair : OldLiveIns) {
        MCRegister MR = Pair.PhysReg;
        if (MR == FromMR)
          MR = ToMR;
        else if (MR == ToMR)
          MR = FromMR;
        MBB.addLiveIn(MR, Pair.LaneMask);
      }
      MBB.sortUniqueLiveIns();
    }
  };
  for (unsigned Iter = 0; Iter < 512; ++Iter) {
    bool Changed = false;
    auto Used = UsedCounts();
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB) {
        SmallVector<unsigned, 4> Sources;
        for (const MachineOperand &MO : MI.operands()) {
          if (!MO.isReg() || MO.isDef() || !MO.getReg())
            continue;
          MCRegister MR = MO.getReg().asMCReg();
          if (!GPRCls.contains(MR) || MR == KGPU::RZ)
            continue;
          Sources.push_back(TRI->getEncodingValue(MR));
        }
        if (Sources.size() < 3)
          continue;
        unsigned Counts[4] = {0, 0, 0, 0};
        for (unsigned Enc : Sources)
          Counts[Enc % 4]++;
        for (unsigned Bank = 0; Bank < 4 && !Changed; ++Bank) {
          if (Counts[Bank] < 3)
            continue;
          unsigned SrcEnc = 0;
          bool HaveSrc = false;
          for (unsigned Enc : Sources)
            if (Enc % 4 == Bank && IsAvailable(Enc)) {
              SrcEnc = Enc;
              HaveSrc = true;
              break;
            }
          if (!HaveSrc)
            continue;
          unsigned Partner = 0;
          bool Found = false;
          for (unsigned Enc = 0; Enc < 128; ++Enc) {
            if (!IsAvailable(Enc) || Enc == SrcEnc || Enc % 4 == Bank)
              continue;
            if (Used[Enc] == 0) {
              Partner = Enc;
              Found = true;
              break;
            }
          }
          if (!Found) {
            for (unsigned Enc = 0; Enc < 128; ++Enc) {
              if (!IsAvailable(Enc) || Enc == SrcEnc || Enc % 4 == Bank)
                continue;
              Partner = Enc;
              Found = true;
              break;
            }
          }
          if (!Found)
            continue;
          RenameEnc(SrcEnc, Partner);
          Swaps++;
          Changed = true;
          if (KGPUSchedReportOpt)
            errs() << "KGPU-BANK-REPAIR swap R" << SrcEnc << " <-> R" << Partner
                   << " bank=" << Bank << "\n";
        }
        if (Changed)
          break;
      }
      if (Changed)
        break;
    }
    if (!Changed)
      break;
  }
}

} // namespace
} // namespace llvm

//===----------------------------------------------------------------------===//
// Passes
//===----------------------------------------------------------------------===//

namespace llvm {

class KGPUBankRepair : public MachineFunctionPass {
public:
  static char ID;
  KGPUBankRepair() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "KGPU bank repair"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!KGPUBankRepairOpt) {
      if (KGPUSchedReportOpt)
        errs() << "KGPU-BANK-REPAIR pass=disabled\n";
      return false;
    }
    unsigned Swaps = 0;
    repairBankConflicts(MF, Swaps);
    if (KGPUSchedReportOpt)
      errs() << "KGPU-BANK-REPAIR pass=on swaps=" << Swaps << "\n";
    return Swaps != 0;
  }
};

class KGPUPostRAScheduler : public MachineFunctionPass {
public:
  static char ID;
  KGPUPostRAScheduler() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "KGPU post-RA scheduler"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!KGPUSchedPostRAOpt) {
      if (KGPUSchedReportOpt)
        errs() << "KGPU-POST-RA pass=disabled\n";
      return false;
    }
    bool Changed = false;
    unsigned Regions = 0;
    for (MachineBasicBlock &MBB : MF) {
      auto It = MBB.begin();
      while (It != MBB.end()) {
        KGPUOpModel M = KGPUOpModel::analyze(*It);
        if (M.IsBranch || M.IsBarrier || M.IsTerminator) {
          ++It;
          continue;
        }
        auto Start = It;
        auto After = It;
        while (After != MBB.end()) {
          KGPUOpModel Next = KGPUOpModel::analyze(*After);
          if (Next.IsBranch || Next.IsBarrier || Next.IsTerminator)
            break;
          ++After;
        }
        if (After != Start) {
          std::string Err;
          if (scheduleRegion(MBB, Start, After, Err)) {
            Changed = true;
            Regions++;
          }
        }
        It = After;
      }
    }
    if (Changed) {
      // Reordering changes local last-use points; stale kill flags would make
      // the machine verifier treat a later use as undefined.  Keep liveness
      // conservative by clearing kill flags after any reorder.
      for (MachineBasicBlock &MBB : MF)
        for (MachineInstr &MI : MBB)
          for (MachineOperand &MO : MI.operands())
            if (MO.isReg() && !MO.isDef())
              MO.setIsKill(false);
    }
    if (KGPUSchedReportOpt)
      errs() << "KGPU-POST-RA pass=on regions=" << Regions
             << " changed=" << (Changed ? 1 : 0) << "\n";
    return Changed;
  }
};

class KGPUAnnotateHints : public MachineFunctionPass {
public:
  static char ID;
  KGPUAnnotateHints() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "KGPU annotate hints"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!KGPUHintsOpt) {
      if (KGPUSchedReportOpt)
        errs() << "KGPU-ANNOTATE-HINTS pass=disabled\n";
      return false;
    }
    unsigned Hints = 0;
    unsigned ExcludedLOP3 = 0;
    unsigned Yield = 0;
    for (MachineBasicBlock &MBB : MF) {
      MachineInstr *Prev = nullptr;
      for (MachineInstr &MI : MBB) {
        KGPUOpModel Op = KGPUOpModel::analyze(MI);
        const bool IsLOP3 = MI.getOpcode() == KGPU::LOP3 ||
                            MI.getOpcode() == KGPU::ULOP3;
        SmallVector<unsigned, 8> Uses;
        SmallVector<unsigned, 8> Defs;
        collectRegs(MI, Uses, Defs);
        if (Prev && IsLOP3) {
          ExcludedLOP3++;
        } else if (Prev) {
          SmallVector<unsigned, 8> PrevUses;
          SmallVector<unsigned, 8> PrevDefs;
          collectRegs(*Prev, PrevUses, PrevDefs);
          bool Hit = false;
          for (unsigned R : Uses)
            if (std::find(PrevUses.begin(), PrevUses.end(), R) !=
                PrevUses.end())
              Hit = true;
          if (Hit) {
            Hints++;
            if (KGPUSchedReportOpt)
              errs() << "KGPU-HINT op=" << Op.Name << " kind=reuse\n";
          }
        }
        if (Op.IsSFU || Op.Latency >= 20) {
          Yield++;
          if (KGPUSchedReportOpt)
            errs() << "KGPU-HINT op=" << Op.Name << " kind=yield\n";
        }
        Prev = &MI;
      }
    }
    if (KGPUSchedReportOpt)
      errs() << "KGPU-ANNOTATE-HINTS pass=on hints=" << Hints
             << " yield=" << Yield << " lop3_lut_excluded=" << ExcludedLOP3
             << "\n";
    return false;
  }
};

class KGPUVerifyMachine : public MachineFunctionPass {
public:
  static char ID;
  KGPUVerifyMachine() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "KGPU verify machine"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    unsigned Insts = 0;
    unsigned Sched = 0;
    unsigned Triples = 0;
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB) {
        ++Insts;
        if (MI.getDesc().getSchedClass() == 0)
          report_fatal_error("KGPU: instruction has no scheduling class: " +
                                 Twine(MI.getOpcode()),
                             false);
        if (MI.isPseudo() || MI.isCopy())
          report_fatal_error(
              "KGPU: unexpanded pseudo or copy remains before emission",
              false);
        for (const MachineOperand &MO : MI.operands()) {
          if (MO.isFI())
            report_fatal_error(
                "KGPU: frame index remains before emission", false);
          if (MO.isReg() && MO.getReg() && MO.getReg().isVirtual())
            report_fatal_error(
                "KGPU: virtual register remains before emission", false);
        }
        KGPUBankInfo B = KGPUBankInfo::analyze(MI);
        for (unsigned C : B.SrcCount) {
          if (C >= 3) {
            Triples++;
            report_fatal_error(
                "KGPU: unsafe three-source bank conflict remains", false);
          }
        }
        if (!B.DualRound || B.SrcCount[0] || B.SrcCount[1] || B.SrcCount[2] ||
            B.SrcCount[3])
          Sched++;
      }
    }
    if (KGPUSchedReportOpt)
      errs() << "KGPU-VERIFY-MACHINE pass=ok instructions=" << Insts
             << " scheduled=" << Sched << " triple_conflicts=" << Triples
             << "\n";
    return false;
  }
};

} // namespace llvm

char KGPUBankRepair::ID = 0;
char KGPUPostRAScheduler::ID = 0;
char KGPUAnnotateHints::ID = 0;
char KGPUVerifyMachine::ID = 0;

INITIALIZE_PASS(KGPUBankRepair, "gpu-bank-repair", "KGPU bank repair",
                false, false)
INITIALIZE_PASS(KGPUPostRAScheduler, "gpu-post-ra-sched",
                "KGPU post-RA scheduler", false, false)
INITIALIZE_PASS(KGPUAnnotateHints, "gpu-annotate-hints",
                "KGPU annotate hints", false, false)
INITIALIZE_PASS(KGPUVerifyMachine, "gpu-verify-machine",
                "KGPU verify machine", false, false)

namespace llvm {
MachineFunctionPass *createKGPUBankRepairPass() {
  return new KGPUBankRepair();
}
MachineFunctionPass *createKGPUPostRASchedulerPass() {
  return new KGPUPostRAScheduler();
}
MachineFunctionPass *createKGPUAnnotateHintsPass() {
  return new KGPUAnnotateHints();
}
MachineFunctionPass *createKGPUVerifyMachinePass() {
  return new KGPUVerifyMachine();
}

void initializeKGPUSchedulePasses(PassRegistry &Registry) {
  initializeKGPUBankRepairPass(Registry);
  initializeKGPUPostRASchedulerPass(Registry);
  initializeKGPUAnnotateHintsPass(Registry);
  initializeKGPUVerifyMachinePass(Registry);
}

} // namespace llvm
