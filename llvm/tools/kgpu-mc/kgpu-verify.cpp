//===-- kgpu-verify.cpp - Independent K-ISA verifier / control scheduler --===//

#include "KGPUKgmod.h"
#include "KGPURawAssembler.h"
#include "MCTargetDesc/KGPUControl.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

using namespace llvm;

static cl::opt<std::string> InputFilename(cl::Positional,
                                          cl::desc("<raw image or kasm>"),
                                          cl::init("-"));
static cl::opt<std::string> RawOutput("raw", cl::desc("Write raw image"),
                                      cl::value_desc("filename"),
                                      cl::init(""));
static cl::opt<std::string> OutputFilename("o", cl::desc("Output exact KASM"),
                                           cl::value_desc("filename"),
                                           cl::init(""));
static cl::opt<bool> Schedule("schedule",
                              cl::desc("Schedule and verify KASM text"),
                              cl::init(false));
static cl::opt<bool> Enumerate("enumerate",
                               cl::desc("Also replay enumerated CFG paths"),
                               cl::init(false));
static cl::opt<unsigned> MaxPaths("max-paths", cl::desc("Enumeration bound"),
                                  cl::init(100000));
static cl::opt<bool> Kgmod("kgmod", cl::desc("Treat input as a kgmod v1 module"),
                           cl::init(false));
static cl::opt<bool> Protocol("protocol",
                              cl::desc("Verify async/TMA/UMMA protocol in KASM"),
                              cl::init(false));
static cl::opt<bool> Explain("explain",
                             cl::desc("Explain the first protocol failure"),
                             cl::init(false));

namespace {
struct AsyncPending {
  uint64_t Mbar;
  uint64_t Base;
  uint64_t Span;
  bool Write;
};

struct ProtocolState {
  unsigned InitRegs = 8;
  unsigned Warps = 1;
  bool LedgerInit = false;
  unsigned CurRegs = 8;
  unsigned CurBlocks = 1;
  int FreeBlocks = 63;
  uint64_t Inited = 0;
  DenseMap<unsigned, uint32_t> URConst;
  SmallVector<AsyncPending, 8> Pending;
  bool UnsyncedUMMA = false;
};

static std::string trimToken(StringRef S) {
  S = S.trim();
  while (!S.empty() && (S.back() == ',' || S.back() == ']'))
    S = S.drop_back();
  while (!S.empty() && (S.front() == '[' || S.front() == ','))
    S = S.drop_front();
  return S.str();
}

static bool parseInt64(StringRef S, int64_t &Out) {
  std::string T = trimToken(S);
  if (T.empty())
    return false;
  char *End = nullptr;
  long long V = std::strtoll(T.c_str(), &End, 0);
  if (!End || *End != '\0')
    return false;
  Out = static_cast<int64_t>(V);
  return true;
}

static bool parseUR(StringRef S, unsigned &Out) {
  std::string T = trimToken(S);
  if (T.size() < 3 || T[0] != 'U' || T[1] != 'R')
    return false;
  if (T == "URZ") {
    Out = 0;
    return true;
  }
  int64_t V = 0;
  if (!parseInt64(T.substr(2), V) || V < 0 || V > 31)
    return false;
  Out = static_cast<unsigned>(V);
  return true;
}

static bool finalizeProtocol(ProtocolState &S, const std::string &Name,
                             std::string &Err) {
  if (S.UnsyncedUMMA) {
    Err = "entry '" + Name + "': UMMA result never synchronized before exit";
    return false;
  }
  for (const AsyncPending &P : S.Pending)
    if (P.Mbar != UINT64_MAX) {
      Err = "entry '" + Name + "': asynchronous operation on MBAR " +
            std::to_string(P.Mbar) + " is never awaited";
      return false;
    }
  return true;
}

static bool runProtocol(ProtocolState &S, StringRef Rest,
                        const std::string &EntryName, std::string &Err) {
  Rest = Rest.trim();
  if (Rest.empty())
    return true;
  SmallVector<StringRef, 8> Toks;
  Rest.split(Toks, ' ', -1, false);
  SmallVector<StringRef, 8> Clean;
  for (StringRef T : Toks) {
    if (T.starts_with("@")) {
      StringRef Guard = T.drop_front();
      if (Guard == "UPT" || Guard == "PT" || Guard == "!UPT" || Guard == "!PT")
        continue;
      Err = "entry '" + EntryName + "': predicated async instruction is unsupported";
      return false;
    }
    Clean.push_back(T);
  }
  if (Clean.empty())
    return true;
  std::string Mn = Clean[0].str();
  SmallVector<std::string, 8> Ops;
  for (unsigned I = 1; I < Clean.size(); ++I) {
    // Split comma-separated operands while preserving bracket tokens.
    StringRef Cur = Clean[I];
    SmallVector<StringRef, 4> Parts;
    Cur.split(Parts, ',', -1, false);
    for (StringRef P : Parts)
      Ops.push_back(trimToken(P));
  }
  if (StringRef(Mn).starts_with("UMOV.")) {
    if (!Ops.empty() && Ops[0].rfind("UR", 0) == 0) {
      unsigned R = 0;
      int64_t Imm = 0;
      if (parseUR(Ops[0], R) && Ops.size() >= 2 &&
          parseInt64(Ops.back(), Imm)) {
        if (Mn == "UMOV.I") {
          uint32_t V = static_cast<uint32_t>(Imm) & 0xFFFFFFu;
          if (V & 0x800000u)
            V |= 0xFF000000u;
          S.URConst[R] = V;
        } else if (Mn == "UMOV.HI") {
          uint32_t Old = S.URConst.lookup(R);
          S.URConst[R] =
              ((static_cast<uint32_t>(Imm) & 0xFFFFu) << 16) | (Old & 0xFFFFu);
        }
      }
    }
    return true;
  }
  if (StringRef(Mn).starts_with("MBAR.")) {
    if (Ops.empty()) {
      Err = "entry '" + EntryName + "': malformed " + Mn;
      return false;
    }
    int64_t Id = 0;
    if (!parseInt64(Ops[0], Id) || Id < 0 || Id > 7) {
      Err = "entry '" + EntryName + "': MBAR id out of range in " + Rest.str();
      return false;
    }
    if (Mn == "MBAR.INIT") {
      int64_t Count = 1;
      if (Ops.size() < 2 || !parseInt64(Ops[1], Count) || Count < 1 ||
          Count > 511) {
        Err = "entry '" + EntryName + "': MBAR.INIT count out of range";
        return false;
      }
      if (S.Inited & (1ull << Id)) {
        Err = "entry '" + EntryName + "': duplicate MBAR.INIT for barrier " +
              std::to_string(Id);
        return false;
      }
      S.Inited |= 1ull << Id;
      return true;
    }
    if (!(S.Inited & (1ull << Id))) {
      Err = "entry '" + EntryName + "': " + Mn +
            " references uninitialized barrier " + std::to_string(Id);
      return false;
    }
    if (Mn == "MBAR.WAIT") {
      S.Pending.erase(
          std::remove_if(S.Pending.begin(), S.Pending.end(),
                         [&](const AsyncPending &P) {
                           return P.Mbar == static_cast<uint64_t>(Id) ||
                                  P.Mbar == UINT64_MAX;
                         }),
          S.Pending.end());
      S.UnsyncedUMMA = false;
    }
    return true;
  }
  if (Mn == "UTMA.LD" || Mn == "UTMA.ST") {
    if (Ops.size() < 4) {
      Err = "entry '" + EntryName + "': malformed " + Mn;
      return false;
    }
    int64_t Base = 0;
    if (!parseInt64(Ops[0], Base) || Base < 0 || Base > 2047) {
      Err = "entry '" + EntryName + "': UTMA smemBase out of range";
      return false;
    }
    unsigned BoxReg = 0;
    if (!parseUR(Ops[3], BoxReg) || !S.URConst.count(BoxReg)) {
      Err = "entry '" + EntryName +
            "': cannot determine UTMA box descriptor constant";
      return false;
    }
    uint32_t BoxV = S.URConst.lookup(BoxReg);
    uint64_t Mbar = (BoxV >> 29) & 7u;
    uint64_t Valid = (BoxV >> 20) & 0x1ffu;
    uint64_t Rows = ((BoxV >> 12) & 0xffu) + 1u;
    uint64_t Chunks = ((BoxV >> 6) & 0x3fu) + 1u;
    bool Pack = (BoxV >> 1) & 1u;
    bool Notify = BoxV & 1u;
    bool IsLoad = Mn == "UTMA.LD";
    if (Valid > Rows) {
      Err = "entry '" + EntryName +
            "': UTMA validRows exceeds descriptor numRows";
      return false;
    }
    if (Pack && Rows > 64) {
      Err = "entry '" + EntryName +
            "': packed UTMA descriptor allows at most 64 rows";
      return false;
    }
    uint64_t BaseHalf = static_cast<uint64_t>(Base) * 2;
    uint64_t Span = Pack ? Chunks * 64 : Rows * Chunks;
    if (BaseHalf + Span > 4096) {
      Err = "entry '" + EntryName +
            "': UTMA descriptor accesses shared memory beyond 128KB";
      return false;
    }
    if (!(S.Inited & (1ull << Mbar))) {
      Err = "entry '" + EntryName + "': UTMA references uninitialized MBAR " +
            std::to_string(Mbar);
      return false;
    }
    for (const AsyncPending &P : S.Pending) {
      bool Overlap =
          !(BaseHalf + Span <= P.Base || P.Base + P.Span <= BaseHalf);
      if (Overlap && P.Span != 0) {
        Err = "entry '" + EntryName +
              "': UTMA reuses shared memory before waiting for the previous "
              "transfer";
        return false;
      }
    }
    S.Pending.push_back(AsyncPending{
        (!IsLoad && !Notify) ? UINT64_MAX : Mbar, BaseHalf, Span, IsLoad});
    return true;
  }
  if (Mn.rfind("UMMA.", 0) == 0) {
    if (Ops.size() < 3) {
      Err = "entry '" + EntryName + "': malformed UMMA";
      return false;
    }
    int64_t Tmem = 0, RowA = 0, RowB = 0;
    if (!parseInt64(Ops[0], Tmem) && Ops[0].rfind("TMEM", 0) == 0)
      parseInt64(StringRef(Ops[0]).substr(4), Tmem);
    if (!parseInt64(Ops[1], RowA) || !parseInt64(Ops[2], RowB) ||
        RowA < 0 || RowB < 0) {
      Err = "entry '" + EntryName + "': malformed UMMA operands";
      return false;
    }
    uint64_t Rows = Mn.find("INT8") != std::string::npos ? 32u : 64u;
    if (static_cast<uint64_t>(RowA) + Rows > 2048 ||
        static_cast<uint64_t>(RowB) + Rows > 2048) {
      Err = "entry '" + EntryName + "': UMMA operand rows out of range";
      return false;
    }
    S.UnsyncedUMMA = true;
    if (Ops.size() >= 4) {
      StringRef MB = StringRef(Ops[3]);
      if (!MB.starts_with("MBAR")) {
        Err = "entry '" + EntryName + "': malformed UMMA MBAR operand";
        return false;
      }
      int64_t MId = 0;
      if (!parseInt64(MB.substr(4), MId) || MId < 0 || MId > 7 ||
          !(S.Inited & (1ull << MId))) {
        Err = "entry '" + EntryName +
              "': UMMA notification references uninitialized MBAR";
        return false;
      }
      S.Pending.push_back(AsyncPending{static_cast<uint64_t>(MId), 0, 0, false});
    }
    return true;
  }
  if (Mn.rfind("LDTM", 0) == 0) {
    if (S.UnsyncedUMMA) {
      Err = "entry '" + EntryName +
            "': TMEM read before UMMA completion wait";
      return false;
    }
    return true;
  }
  if (Mn.rfind("SETMAXREG.", 0) == 0) {
    if (Ops.empty()) {
      Err = "entry '" + EntryName + "': malformed " + Mn;
      return false;
    }
    int64_t Target = 0;
    if (!parseInt64(Ops[0], Target) || Target < 8 || Target > 128 ||
        (Target & 7) != 0) {
      Err = "entry '" + EntryName + "': illegal SETMAXREG target";
      return false;
    }
    if (!S.LedgerInit) {
      S.LedgerInit = true;
      S.CurRegs = S.InitRegs;
      S.CurBlocks = (S.InitRegs + 7) / 8;
      S.FreeBlocks = 64 - static_cast<int>(S.Warps * S.CurBlocks);
      if (S.FreeBlocks < 0) {
        Err = "entry '" + EntryName + "': initial register allocation exceeds CTA pool";
        return false;
      }
    }
    unsigned WantBlocks = (static_cast<unsigned>(Target) + 7) / 8;
    if (Mn == "SETMAXREG.DEC") {
      if (WantBlocks < S.CurBlocks) {
        S.FreeBlocks += static_cast<int>(S.CurBlocks - WantBlocks);
        S.CurBlocks = WantBlocks;
        S.CurRegs = static_cast<unsigned>(Target);
      }
    } else if (Mn == "SETMAXREG.INC") {
      if (WantBlocks > S.CurBlocks) {
        unsigned Need = WantBlocks - S.CurBlocks;
        if (S.FreeBlocks < static_cast<int>(Need)) {
          Err = "entry '" + EntryName +
                "': SETMAXREG.INC exceeds available CTA register pages";
          return false;
        }
        S.FreeBlocks -= static_cast<int>(Need);
        S.CurBlocks = WantBlocks;
        S.CurRegs = static_cast<unsigned>(Target);
      }
    } else {
      Err = "entry '" + EntryName + "': unknown SETMAXREG op";
      return false;
    }
    return true;
  }
  return true;
}

static bool verifyProtocolText(StringRef Input, std::string &Err) {
  ProtocolState S;
  bool InEntry = false;
  std::string EntryName;
  unsigned Entries = 0;
  bool Ok = true;
  SmallVector<StringRef, 256> Lines;
  Input.split(Lines, '\n', -1, false);
  for (StringRef Line : Lines) {
    Line = Line.split(';').first;
    Line = Line.split("//").first;
    StringRef T = Line.trim();
    if (T.empty())
      continue;
    if (T.consume_front(".entry")) {
      if (InEntry) {
        if (!finalizeProtocol(S, EntryName, Err)) {
          Ok = false;
          break;
        }
      }
      S = ProtocolState();
      EntryName = T.trim().str();
      InEntry = true;
      ++Entries;
      continue;
    }
    if (T.consume_front(".endentry")) {
      if (InEntry) {
        if (!finalizeProtocol(S, EntryName, Err)) {
          Ok = false;
          break;
        }
        InEntry = false;
      }
      continue;
    }
    if (T.starts_with(".warps")) {
      StringRef V = T.drop_front(6).trim();
      int64_t N = 1;
      if (parseInt64(V, N) && N >= 1)
        S.Warps = static_cast<unsigned>(N);
      continue;
    }
    if (T.starts_with(".regs")) {
      StringRef V = T.drop_front(5).trim();
      int64_t N = 8;
      if (parseInt64(V, N) && N >= 1)
        S.InitRegs = static_cast<unsigned>(N);
      continue;
    }
    if (T.starts_with("."))
      continue;
    if (InEntry && !runProtocol(S, T, EntryName, Err)) {
      Ok = false;
      break;
    }
  }
  if (Ok && InEntry) {
    if (!finalizeProtocol(S, EntryName, Err))
      Ok = false;
  }
  if (Ok && Entries == 0) {
    Err = "no .entry blocks found";
    Ok = false;
  }
  return Ok;
}
} // namespace

static bool atomicPublish(const std::string &Path, StringRef Data,
                          std::string &Err) {
  if (Path.empty() || Path == "-") {
    outs().write(Data.data(), Data.size());
    return true;
  }
  SmallString<256> Tmp(Path);
  Tmp += ".tmp.";
  Tmp += std::to_string(::getpid());
  std::error_code EC;
  raw_fd_ostream OS(Tmp, EC, sys::fs::OF_None);
  if (EC) {
    Err = "cannot create temporary output: " + EC.message();
    return false;
  }
  OS.write(Data.data(), Data.size());
  OS.close();
  if (OS.has_error()) {
    sys::fs::remove(Tmp);
    Err = "write to temporary output failed";
    return false;
  }
  EC = sys::fs::rename(Tmp, Path);
  if (EC) {
    sys::fs::remove(Tmp);
    Err = "atomic rename failed: " + EC.message();
    return false;
  }
  return true;
}

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "KGPU independent raw verifier\n");
  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOrErr =
      MemoryBuffer::getFileOrSTDIN(InputFilename);
  if (!BufOrErr) {
    errs() << "kgpu-verify: " << InputFilename << ": "
           << BufOrErr.getError().message() << "\n";
    return 1;
  }
  StringRef Input = BufOrErr->get()->getBuffer();
  std::string Err;
  bool LooksKgmod =
      Input.size() >= 8 && Input.substr(0, 8) == StringRef("KGPUMOD\0", 8);
  if (Kgmod || LooksKgmod) {
    kgpukgmod::ParsedImage Image;
    if (!kgpukgmod::verifyKgmod(
            ArrayRef<uint8_t>(reinterpret_cast<const uint8_t *>(Input.data()),
                              Input.size()),
            Image, Err)) {
      errs() << "kgpu-verify: " << Err << "\n";
      return 1;
    }
    uint64_t CodeBytes = 0;
    unsigned CodeCount = 0;
    unsigned GlobalCount = 0;
    for (const auto &E : Image.Entries) {
      if (E.Kind == kgpukgmod::KindCode) {
        ++CodeCount;
        CodeBytes += E.Size;
      } else if (E.Kind == kgpukgmod::KindRodata ||
                 E.Kind == kgpukgmod::KindData ||
                 E.Kind == kgpukgmod::KindBss) {
        ++GlobalCount;
      }
    }
    outs() << "kgmod: ok entries=" << Image.EntryCount
           << " code_entries=" << CodeCount << " code_bytes=" << CodeBytes
           << " globals=" << GlobalCount
           << " meta=" << (Image.HasMeta ? "yes" : "no")
           << " debug=" << (Image.HasDebug ? "yes" : "no") << "\n";
    return 0;
  }
  if (Protocol) {
    std::string PErr;
    if (!verifyProtocolText(Input, PErr)) {
      if (Explain)
        errs() << "kgpu-verify: protocol: first failure: " << PErr << "\n";
      else
        errs() << "kgpu-verify: protocol: " << PErr << "\n";
      return 1;
    }
    outs() << "protocol: ok\n";
    return 0;
  }
  if (Schedule) {
    std::vector<uint8_t> Raw;
    std::string Exact;
    if (!kgpumc::scheduleKasmText(Input, Raw, Exact, Err)) {
      errs() << "kgpu-verify: " << Err << "\n";
      return 1;
    }
    if (Enumerate) {
      std::vector<uint64_t> Words(Raw.size() / 8, 0);
      for (size_t I = 0; I < Words.size(); ++I)
        for (unsigned J = 0; J < 8; ++J)
          Words[I] |= uint64_t(Raw[I * 8 + J]) << (8 * J);
      if (!KGPU::replayEnumeratedPaths(ArrayRef<uint64_t>(Words), MaxPaths,
                                       Err)) {
        errs() << "kgpu-verify: replay: " << Err << "\n";
        return 1;
      }
    }
    if (!RawOutput.empty()) {
      if (!atomicPublish(RawOutput,
                         StringRef(reinterpret_cast<const char *>(Raw.data()),
                                   Raw.size()), Err)) {
        errs() << "kgpu-verify: " << Err << "\n";
        return 1;
      }
    }
    if (!OutputFilename.empty()) {
      if (!atomicPublish(OutputFilename, Exact, Err)) {
        errs() << "kgpu-verify: " << Err << "\n";
        return 1;
      }
    }
    return 0;
  }
  if (!KGPU::verifyImage(ArrayRef<uint8_t>(
          reinterpret_cast<const uint8_t *>(Input.data()), Input.size()),
          Err)) {
    errs() << "kgpu-verify: " << Err << "\n";
    return 1;
  }
  if (Enumerate) {
    std::vector<uint64_t> Words(Input.size() / 8, 0);
    for (size_t I = 0; I < Words.size(); ++I)
      for (unsigned J = 0; J < 8; ++J)
        Words[I] |= uint64_t(static_cast<uint8_t>(Input[I * 8 + J]))
                    << (8 * J);
    if (!KGPU::replayEnumeratedPaths(ArrayRef<uint64_t>(Words), MaxPaths,
                                     Err)) {
      errs() << "kgpu-verify: replay: " << Err << "\n";
      return 1;
    }
  }
  return 0;
}
