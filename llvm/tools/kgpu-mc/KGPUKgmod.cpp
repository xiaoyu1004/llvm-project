//===-- KGPUKgmod.cpp - kgmod v1 container support -----------------------===//

#include "KGPUKgmod.h"
#include "MCTargetDesc/KGPUControl.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

using namespace llvm;

namespace kgpukgmod {

const char *kindName(uint16_t Kind) {
  switch (Kind) {
  case KindCode:
    return "code";
  case KindRodata:
    return "rodata";
  case KindData:
    return "data";
  case KindBss:
    return "bss";
  case KindArgs:
    return "args";
  case KindDigest:
    return "digest";
  case KindDebug:
    return "debug";
  default:
    return "unknown";
  }
}

const char *argKindName(uint32_t Kind) {
  switch (Kind) {
  case ArgU8:
    return "u8";
  case ArgS8:
    return "s8";
  case ArgU16:
    return "u16";
  case ArgS16:
    return "s16";
  case ArgU32:
    return "u32";
  case ArgS32:
    return "s32";
  case ArgU64:
    return "u64";
  case ArgS64:
    return "s64";
  case ArgF32:
    return "f32";
  case ArgBool:
    return "bool";
  case ArgPtr:
    return "ptr";
  case ArgBytes:
    return "bytes";
  default:
    return "invalid";
  }
}

namespace {

uint16_t rd16(const uint8_t *P) {
  return static_cast<uint16_t>(P[0]) | (static_cast<uint16_t>(P[1]) << 8);
}

uint32_t rd32(const uint8_t *P) {
  return static_cast<uint32_t>(P[0]) | (static_cast<uint32_t>(P[1]) << 8) |
         (static_cast<uint32_t>(P[2]) << 16) |
         (static_cast<uint32_t>(P[3]) << 24);
}

uint64_t rd64(const uint8_t *P) {
  return static_cast<uint64_t>(rd32(P)) |
         (static_cast<uint64_t>(rd32(P + 4)) << 32);
}

void wr16(std::vector<uint8_t> &B, size_t Off, uint16_t V) {
  B[Off] = static_cast<uint8_t>(V & 0xFF);
  B[Off + 1] = static_cast<uint8_t>((V >> 8) & 0xFF);
}

void wr32(std::vector<uint8_t> &B, size_t Off, uint32_t V) {
  for (int I = 0; I < 4; ++I)
    B[Off + I] = static_cast<uint8_t>((V >> (8 * I)) & 0xFF);
}

void wr64(std::vector<uint8_t> &B, size_t Off, uint64_t V) {
  for (int I = 0; I < 8; ++I)
    B[Off + I] = static_cast<uint8_t>((V >> (8 * I)) & 0xFF);
}

bool checkedAdd(uint64_t A, uint64_t B, uint64_t &Out) {
  if (B > std::numeric_limits<uint64_t>::max() - A)
    return false;
  Out = A + B;
  return true;
}

bool checkedMul(uint64_t A, uint64_t B, uint64_t &Out) {
  if (A != 0 && B > std::numeric_limits<uint64_t>::max() / A)
    return false;
  Out = A * B;
  return true;
}

bool isPow2(uint64_t V) { return V != 0 && (V & (V - 1)) == 0; }

uint64_t alignUp(uint64_t V, uint64_t A) {
  if (A <= 1)
    return V;
  uint64_t Rem = V % A;
  return Rem == 0 ? V : V + (A - Rem);
}

bool rangesOverlap(uint64_t A0, uint64_t A1, uint64_t B0, uint64_t B1) {
  return A0 < B1 && B0 < A1;
}

bool validName(StringRef Name) {
  if (Name.empty() || Name.size() > MaxString)
    return false;
  for (unsigned char C : Name) {
    if (C < 0x20 || C == 0x7f)
      return false;
  }
  return true;
}

uint32_t expectedArgWords(uint32_t Kind) {
  return (Kind == ArgU64 || Kind == ArgS64) ? 2u : 1u;
}

std::string jsonEscape(StringRef S) {
  std::string Out;
  Out.reserve(S.size() + 2);
  for (unsigned char C : S) {
    switch (C) {
    case '"':
      Out += "\\\"";
      break;
    case '\\':
      Out += "\\\\";
      break;
    case '\n':
      Out += "\\n";
      break;
    case '\r':
      Out += "\\r";
      break;
    case '\t':
      Out += "\\t";
      break;
    default:
      if (C < 0x20) {
        char Buf[8];
        std::snprintf(Buf, sizeof(Buf), "\\u%04x", C);
        Out += Buf;
      } else {
        Out.push_back(static_cast<char>(C));
      }
    }
  }
  return Out;
}

std::string jsonArray(const std::vector<std::string> &Items) {
  std::string Out = "[";
  for (size_t I = 0; I < Items.size(); ++I) {
    if (I)
      Out += ",";
    Out += "\"" + jsonEscape(Items[I]) + "\"";
  }
  Out += "]";
  return Out;
}

std::string shaHex(ArrayRef<uint8_t> Data) {
  std::array<uint8_t, 32> Digest = llvm::SHA256::hash(Data);
  static const char Hex[] = "0123456789abcdef";
  std::string Out;
  Out.reserve(64);
  for (uint8_t B : Digest) {
    Out.push_back(Hex[(B >> 4) & 0xF]);
    Out.push_back(Hex[B & 0xF]);
  }
  return Out;
}

struct BuiltEntry {
  std::string Name;
  uint32_t NameOffset = 0;
  uint32_t NameLength = 0;
  uint16_t Kind = 0;
  uint16_t Flags = 0;
  uint32_t Alignment = 1;
  uint64_t Offset = 0;
  uint64_t Size = 0;
  uint64_t MemSize = 0;
  uint16_t Warps = 0;
  uint16_t Regs = 0;
  uint32_t Threads = 0;
  uint32_t Smem = 0;
  uint32_t Features = 0;
  uint32_t Extra = 0;
  uint32_t Aux = AuxNone;
  std::vector<uint8_t> Payload;
  bool DebugPayload = false;
};

struct LayoutPlan {
  std::vector<BuiltEntry> Entries;
  std::string MetaJson;
  std::string DebugJson;
  uint64_t FileSize = 0;
  uint64_t DirOffset = HeaderSize;
  uint64_t StringOffset = 0;
  uint64_t StringSize = 0;
  size_t DebugIndex = size_t(-1);
  size_t MetaIndex = size_t(-1);
};

bool validateCodeEntry(const EntrySpec &E, uint32_t &VisibleWords,
                       std::string &Err) {
  StringRef Name = E.Name;
  if (!validName(Name)) {
    Err = "invalid entry name '" + Name.str() + "'";
    return false;
  }
  if (E.Code.empty() || (E.Code.size() % 8) != 0) {
    Err = "entry '" + Name.str() +
          "' code size must be a nonzero multiple of 8 bytes";
    return false;
  }
  if (E.Code.size() > CodeSpan) {
    Err = "entry '" + Name.str() + "' code exceeds the device code span";
    return false;
  }
  if (E.Flags & ~(FlagMain | FlagWritable))
    return Err = "entry '" + Name.str() + "' has unsupported flags", false;
  if (E.Warps < 1 || E.Warps > 8)
    return Err = "entry '" + Name.str() + "' warps out of range", false;
  if (E.Features & ~0x7u)
    return Err = "entry '" + Name.str() + "' has unsupported feature bits", false;
  uint32_t Blocks = std::max<uint32_t>(1, (E.Regs + 7u) / 8u);
  if (Blocks > 16 || E.Warps * Blocks > 64)
    return Err = "entry '" + Name.str() + "' register resources exceed limits",
           false;
  if (E.Threads < 1 || E.Threads > E.Warps * 32u || E.Threads > 256u ||
      (E.Threads + 31u) / 32u != E.Warps)
    return Err = "entry '" + Name.str() + "' thread count is inconsistent",
           false;
  if (E.Smem > 131072u || (E.Smem & 63u) != 0)
    return Err = "entry '" + Name.str() + "' shared memory is invalid", false;
  if (E.DynamicAlign < 64 || !isPow2(E.DynamicAlign) ||
      E.DynamicAlign > 65536)
    return Err = "entry '" + Name.str() + "' dynamic alignment is invalid",
           false;
  if (E.HiddenWords > 3)
    return Err = "entry '" + Name.str() + "' hidden word count is unsupported",
           false;
  if (E.Args.size() > MaxArgs)
    return Err = "entry '" + Name.str() + "' has too many arguments", false;
  uint32_t Words = 0;
  for (size_t I = 0; I < E.Args.size(); ++I) {
    const ArgSpec &A = E.Args[I];
    if (A.Kind > ArgPtr)
      return Err = "entry '" + Name.str() + "' argument " + std::to_string(I) +
                   " has unsupported kind",
             false;
    if (A.Flags & ~(ArgFlagPointer | ArgFlagConst | ArgFlagHidden))
      return Err = "entry '" + Name.str() + "' argument " + std::to_string(I) +
                   " has unsupported flags",
             false;
    uint32_t AW = A.Words ? A.Words : expectedArgWords(A.Kind);
    if (AW != expectedArgWords(A.Kind))
      return Err = "entry '" + Name.str() + "' argument " + std::to_string(I) +
                   " has wrong word count",
             false;
    if (A.Kind == ArgU64 || A.Kind == ArgS64) {
      if (Words & 1u) {
        if (Words >= 1020u)
          return Err = "entry '" + Name.str() +
                       "' argument layout exceeds parameter window",
                 false;
        ++Words;
      }
    }
    if (AW > 1020u - Words)
      return Err = "entry '" + Name.str() + "' parameter block exceeds 1020 words",
             false;
    Words += AW;
  }
  if (static_cast<uint64_t>(Words) + E.HiddenWords > 1020u)
    return Err = "entry '" + Name.str() +
                 "' visible and hidden parameters exceed 1020 words",
           false;
  VisibleWords = Words;
  return true;
}

bool buildPlan(const ModuleSpec &InSpec, LayoutPlan &Plan, std::string &Err) {
  ModuleSpec Spec = InSpec;
  std::sort(Spec.Entries.begin(), Spec.Entries.end(),
            [](const EntrySpec &A, const EntrySpec &B) {
              return A.Name < B.Name;
            });
  std::sort(Spec.Globals.begin(), Spec.Globals.end(),
            [](const GlobalSpec &A, const GlobalSpec &B) {
              return A.Name < B.Name;
            });
  std::set<std::string> FunctionNames;
  std::set<std::string> GlobalNames;
  for (const EntrySpec &E : Spec.Entries) {
    if (!FunctionNames.insert(E.Name).second)
      return Err = "duplicate function symbol '" + E.Name + "'", false;
  }
  for (const GlobalSpec &G : Spec.Globals) {
    if (!GlobalNames.insert(G.Name).second)
      return Err = "duplicate module global symbol '" + G.Name + "'", false;
    if (FunctionNames.count(G.Name))
      return Err = "global and function symbols share name '" + G.Name + "'",
             false;
  }
  if (FunctionNames.empty())
    return Err = "module must contain at least one code entry", false;

  std::vector<BuiltEntry> Base;
  std::vector<uint32_t> EntryVisibleWords;
  for (const EntrySpec &E : Spec.Entries) {
    uint32_t VisibleWords = 0;
    if (!validateCodeEntry(E, VisibleWords, Err))
      return false;
    EntryVisibleWords.push_back(VisibleWords);
    uint32_t CodeIndex = static_cast<uint32_t>(Base.size());
    BuiltEntry Code;
    Code.Name = E.Name;
    Code.Kind = KindCode;
    Code.Flags = E.Flags;
    Code.Alignment = 256;
    Code.Payload = E.Code;
    Code.Size = E.Code.size();
    Code.MemSize = E.Code.size();
    Code.Warps = static_cast<uint16_t>(E.Warps);
    Code.Regs = static_cast<uint16_t>(E.Regs);
    Code.Threads = E.Threads;
    Code.Smem = E.Smem;
    Code.Features = E.Features;
    Code.Extra = (E.HiddenWords << 16) | (E.DynamicAlign & 0xFFFFu);
    Code.Aux = AuxNone;
    Base.push_back(Code);
    if (!E.Args.empty()) {
      BuiltEntry Args;
      Args.Name = E.Name;
      Args.Kind = KindArgs;
      Args.Flags = 0;
      Args.Alignment = 8;
      for (const ArgSpec &A : E.Args) {
        uint32_t Kind = A.Kind;
        uint32_t Words = A.Words ? A.Words : expectedArgWords(Kind);
        uint32_t Flags = A.Flags;
        if (Kind == ArgPtr && Flags == 0)
          Flags |= ArgFlagPointer;
        std::array<uint8_t, 16> Raw{};
        for (int I = 0; I < 4; ++I)
          Raw[I] = static_cast<uint8_t>((Kind >> (8 * I)) & 0xFF);
        for (int I = 0; I < 4; ++I)
          Raw[4 + I] = static_cast<uint8_t>((Words >> (8 * I)) & 0xFF);
        for (int I = 0; I < 4; ++I)
          Raw[8 + I] = static_cast<uint8_t>((Flags >> (8 * I)) & 0xFF);
        Args.Payload.insert(Args.Payload.end(), Raw.begin(), Raw.end());
      }
      Args.Size = Args.Payload.size();
      Args.MemSize = Args.Payload.size();
      uint32_t ArgsIndex = static_cast<uint32_t>(Base.size());
      Base.push_back(Args);
      Base[CodeIndex].Aux = ArgsIndex;
    }
  }

  uint64_t GlobalCursor = 0;
  for (const GlobalSpec &G : Spec.Globals) {
    if (!validName(G.Name))
      return Err = "invalid global name '" + G.Name + "'", false;
    if (G.Kind != KindRodata && G.Kind != KindData && G.Kind != KindBss)
      return Err = "global '" + G.Name + "' has invalid kind", false;
    uint64_t MemSize = G.MemSize ? G.MemSize : G.Data.size();
    if (G.Alignment == 0 || !isPow2(G.Alignment) || G.Alignment > 65536)
      return Err = "global '" + G.Name + "' has invalid alignment", false;
    if (G.Flags & ~(FlagMain | FlagWritable))
      return Err = "global '" + G.Name + "' has unsupported flags", false;
    if (G.Kind == KindRodata && (G.Flags & FlagWritable))
      return Err = "rodata global '" + G.Name + "' must not be writable", false;
    if (G.Kind == KindBss) {
      if (!G.Data.empty() || MemSize == 0)
        return Err = "bss global '" + G.Name + "' must have zero file size",
               false;
    } else {
      if (G.Data.empty() || MemSize == 0 || G.Data.size() > MemSize)
        return Err = "global '" + G.Name + "' has invalid data size", false;
    }
    uint64_t Aligned = alignUp(GlobalCursor, G.Alignment);
    uint64_t End = 0;
    if (Aligned < GlobalCursor ||
        !checkedAdd(Aligned, MemSize, End) || End > HeapSpan)
      return Err = "module globals exceed the heap span", false;
    GlobalCursor = End;
    BuiltEntry E;
    E.Name = G.Name;
    E.Kind = G.Kind;
    E.Flags = G.Flags;
    E.Alignment = G.Alignment;
    if (G.Kind != KindBss) {
      E.Payload = G.Data;
      E.Size = G.Data.size();
    }
    E.MemSize = MemSize;
    Base.push_back(std::move(E));
  }

  // Digest entries for functions and initialized globals.
  std::vector<std::pair<std::string, std::string>> Digests;
  for (const EntrySpec &E : Spec.Entries)
    Digests.emplace_back(E.Name, shaHex(E.Code));
  for (const GlobalSpec &G : Spec.Globals) {
    if (G.Kind == KindBss)
      continue;
    Digests.emplace_back(G.Name, shaHex(G.Data));
  }
  std::sort(Digests.begin(), Digests.end(),
            [](const auto &A, const auto &B) { return A.first < B.first; });
  for (const auto &D : Digests) {
    BuiltEntry E;
    E.Name = D.first;
    E.Kind = KindDigest;
    E.Alignment = 8;
    E.Payload.assign(32, 0);
    for (int I = 0; I < 32; ++I) {
      char Hi = D.second[2 * I];
      char Lo = D.second[2 * I + 1];
      auto HexVal = [](char C) -> uint8_t {
        return C >= '0' && C <= '9' ? static_cast<uint8_t>(C - '0')
               : C >= 'a' && C <= 'f' ? static_cast<uint8_t>(C - 'a' + 10)
                                      : 0;
      };
      E.Payload[I] = static_cast<uint8_t>((HexVal(Hi) << 4) | HexVal(Lo));
    }
    E.Size = 32;
    E.MemSize = 32;
    Base.push_back(std::move(E));
  }

  Plan.Entries = Base;
  Plan.DebugIndex = size_t(-1);
  Plan.MetaIndex = size_t(-1);
  if (Spec.IncludeDebug) {
    BuiltEntry D;
    D.Name = ".debug";
    D.Kind = KindDebug;
    D.Alignment = 8;
    D.DebugPayload = true;
    Plan.DebugIndex = Plan.Entries.size();
    Plan.Entries.push_back(std::move(D));
  }
  {
    BuiltEntry D;
    D.Name = ".kgpu.meta";
    D.Kind = KindDebug;
    D.Alignment = 8;
    D.DebugPayload = true;
    Plan.MetaIndex = Plan.Entries.size();
    Plan.Entries.push_back(std::move(D));
  }
  if (Plan.Entries.size() > MaxEntries)
    return Err = "module entry count exceeds v1 directory limit", false;

  std::string Strings;
  std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> NameOffsets;
  for (BuiltEntry &E : Plan.Entries) {
    auto It = NameOffsets.find(E.Name);
    if (It == NameOffsets.end()) {
      uint32_t Off = static_cast<uint32_t>(Strings.size());
      uint32_t Len = static_cast<uint32_t>(E.Name.size());
      Strings += E.Name;
      NameOffsets[E.Name] = {Off, Len};
      E.NameOffset = Off;
      E.NameLength = Len;
    } else {
      E.NameOffset = It->second.first;
      E.NameLength = It->second.second;
    }
  }
  Plan.StringOffset = Plan.DirOffset + Plan.Entries.size() * EntrySize;
  Plan.StringSize = Strings.size();
  uint64_t Cursor = alignUp(Plan.StringOffset + Plan.StringSize, 8);

  auto assignOffsets = [&](size_t Begin, size_t End) -> bool {
    for (size_t I = Begin; I < End; ++I) {
      BuiltEntry &E = Plan.Entries[I];
      if (E.DebugPayload)
        continue;
      if (E.Kind == KindBss) {
        E.Offset = 0;
        continue;
      }
      if (E.Payload.empty())
        continue;
      uint64_t Align = 8;
      if (E.Kind == KindCode)
        Align = std::max<uint64_t>(8, E.Alignment);
      else if (E.Alignment && E.Alignment <= 256)
        Align = std::max<uint64_t>(8, E.Alignment);
      Cursor = alignUp(Cursor, Align);
      E.Offset = Cursor;
      Cursor += E.Payload.size();
    }
    return true;
  };
  assignOffsets(0, Plan.DebugIndex == size_t(-1) ? Plan.MetaIndex
                                                 : Plan.DebugIndex);
  {
    // Assign payloads for the meta/debug entries that are not debug payloads.
    for (size_t I = Plan.MetaIndex + 1; I < Plan.Entries.size(); ++I) {
      BuiltEntry &E = Plan.Entries[I];
      if (E.Payload.empty())
        continue;
      Cursor = alignUp(Cursor, 8);
      E.Offset = Cursor;
      Cursor += E.Payload.size();
    }
  }

  // Compute global memory offsets in the same sorted order the driver uses.
  std::map<std::string, uint64_t> GlobalMemOffsets;
  {
    uint64_t GCur = 0;
    for (const GlobalSpec &G : Spec.Globals) {
      uint64_t Align = G.Alignment ? G.Alignment : 1;
      GCur = alignUp(GCur, Align);
      GlobalMemOffsets[G.Name] = GCur;
      uint64_t MS = G.MemSize ? G.MemSize : G.Data.size();
      GCur += MS;
    }
  }

  // Build canonical metadata and debug map using already-fixed code/global
  // offsets. Debug payloads are laid out last so they cannot affect them.
  std::ostringstream Meta;
  Meta << "{\"schema\":\"kgpu.module.v1\""
       << ",\"abi\":\"" << jsonEscape(Spec.Abi) << "\""
       << ",\"isa\":\"" << jsonEscape(Spec.Isa) << "\""
       << ",\"cpu\":\"" << jsonEscape(Spec.Cpu) << "\""
       << ",\"fp_mode\":\"" << jsonEscape(Spec.FpMode) << "\""
       << ",\"features\":" << jsonArray(Spec.Features)
       << ",\"layout_id\":" << Spec.LayoutId;
  if (Spec.HasFixedBlock) {
    Meta << ",\"kgpu\":{\"block_policy\":\"fixed\",\"block\":["
         << Spec.FixedBlockX << "," << Spec.FixedBlockY << ","
         << Spec.FixedBlockZ << "]}";
  }
  Meta << ",\"header_size\":" << HeaderSize
       << ",\"entry_size\":" << EntrySize
       << ",\"entry_count\":" << Plan.Entries.size() << ",\"entries\":[";
  bool First = true;
  size_t CodeCursor = 0;
  for (size_t I = 0; I < Plan.Entries.size(); ++I) {
    BuiltEntry &E = Plan.Entries[I];
    if (E.Kind != KindCode)
      continue;
    const EntrySpec &S = Spec.Entries[CodeCursor];
    uint32_t VisibleWords = EntryVisibleWords[CodeCursor];
    if (!First)
      Meta << ",";
    First = false;
    Meta << "{\"symbol\":\"" << jsonEscape(E.Name) << "\""
         << ",\"kind\":\"code\""
         << ",\"flags\":" << E.Flags
         << ",\"code_offset\":" << E.Offset
         << ",\"code_size\":" << E.Size
         << ",\"insts\":" << (E.Size / 8)
         << ",\"warps\":" << E.Warps
         << ",\"regs\":" << E.Regs
         << ",\"threads\":" << E.Threads
         << ",\"smem\":" << E.Smem
         << ",\"dynamic_align\":" << S.DynamicAlign
         << ",\"hidden_words\":" << S.HiddenWords
         << ",\"features\":" << E.Features
         << ",\"visible_words\":" << VisibleWords
         << ",\"total_words\":" << (VisibleWords + S.HiddenWords)
         << ",\"sha256\":\"" << shaHex(E.Payload) << "\""
         << ",\"args\":[";
    uint32_t WordOffset = 0;
    for (size_t A = 0; A < S.Args.size(); ++A) {
      const ArgSpec &AS = S.Args[A];
      uint32_t Kind = AS.Kind;
      uint32_t Words = AS.Words ? AS.Words : expectedArgWords(Kind);
      uint32_t Flags = AS.Flags;
      if (Kind == ArgPtr && Flags == 0)
        Flags |= ArgFlagPointer;
      if (A)
        Meta << ",";
      Meta << "{\"ordinal\":" << A << ",\"kind\":\"" << argKindName(Kind)
           << "\",\"kind_id\":" << Kind << ",\"words\":" << Words
           << ",\"flags\":" << Flags
           << ",\"byte_offset\":" << (WordOffset * 4) << "}";
      if (Kind == ArgU64 || Kind == ArgS64) {
        if (WordOffset & 1u)
          ++WordOffset;
      }
      WordOffset += Words;
    }
    Meta << "]}";
    ++CodeCursor;
  }
  Meta << "],\"globals\":[";
  First = true;
  size_t GlobalCursor2 = 0;
  for (size_t I = 0; I < Plan.Entries.size(); ++I) {
    BuiltEntry &E = Plan.Entries[I];
    if (E.Kind != KindRodata && E.Kind != KindData && E.Kind != KindBss)
      continue;
    const GlobalSpec &G = Spec.Globals[GlobalCursor2++];
    if (!First)
      Meta << ",";
    First = false;
    Meta << "{\"symbol\":\"" << jsonEscape(E.Name) << "\""
         << ",\"kind\":\"" << kindName(E.Kind) << "\""
         << ",\"flags\":" << E.Flags
         << ",\"offset\":" << E.Offset
         << ",\"mem_offset\":" << GlobalMemOffsets[E.Name]
         << ",\"size\":" << E.Size
         << ",\"mem_size\":" << E.MemSize
         << ",\"alignment\":" << E.Alignment
         << ",\"sha256\":\"" << shaHex(G.Data) << "\"}";
  }
  Meta << "],\"symbols\":[";
  First = true;
  for (size_t I = 0; I < Plan.Entries.size(); ++I) {
    BuiltEntry &E = Plan.Entries[I];
    if (E.Kind == KindCode) {
      if (!First)
        Meta << ",";
      First = false;
      Meta << "{\"name\":\"" << jsonEscape(E.Name)
           << "\",\"kind\":\"function\",\"code_offset\":" << E.Offset
           << ",\"size\":" << E.Size << "}";
    } else if (E.Kind == KindRodata || E.Kind == KindData ||
               E.Kind == KindBss) {
      if (!First)
        Meta << ",";
      First = false;
      Meta << "{\"name\":\"" << jsonEscape(E.Name)
           << "\",\"kind\":\"global\",\"mem_offset\":"
           << GlobalMemOffsets[E.Name] << ",\"size\":" << E.MemSize
           << ",\"alignment\":" << E.Alignment << "}";
    }
  }
  Meta << "],\"debug\":{";
  if (Spec.IncludeDebug)
    Meta << "\"map\":\".debug\"";
  Meta << "}}\n";
  Plan.MetaJson = Meta.str();

  std::ostringstream Debug;
  Debug << "{\"entries\":[";
  First = true;
  CodeCursor = 0;
  for (size_t I = 0; I < Plan.Entries.size(); ++I) {
    BuiltEntry &E = Plan.Entries[I];
    if (E.Kind != KindCode)
      continue;
    if (!First)
      Debug << ",";
    First = false;
    Debug << "{\"symbol\":\"" << jsonEscape(E.Name) << "\""
          << ",\"code_offset\":" << E.Offset << ",\"code_size\":" << E.Size
          << ",\"insts\":" << (E.Size / 8) << "}";
    ++CodeCursor;
  }
  Debug << "],\"globals\":[";
  First = true;
  GlobalCursor2 = 0;
  for (size_t I = 0; I < Plan.Entries.size(); ++I) {
    BuiltEntry &E = Plan.Entries[I];
    if (E.Kind != KindRodata && E.Kind != KindData && E.Kind != KindBss)
      continue;
    if (!First)
      Debug << ",";
    First = false;
    Debug << "{\"symbol\":\"" << jsonEscape(E.Name) << "\""
          << ",\"offset\":" << E.Offset << ",\"size\":" << E.MemSize
          << ",\"kind\":\"" << kindName(E.Kind) << "\"}";
    ++GlobalCursor2;
  }
  Debug << "]";
  if (!Spec.DebugSourceJson.empty())
    Debug << ",\"source\":" << Spec.DebugSourceJson;
  Debug << "}\n";
  Plan.DebugJson = Debug.str();

  // Lay out debug payload entries last.
  if (Plan.DebugIndex != size_t(-1)) {
    BuiltEntry &D = Plan.Entries[Plan.DebugIndex];
    D.Payload.assign(Plan.DebugJson.begin(), Plan.DebugJson.end());
    D.Size = D.Payload.size();
    D.MemSize = D.Payload.size();
  }
  {
    BuiltEntry &D = Plan.Entries[Plan.MetaIndex];
    D.Payload.assign(Plan.MetaJson.begin(), Plan.MetaJson.end());
    D.Size = D.Payload.size();
    D.MemSize = D.Payload.size();
  }
  for (size_t I : {Plan.DebugIndex, Plan.MetaIndex}) {
    if (I == size_t(-1))
      continue;
    BuiltEntry &D = Plan.Entries[I];
    Cursor = alignUp(Cursor, 8);
    D.Offset = Cursor;
    Cursor += D.Payload.size();
  }
  Plan.FileSize = Cursor;
  Plan.StringSize = Strings.size();
  Plan.MetaJson = Plan.Entries[Plan.MetaIndex].Payload.size()
                      ? std::string(Plan.Entries[Plan.MetaIndex].Payload.begin(),
                                    Plan.Entries[Plan.MetaIndex].Payload.end())
                      : std::string();
  Plan.DebugJson = Plan.DebugIndex == size_t(-1)
                       ? std::string()
                       : std::string(Plan.Entries[Plan.DebugIndex].Payload.begin(),
                                     Plan.Entries[Plan.DebugIndex].Payload.end());
  return true;
}

bool packPlan(const LayoutPlan &Plan, const ModuleSpec &Spec,
              std::vector<uint8_t> &Out, std::string &Err) {
  Out.assign(static_cast<size_t>(Plan.FileSize), 0);
  static const uint8_t Magic[8] = {'K', 'G', 'P', 'U', 'M', 'O', 'D', 0};
  std::memcpy(Out.data(), Magic, 8);
  wr16(Out, 8, Major);
  wr16(Out, 10, Minor);
  wr16(Out, 12, static_cast<uint16_t>(HeaderSize));
  wr16(Out, 14, static_cast<uint16_t>(EntrySize));
  wr32(Out, 16, static_cast<uint32_t>(Plan.Entries.size()));
  wr32(Out, 20, AbiVersion);
  wr32(Out, 24, IsaVersion);
  wr32(Out, 28, Spec.LayoutId);
  wr64(Out, 32, Plan.FileSize);
  wr64(Out, 40, Plan.DirOffset);
  wr64(Out, 48, Plan.StringOffset);
  wr64(Out, 56, Plan.StringSize);

  // Build the string table deterministically from entry offsets.
  std::vector<uint8_t> StringBytes(Plan.StringSize, 0);
  for (const BuiltEntry &E : Plan.Entries) {
    if (E.NameOffset + E.NameLength > StringBytes.size()) {
      Err = "internal string table overflow";
      return false;
    }
    std::memcpy(StringBytes.data() + E.NameOffset, E.Name.data(),
                E.NameLength);
  }
  std::memcpy(Out.data() + Plan.StringOffset, StringBytes.data(),
              StringBytes.size());

  for (size_t I = 0; I < Plan.Entries.size(); ++I) {
    const BuiltEntry &E = Plan.Entries[I];
    size_t Base = static_cast<size_t>(Plan.DirOffset + I * EntrySize);
    wr32(Out, Base + 0, E.NameOffset);
    wr32(Out, Base + 4, E.NameLength);
    wr16(Out, Base + 8, E.Kind);
    wr16(Out, Base + 10, E.Flags);
    wr32(Out, Base + 12, E.Alignment);
    wr64(Out, Base + 16, E.Offset);
    wr64(Out, Base + 24, E.Size);
    wr64(Out, Base + 32, E.MemSize);
    wr16(Out, Base + 40, E.Warps);
    wr16(Out, Base + 42, E.Regs);
    wr32(Out, Base + 44, E.Threads);
    wr32(Out, Base + 48, E.Smem);
    wr32(Out, Base + 52, E.Features);
    wr32(Out, Base + 56, E.Extra);
    wr32(Out, Base + 60, E.Aux);
    if (!E.Payload.empty()) {
      if (E.Offset + E.Payload.size() > Out.size()) {
        Err = "internal payload overflow";
        return false;
      }
      std::memcpy(Out.data() + E.Offset, E.Payload.data(), E.Payload.size());
    }
  }
  return true;
}

} // namespace

std::string canonicalMetadataJson(const ModuleSpec &Spec) {
  LayoutPlan Plan;
  std::string Err;
  if (!buildPlan(Spec, Plan, Err))
    return std::string();
  return Plan.MetaJson;
}

bool packKgmod(const ModuleSpec &Spec, std::vector<uint8_t> &Out,
               std::string &Err) {
  LayoutPlan Plan;
  if (!buildPlan(Spec, Plan, Err))
    return false;
  return packPlan(Plan, Spec, Out, Err);
}

bool sha256Hex(ArrayRef<uint8_t> Data, std::string &Hex) {
  Hex = shaHex(Data);
  return true;
}

bool parseKgmod(ArrayRef<uint8_t> Bytes, ParsedImage &Out, std::string &Err,
                bool VerifyCode) {
  Out = ParsedImage();
  Out.Base = Bytes.data();
  Out.FileSize = Bytes.size();
  if (Bytes.size() < HeaderSize) {
    Err = "kgmod: image is shorter than the 64-byte header";
    return false;
  }
  const uint8_t *Image = Bytes.data();
  static const uint8_t Magic[8] = {'K', 'G', 'P', 'U', 'M', 'O', 'D', 0};
  if (std::memcmp(Image, Magic, 8) != 0) {
    Err = "kgmod: bad magic (expected KGPUMOD\\0)";
    return false;
  }
  Out.Major = rd16(Image + 8);
  Out.Minor = rd16(Image + 10);
  Out.HeaderSizeField = rd16(Image + 12);
  Out.EntrySizeField = rd16(Image + 14);
  Out.EntryCount = rd32(Image + 16);
  Out.Abi = rd32(Image + 20);
  Out.Isa = rd32(Image + 24);
  Out.LayoutId = rd32(Image + 28);
  uint64_t FileSize = rd64(Image + 32);
  Out.DirOffset = rd64(Image + 40);
  Out.StringOffset = rd64(Image + 48);
  Out.StringSize = rd64(Image + 56);
  if (Out.HeaderSizeField != HeaderSize || Out.EntrySizeField != EntrySize) {
    Err = "kgmod: ABI mismatch in header_size/entry_size";
    return false;
  }
  if (Out.Major != Major || Out.Minor > Minor) {
    Err = "kgmod: unsupported container major/minor version";
    return false;
  }
  if (Out.Abi != AbiVersion || Out.Isa != IsaVersion) {
    Err = "kgmod: ABI/ISA version mismatch";
    return false;
  }
  if (FileSize != Bytes.size()) {
    Err = "kgmod: truncated or mis-sized file (file_size mismatch)";
    return false;
  }
  if (Out.EntryCount == 0 || Out.EntryCount > MaxEntries) {
    Err = "kgmod: entry_count outside valid range";
    return false;
  }
  uint64_t DirBytes = 0;
  if (!checkedMul(Out.EntryCount, EntrySize, DirBytes)) {
    Err = "kgmod: directory size overflow";
    return false;
  }
  uint64_t DirEnd = 0;
  uint64_t StringEnd = 0;
  if (Out.DirOffset < HeaderSize || Out.DirOffset > FileSize ||
      !checkedAdd(Out.DirOffset, DirBytes, DirEnd) || DirEnd > FileSize) {
    Err = "kgmod: directory out of bounds";
    return false;
  }
  if (Out.StringOffset < HeaderSize || Out.StringSize > 16ull * 1024 * 1024 ||
      Out.StringOffset > FileSize ||
      !checkedAdd(Out.StringOffset, Out.StringSize, StringEnd) ||
      StringEnd > FileSize) {
    Err = "kgmod: string table out of bounds";
    return false;
  }
  if (rangesOverlap(0, HeaderSize, Out.DirOffset, DirEnd) ||
      rangesOverlap(0, HeaderSize, Out.StringOffset, StringEnd) ||
      rangesOverlap(Out.DirOffset, DirEnd, Out.StringOffset, StringEnd)) {
    Err = "kgmod: overlapping segments in header/directory/string table";
    return false;
  }

  struct Raw {
    ParsedEntry E;
    bool HasPayload = false;
  };
  std::vector<Raw> Entries;
  Entries.reserve(Out.EntryCount);
  for (uint32_t I = 0; I < Out.EntryCount; ++I) {
    const uint8_t *P = Image + Out.DirOffset + uint64_t(I) * EntrySize;
    Raw R;
    ParsedEntry &E = R.E;
    E.Index = I;
    E.NameOffset = rd32(P + 0);
    E.NameLength = rd32(P + 4);
    E.Kind = rd16(P + 8);
    E.Flags = rd16(P + 10);
    E.Alignment = rd32(P + 12);
    E.Offset = rd64(P + 16);
    E.Size = rd64(P + 24);
    E.MemSize = rd64(P + 32);
    E.Warps = rd16(P + 40);
    E.Regs = rd16(P + 42);
    E.Threads = rd32(P + 44);
    E.Smem = rd32(P + 48);
    E.Features = rd32(P + 52);
    E.Extra = rd32(P + 56);
    E.Aux = rd32(P + 60);
    if (E.Kind < KindCode || E.Kind > KindDebug) {
      Err = "kgmod: entry has invalid kind";
      return false;
    }
    if (E.Flags & ~(FlagMain | FlagWritable | FlagTls)) {
      Err = "kgmod: entry has unsupported flags";
      return false;
    }
    if (E.Flags & FlagTls) {
      Err = "kgmod: TLS entries are not supported";
      return false;
    }
    if (E.NameLength == 0 || E.NameLength > MaxString) {
      Err = "kgmod: entry has invalid name length";
      return false;
    }
    uint64_t NameEnd = 0;
    if (E.NameOffset >= Out.StringSize ||
        !checkedAdd(E.NameOffset, E.NameLength, NameEnd) ||
        NameEnd > Out.StringSize) {
      Err = "kgmod: entry name out of string table bounds";
      return false;
    }
    const uint8_t *NameBytes = Image + Out.StringOffset + E.NameOffset;
    if (std::memchr(NameBytes, 0, E.NameLength) != nullptr) {
      Err = "kgmod: entry name contains embedded NUL";
      return false;
    }
    for (uint32_t J = 0; J < E.NameLength; ++J) {
      uint8_t C = NameBytes[J];
      if (C < 0x20 || C == 0x7f) {
        Err = "kgmod: entry name contains control characters";
        return false;
      }
    }
    E.Name.assign(reinterpret_cast<const char *>(NameBytes), E.NameLength);
    if (E.Alignment == 0)
      E.Alignment = 1;
    if (!isPow2(E.Alignment) || E.Alignment > 65536) {
      Err = "kgmod: entry alignment is not a valid power of two";
      return false;
    }
    Entries.push_back(std::move(R));
  }

  for (size_t I = 0; I < Entries.size(); ++I) {
    Raw &R = Entries[I];
    ParsedEntry &E = R.E;
    switch (E.Kind) {
    case KindCode:
      if (E.Size == 0 || (E.Size % 8) != 0 || E.Size > CodeSpan ||
          E.Alignment < 8 || (E.Offset % E.Alignment) != 0 ||
          (E.Offset % 8) != 0) {
        Err = "kgmod: invalid code entry size/alignment";
        return false;
      }
      R.HasPayload = true;
      break;
    case KindRodata:
    case KindData:
      if (E.MemSize == 0 || E.Size == 0 || E.Size > E.MemSize ||
          (E.Kind == KindRodata && (E.Flags & FlagWritable) != 0)) {
        Err = "kgmod: invalid rodata/data entry";
        return false;
      }
      R.HasPayload = true;
      break;
    case KindBss:
      if (E.Size != 0 || E.MemSize == 0) {
        Err = "kgmod: invalid bss entry";
        return false;
      }
      break;
    case KindArgs:
      if (E.Size == 0 || (E.Size % 16) != 0) {
        Err = "kgmod: invalid args entry size";
        return false;
      }
      R.HasPayload = true;
      break;
    case KindDigest:
      if (E.Size != 32) {
        Err = "kgmod: digest entry must be 32 bytes";
        return false;
      }
      R.HasPayload = true;
      break;
    case KindDebug:
      R.HasPayload = E.Size != 0;
      break;
    default:
      Err = "kgmod: invalid entry kind";
      return false;
    }
    if (R.HasPayload) {
      uint64_t End = 0;
      if (E.Offset < HeaderSize || E.Offset > FileSize ||
          !checkedAdd(E.Offset, E.Size, End) || End > FileSize) {
        Err = "kgmod: payload segment out of bounds";
        return false;
      }
      if (rangesOverlap(E.Offset, End, 0, HeaderSize) ||
          rangesOverlap(E.Offset, End, Out.DirOffset, DirEnd) ||
          rangesOverlap(E.Offset, End, Out.StringOffset, StringEnd)) {
        Err = "kgmod: payload overlaps header, directory or string table";
        return false;
      }
      for (size_t J = 0; J < I; ++J) {
        if (!Entries[J].HasPayload)
          continue;
        uint64_t OtherEnd = Entries[J].E.Offset + Entries[J].E.Size;
        if (rangesOverlap(E.Offset, End, Entries[J].E.Offset, OtherEnd)) {
          Err = "kgmod: payload segments overlap";
          return false;
        }
      }
    }
  }

  std::unordered_set<std::string> FunctionNames;
  std::unordered_set<std::string> GlobalNames;
  for (const Raw &R : Entries) {
    const ParsedEntry &E = R.E;
    if (E.Kind == KindCode) {
      if (!FunctionNames.insert(E.Name).second) {
        Err = "kgmod: duplicate function entry '" + E.Name + "'";
        return false;
      }
    } else if (E.Kind == KindRodata || E.Kind == KindData ||
               E.Kind == KindBss) {
      if (!GlobalNames.insert(E.Name).second) {
        Err = "kgmod: duplicate global entry '" + E.Name + "'";
        return false;
      }
    }
  }
  for (const std::string &Name : GlobalNames) {
    if (FunctionNames.count(Name)) {
      Err = "kgmod: symbol '" + Name + "' is both a function and a global";
      return false;
    }
  }
  if (FunctionNames.empty()) {
    Err = "kgmod: image has no function entries";
    return false;
  }

  std::unordered_map<uint32_t, uint32_t> ArgsForCode;
  std::unordered_set<uint32_t> UsedArgs;
  for (uint32_t I = 0; I < Entries.size(); ++I) {
    const ParsedEntry &E = Entries[I].E;
    if (E.Kind != KindCode)
      continue;
    int ArgsIndex = -1;
    if (E.Aux != AuxNone) {
      if (E.Aux >= Entries.size() || Entries[E.Aux].E.Kind != KindArgs) {
        Err = "kgmod: code entry aux does not reference an args entry";
        return false;
      }
      ArgsIndex = static_cast<int>(E.Aux);
    } else {
      for (uint32_t J = 0; J < Entries.size(); ++J) {
        if (Entries[J].E.Kind == KindArgs && Entries[J].E.Name == E.Name) {
          if (ArgsIndex != -1) {
            Err = "kgmod: ambiguous args entries for '" + E.Name + "'";
            return false;
          }
          ArgsIndex = static_cast<int>(J);
        }
      }
    }
    if (ArgsIndex >= 0) {
      if (!UsedArgs.insert(static_cast<uint32_t>(ArgsIndex)).second) {
        Err = "kgmod: args entry referenced more than once";
        return false;
      }
      ArgsForCode[I] = static_cast<uint32_t>(ArgsIndex);
    }
  }
  for (uint32_t I = 0; I < Entries.size(); ++I) {
    if (Entries[I].E.Kind == KindArgs && !UsedArgs.count(I)) {
      Err = "kgmod: orphan args entry";
      return false;
    }
  }

  Out.Entries.clear();
  Out.Entries.reserve(Entries.size());
  Out.HasDebug = false;
  Out.HasMeta = false;

  for (uint32_t I = 0; I < Entries.size(); ++I) {
    ParsedEntry E = Entries[I].E;
    if (E.Kind == KindCode) {
      uint32_t DynAlign = E.Extra & 0xFFFFu;
      if (DynAlign == 0)
        DynAlign = 64;
      uint32_t Hidden = (E.Extra >> 16) & 0xFFFFu;
      if (E.Warps < 1 || E.Warps > 8) {
        Err = "kgmod: invalid warp count in code entry '" + E.Name + "'";
        return false;
      }
      if (E.Features & ~0x7u) {
        Err = "kgmod: invalid/unsupported feature bits in entry '" + E.Name +
              "'";
        return false;
      }
      uint32_t Blocks = std::max<uint32_t>(1, (E.Regs + 7u) / 8u);
      if (Blocks > 16 || E.Warps * Blocks > 64) {
        Err = "kgmod: register resources exceed limits in entry '" + E.Name +
              "'";
        return false;
      }
      if (E.Threads < 1 || E.Threads > E.Warps * 32u || E.Threads > 256u ||
          (E.Threads + 31u) / 32u != E.Warps) {
        Err = "kgmod: inconsistent thread count in entry '" + E.Name + "'";
        return false;
      }
      if (E.Smem > 131072u || (E.Smem & 63u) != 0) {
        Err = "kgmod: invalid shared memory size in entry '" + E.Name + "'";
        return false;
      }
      if (DynAlign < 64 || !isPow2(DynAlign) || DynAlign > 65536) {
        Err = "kgmod: invalid dynamic alignment in entry '" + E.Name + "'";
        return false;
      }
      if (Hidden > 3) {
        Err = "kgmod: hidden parameter words exceed limit in entry '" +
              E.Name + "'";
        return false;
      }
      E.DynamicAlign = DynAlign;
      E.HiddenWords = Hidden;
      uint32_t VisibleWords = 0;
      auto ArgIt = ArgsForCode.find(I);
      if (ArgIt != ArgsForCode.end()) {
        const ParsedEntry &AE = Entries[ArgIt->second].E;
        if (AE.Size > MaxArgs * 16u) {
          Err = "kgmod: too many argument descriptors";
          return false;
        }
        uint64_t Count = AE.Size / 16;
        uint32_t Words = 0;
        for (uint64_t A = 0; A < Count; ++A) {
          const uint8_t *P = Image + AE.Offset + A * 16;
          uint32_t Kind = rd32(P + 0);
          uint32_t AW = rd32(P + 4);
          uint32_t Flags = rd32(P + 8);
          uint32_t Reserved = rd32(P + 12);
          if (Kind > ArgBytes) {
            Err = "kgmod: invalid argument kind in entry '" + E.Name + "'";
            return false;
          }
          if (Kind == ArgBytes) {
            Err = "kgmod: BYTES arguments are not supported";
            return false;
          }
          if (Reserved != 0 ||
              (Flags & ~(ArgFlagPointer | ArgFlagConst | ArgFlagHidden))) {
            Err = "kgmod: invalid argument flags/reserved field";
            return false;
          }
          uint32_t Expected = expectedArgWords(Kind);
          if (AW != Expected) {
            Err = "kgmod: argument word count mismatch";
            return false;
          }
          if (Kind == ArgU64 || Kind == ArgS64) {
            if ((Words & 1u) != 0) {
              if (Words >= 1020u) {
                Err = "kgmod: parameter alignment exceeds window";
                return false;
              }
              ++Words;
            }
          }
          if (AW > 1020u - Words) {
            Err = "kgmod: parameter block exceeds 1020 words";
            return false;
          }
          Words += AW;
          E.Args.push_back({Kind, AW, Flags});
        }
        VisibleWords = Words;
      }
      if (static_cast<uint64_t>(VisibleWords) + Hidden > 1020u) {
        Err = "kgmod: visible and hidden parameters exceed 1020 words";
        return false;
      }
      E.VisibleWords = VisibleWords;
      E.TotalWords = VisibleWords + Hidden;
    }
    if (E.Kind == KindDebug) {
      if (E.Name == ".debug") {
        Out.HasDebug = true;
        Out.DebugJson.assign(
            reinterpret_cast<const char *>(Image + E.Offset),
            static_cast<size_t>(E.Size));
      }
      if (E.Name == ".kgpu.meta") {
        Out.HasMeta = true;
        Out.MetaJson.assign(reinterpret_cast<const char *>(Image + E.Offset),
                            static_cast<size_t>(E.Size));
      }
    }
    Out.Entries.push_back(std::move(E));
  }

  uint64_t GlobalsTotal = 0;
  for (const ParsedEntry &E : Out.Entries) {
    if (E.Kind != KindRodata && E.Kind != KindData && E.Kind != KindBss)
      continue;
    uint64_t Aligned = alignUp(GlobalsTotal, E.Alignment);
    uint64_t End = 0;
    if (Aligned < GlobalsTotal || !checkedAdd(Aligned, E.MemSize, End) ||
        End > HeapSpan) {
      Err = "kgmod: module globals exceed heap span";
      return false;
    }
    GlobalsTotal = End;
  }

  // Verify digest entries.
  std::unordered_set<std::string> DigestNames;
  auto regionHash = [&](uint64_t Off, uint64_t Size) {
    return llvm::SHA256::hash(ArrayRef<uint8_t>(Image + Off,
                                                static_cast<size_t>(Size)));
  };
  for (const ParsedEntry &E : Out.Entries) {
    if (E.Kind != KindDigest)
      continue;
    if (!DigestNames.insert(E.Name).second) {
      Err = "kgmod: duplicate digest entry for '" + E.Name + "'";
      return false;
    }
    std::array<uint8_t, 32> Expected{};
    std::memcpy(Expected.data(), Image + E.Offset, 32);
    bool Targeted = false;
    bool Matched = false;
    for (const ParsedEntry &T : Out.Entries) {
      if (T.Name != E.Name)
        continue;
      if (T.Kind == KindCode ||
          ((T.Kind == KindRodata || T.Kind == KindData) && T.Size != 0)) {
        Targeted = true;
        Matched = regionHash(T.Offset, T.Size) == Expected;
        break;
      }
    }
    if (!Targeted) {
      std::vector<uint8_t> Concat;
      for (const ParsedEntry &T : Out.Entries) {
        if (T.Kind != KindCode)
          continue;
        const uint8_t *P = Image + T.Offset;
        Concat.insert(Concat.end(), P, P + T.Size);
      }
      llvm::SHA256 CodeHash;
      if (!Concat.empty())
        CodeHash.update(ArrayRef<uint8_t>(Concat));
      if (CodeHash.final() == Expected)
        Matched = true;
      if (!Matched) {
        llvm::SHA256 AllHash;
        for (const ParsedEntry &T : Out.Entries) {
          if (T.Kind != KindCode && T.Kind != KindRodata && T.Kind != KindData)
            continue;
          if (T.Size != 0)
            AllHash.update(ArrayRef<uint8_t>(Image + T.Offset,
                                             static_cast<size_t>(T.Size)));
        }
        if (AllHash.final() == Expected)
          Matched = true;
      }
      if (!Matched) {
        std::vector<uint8_t> Copy(Image, Image + Bytes.size());
        std::memset(Copy.data() + E.Offset, 0, 32);
        if (llvm::SHA256::hash(ArrayRef<uint8_t>(Copy)) == Expected)
          Matched = true;
      }
    }
    if (!Matched) {
      Err = "kgmod: digest mismatch for '" + E.Name + "'";
      return false;
    }
  }

  if (VerifyCode) {
    for (const ParsedEntry &E : Out.Entries) {
      if (E.Kind != KindCode)
        continue;
      std::string CodeErr;
      if (!KGPU::verifyImage(
              ArrayRef<uint8_t>(Image + E.Offset,
                                static_cast<size_t>(E.Size)),
              CodeErr)) {
        Err = "kgmod: code verification failed for '" + E.Name + "': " +
              CodeErr;
        return false;
      }
    }
  }
  return true;
}

bool verifyKgmod(ArrayRef<uint8_t> Bytes, ParsedImage &Out, std::string &Err) {
  if (!parseKgmod(Bytes, Out, Err, /*VerifyCode=*/true))
    return false;
  if (!Out.HasMeta)
    return true;
  auto Parsed = json::parse(Out.MetaJson);
  if (!Parsed) {
    Err = "kgmod: malformed .kgpu.meta JSON";
    return false;
  }
  auto *Obj = Parsed->getAsObject();
  if (!Obj) {
    Err = "kgmod: .kgpu.meta is not a JSON object";
    return false;
  }
  if (auto S = Obj->getString("schema"))
    if (*S != "kgpu.module.v1") {
      Err = "kgmod: unsupported metadata schema '" + S->str() + "'";
      return false;
    }
  if (auto L = Obj->getInteger("layout_id"))
    if (static_cast<uint32_t>(*L) != Out.LayoutId) {
      Err = "kgmod: metadata layout_id mismatch";
      return false;
    }
  if (auto *Entries = Obj->getArray("entries")) {
    std::vector<const ParsedEntry *> Code;
    for (const ParsedEntry &E : Out.Entries)
      if (E.Kind == KindCode)
        Code.push_back(&E);
    if (Entries->size() != Code.size()) {
      Err = "kgmod: metadata entry count mismatch";
      return false;
    }
    size_t I = 0;
    for (auto &V : *Entries) {
      auto *EO = V.getAsObject();
      if (!EO) {
        Err = "kgmod: malformed metadata entry";
        return false;
      }
      auto Sym = EO->getString("symbol");
      auto Off = EO->getInteger("code_offset");
      auto Sz = EO->getInteger("code_size");
      if (!Sym || !Off || !Sz || *Sym != Code[I]->Name ||
          static_cast<uint64_t>(*Off) != Code[I]->Offset ||
          static_cast<uint64_t>(*Sz) != Code[I]->Size) {
        Err = "kgmod: metadata code entry mismatch";
        return false;
      }
      ++I;
    }
  }
  if (auto *Globals = Obj->getArray("globals")) {
    std::vector<const ParsedEntry *> Glob;
    for (const ParsedEntry &E : Out.Entries)
      if (E.Kind == KindRodata || E.Kind == KindData || E.Kind == KindBss)
        Glob.push_back(&E);
    if (Globals->size() != Glob.size()) {
      Err = "kgmod: metadata global count mismatch";
      return false;
    }
    size_t I = 0;
    for (auto &V : *Globals) {
      auto *GO = V.getAsObject();
      if (!GO) {
        Err = "kgmod: malformed metadata global";
        return false;
      }
      auto Sym = GO->getString("symbol");
      auto Off = GO->getInteger("offset");
      auto Sz = GO->getInteger("mem_size");
      if (!Sym || !Off || !Sz || *Sym != Glob[I]->Name ||
          static_cast<uint64_t>(*Off) != Glob[I]->Offset ||
          static_cast<uint64_t>(*Sz) != Glob[I]->MemSize) {
        Err = "kgmod: metadata global entry mismatch";
        return false;
      }
      ++I;
    }
  }
  return true;
}

} // namespace kgpukgmod
