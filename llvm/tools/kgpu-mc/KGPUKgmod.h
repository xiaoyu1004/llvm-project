//===-- KGPUKgmod.h - kgmod v1 container support -----------------*- C++ -*-===//
//
// Shared kgmod v1 packing, strict parsing, verification and metadata helpers.
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_TOOLS_KGPU_MC_KGPUKGMOD_H
#define LLVM_TOOLS_KGPU_MC_KGPUKGMOD_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <string>
#include <vector>

namespace kgpukgmod {

enum Kind : uint16_t {
  KindCode = 1,
  KindRodata = 2,
  KindData = 3,
  KindBss = 4,
  KindArgs = 5,
  KindDigest = 6,
  KindDebug = 7,
};

enum EntryFlags : uint16_t {
  FlagMain = 0x1,
  FlagWritable = 0x2,
  FlagTls = 0x4,
};

enum ArgKind : uint32_t {
  ArgU8 = 0,
  ArgS8 = 1,
  ArgU16 = 2,
  ArgS16 = 3,
  ArgU32 = 4,
  ArgS32 = 5,
  ArgU64 = 6,
  ArgS64 = 7,
  ArgF32 = 8,
  ArgBool = 9,
  ArgPtr = 10,
  ArgBytes = 11,
};

constexpr uint32_t ArgFlagPointer = 0x1;
constexpr uint32_t ArgFlagConst = 0x2;
constexpr uint32_t ArgFlagHidden = 0x4;
constexpr uint32_t AuxNone = 0xFFFFFFFFu;
constexpr uint32_t HeaderSize = 64;
constexpr uint32_t EntrySize = 64;
constexpr uint32_t MaxEntries = 256;
constexpr uint32_t MaxString = 4096;
constexpr uint32_t MaxArgs = 64;
constexpr uint32_t Major = 1;
constexpr uint32_t Minor = 0;
constexpr uint32_t AbiVersion = 1;
constexpr uint32_t IsaVersion = 1;
constexpr uint64_t CodeBegin = 0x00010000ull;
constexpr uint64_t CodeEnd = 0x01000000ull;
constexpr uint64_t HeapBegin = 0x01000000ull;
constexpr uint64_t HeapEnd = 0xFF800000ull;
constexpr uint64_t HeapSpan = HeapEnd - HeapBegin;
constexpr uint64_t CodeSpan = CodeEnd - CodeBegin;

struct ArgSpec {
  uint32_t Kind = ArgU32;
  uint32_t Words = 0; // 0 means derive from kind
  uint32_t Flags = 0;
};

struct EntrySpec {
  std::string Name;
  std::vector<uint8_t> Code;
  uint32_t Warps = 2;
  uint32_t Regs = 8;
  uint32_t Threads = 64;
  uint32_t Smem = 0;
  uint32_t Features = 0;
  uint32_t DynamicAlign = 64;
  uint32_t HiddenWords = 0;
  uint16_t Flags = FlagMain;
  std::vector<ArgSpec> Args;
};

struct GlobalSpec {
  std::string Name;
  uint16_t Kind = KindData;
  std::vector<uint8_t> Data;
  uint64_t MemSize = 0;
  uint32_t Alignment = 8;
  uint16_t Flags = FlagWritable;
};

struct ModuleSpec {
  uint32_t LayoutId = 7;
  std::string Abi = "kgpu-abi-v1";
  std::string Isa = "kisa-v1";
  std::string Cpu = "kgpu-v1";
  std::string FpMode = "native";
  std::vector<std::string> Features;
  std::vector<EntrySpec> Entries;
  std::vector<GlobalSpec> Globals;
  bool IncludeDebug = true;
  bool HasFixedBlock = false;
  uint32_t FixedBlockX = 0;
  uint32_t FixedBlockY = 0;
  uint32_t FixedBlockZ = 0;
  std::string DebugSourceJson;
};

struct ParsedArg {
  uint32_t Kind = 0;
  uint32_t Words = 0;
  uint32_t Flags = 0;
};

struct ParsedEntry {
  uint32_t Index = 0;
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
  // Derived for CODE entries.
  uint32_t VisibleWords = 0;
  uint32_t TotalWords = 0;
  uint32_t DynamicAlign = 64;
  uint32_t HiddenWords = 0;
  std::vector<ParsedArg> Args;
};

struct ParsedImage {
  const uint8_t *Base = nullptr;
  uint64_t FileSize = 0;
  uint16_t Major = 0;
  uint16_t Minor = 0;
  uint16_t HeaderSizeField = 0;
  uint16_t EntrySizeField = 0;
  uint32_t EntryCount = 0;
  uint32_t Abi = 0;
  uint32_t Isa = 0;
  uint32_t LayoutId = 0;
  uint64_t DirOffset = 0;
  uint64_t StringOffset = 0;
  uint64_t StringSize = 0;
  std::vector<ParsedEntry> Entries;
  std::string MetaJson;
  std::string DebugJson;
  bool HasDebug = false;
  bool HasMeta = false;
};

const char *kindName(uint16_t Kind);
const char *argKindName(uint32_t Kind);

std::string canonicalMetadataJson(const ModuleSpec &Spec);
bool packKgmod(const ModuleSpec &Spec, std::vector<uint8_t> &Out,
               std::string &Err);
bool parseKgmod(llvm::ArrayRef<uint8_t> Bytes, ParsedImage &Out,
                std::string &Err, bool VerifyCode);
bool verifyKgmod(llvm::ArrayRef<uint8_t> Bytes, ParsedImage &Out,
                 std::string &Err);
bool sha256Hex(llvm::ArrayRef<uint8_t> Data, std::string &Hex);

} // namespace kgpukgmod

#endif
