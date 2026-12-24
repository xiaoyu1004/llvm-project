//===-- kgpu-pack.cpp - kgmod v1 manifest packer / unpacker --------------===//

#include "KGPUKgmod.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

using namespace llvm;
using namespace kgpukgmod;

static cl::opt<std::string> Manifest("manifest", cl::desc("Manifest JSON"),
                                     cl::value_desc("file"), cl::init(""));
static cl::opt<std::string> Unpack("unpack", cl::desc("Unpack module"),
                                   cl::value_desc("module.kgmod"),
                                   cl::init(""));
static cl::opt<std::string> OutDir("out-dir",
                                   cl::desc("Output directory for unpack"),
                                   cl::value_desc("dir"), cl::init(""));
static cl::opt<std::string> OutputFilename("o", cl::desc("Output module"),
                                           cl::value_desc("module.kgmod"),
                                           cl::init(""));

static bool readFile(const std::string &Path, std::vector<uint8_t> &Out,
                     std::string &Err) {
  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOr = MemoryBuffer::getFile(Path);
  if (!BufOr) {
    Err = "cannot read '" + Path + "': " + BufOr.getError().message();
    return false;
  }
  StringRef S = BufOr->get()->getBuffer();
  Out.assign(reinterpret_cast<const uint8_t *>(S.data()),
             reinterpret_cast<const uint8_t *>(S.data()) + S.size());
  return true;
}

static bool writeFile(const std::string &Path, ArrayRef<uint8_t> Data,
                      std::string &Err) {
  StringRef Parent = sys::path::parent_path(Path);
  if (!Parent.empty()) {
    std::error_code EC = sys::fs::create_directories(Parent);
    if (EC) {
      Err = "cannot create output directory '" + Parent.str() +
            "': " + EC.message();
      return false;
    }
  }
  std::error_code EC;
  raw_fd_ostream OS(Path, EC, sys::fs::OF_None);
  if (EC) {
    Err = "cannot write '" + Path + "': " + EC.message();
    return false;
  }
  if (!Data.empty())
    OS.write(reinterpret_cast<const char *>(Data.data()), Data.size());
  OS.close();
  if (OS.has_error()) {
    Err = "write failed for '" + Path + "'";
    return false;
  }
  return true;
}

static std::string sanitize(StringRef Name) {
  std::string Out;
  for (char C : Name) {
    if ((C >= 'a' && C <= 'z') || (C >= 'A' && C <= 'Z') ||
        (C >= '0' && C <= '9') || C == '_' || C == '-' || C == '.')
      Out.push_back(C);
    else
      Out.push_back('_');
  }
  if (Out.empty() || Out == "." || Out == "..")
    Out = "_";
  return Out;
}

static std::string jsonEscape(StringRef S) {
  std::string Out;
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

static bool getUInt(const json::Object &Obj, StringRef Key, uint64_t Default,
                    uint64_t &Out) {
  if (auto *V = Obj.get(Key)) {
    auto I = V->getAsInteger();
    if (!I)
      return false;
    if (*I < 0)
      return false;
    Out = static_cast<uint64_t>(*I);
    return true;
  }
  Out = Default;
  return true;
}

static bool getStringField(const json::Object &Obj, StringRef Key,
                           std::string &Out, bool Required) {
  if (auto S = Obj.getString(Key)) {
    Out = S->str();
    return true;
  }
  return !Required;
}

static bool parseArgKindName(StringRef Name, uint32_t &Out) {
  if (Name == "u8")
    Out = ArgU8;
  else if (Name == "s8")
    Out = ArgS8;
  else if (Name == "u16")
    Out = ArgU16;
  else if (Name == "s16")
    Out = ArgS16;
  else if (Name == "u32")
    Out = ArgU32;
  else if (Name == "s32")
    Out = ArgS32;
  else if (Name == "u64")
    Out = ArgU64;
  else if (Name == "s64")
    Out = ArgS64;
  else if (Name == "f32")
    Out = ArgF32;
  else if (Name == "bool")
    Out = ArgBool;
  else if (Name == "ptr")
    Out = ArgPtr;
  else if (Name == "bytes")
    Out = ArgBytes;
  else
    return false;
  return true;
}

static uint32_t expectedWords(uint32_t Kind) {
  return (Kind == ArgU64 || Kind == ArgS64) ? 2u : 1u;
}

static bool packFromManifest(const std::string &ManifestPath,
                             const std::string &OutPath, std::string &Err) {
  std::vector<uint8_t> Raw;
  if (!readFile(ManifestPath, Raw, Err))
    return false;
  auto Parsed = json::parse(StringRef(
      reinterpret_cast<const char *>(Raw.data()), Raw.size()));
  if (!Parsed) {
    Err = "manifest: invalid JSON: " + toString(Parsed.takeError());
    return false;
  }
  auto *Obj = Parsed->getAsObject();
  if (!Obj) {
    Err = "manifest: top-level must be a JSON object";
    return false;
  }
  ModuleSpec Spec;
  uint64_t V = 0;
  if (!getUInt(*Obj, "layout_id", Spec.LayoutId, V) || V > 0xFFFFFFFFull) {
    Err = "manifest: invalid layout_id";
    return false;
  }
  Spec.LayoutId = static_cast<uint32_t>(V);
  if (!getStringField(*Obj, "abi", Spec.Abi, false) ||
      !getStringField(*Obj, "isa", Spec.Isa, false) ||
      !getStringField(*Obj, "cpu", Spec.Cpu, false) ||
      !getStringField(*Obj, "fp_mode", Spec.FpMode, false)) {
    Err = "manifest: invalid module ABI field";
    return false;
  }
  if (auto *F = Obj->get("features")) {
    auto *FA = F->getAsArray();
    if (!FA) {
      Err = "manifest: features must be an array";
      return false;
    }
    for (auto &Item : *FA) {
      auto S = Item.getAsString();
      if (!S) {
        Err = "manifest: features must contain strings";
        return false;
      }
      Spec.Features.push_back(S->str());
    }
  }
  if (auto B = Obj->getBoolean("include_debug"))
    Spec.IncludeDebug = *B;
  StringRef BaseDir = sys::path::parent_path(ManifestPath);
  auto resolve = [&](StringRef Rel) -> std::string {
    if (Rel.empty())
      return std::string();
    SmallString<256> Path;
    if (sys::path::is_absolute(Rel) || BaseDir.empty())
      Path = Rel;
    else {
      Path = BaseDir;
      sys::path::append(Path, Rel);
    }
    return Path.str().str();
  };

  if (auto *Entries = Obj->getArray("entries")) {
    for (auto &Val : *Entries) {
      auto *EO = Val.getAsObject();
      if (!EO) {
        Err = "manifest: entry must be an object";
        return false;
      }
      EntrySpec E;
      if (!getStringField(*EO, "symbol", E.Name, true)) {
        Err = "manifest: entry missing symbol";
        return false;
      }
      std::string CodePath;
      if (!getStringField(*EO, "code", CodePath, true)) {
        Err = "manifest: entry '" + E.Name + "' missing code file";
        return false;
      }
      if (!readFile(resolve(CodePath), E.Code, Err)) {
        Err = "manifest: entry '" + E.Name + "': " + Err;
        return false;
      }
      auto getU32 = [&](StringRef Key, uint32_t Def, uint32_t &Out) -> bool {
        uint64_t X = 0;
        if (!getUInt(*EO, Key, Def, X) || X > 0xFFFFFFFFull)
          return false;
        Out = static_cast<uint32_t>(X);
        return true;
      };
      if (!getU32("warps", E.Warps, E.Warps) ||
          !getU32("regs", E.Regs, E.Regs) ||
          !getU32("threads", E.Threads, E.Threads) ||
          !getU32("smem", E.Smem, E.Smem) ||
          !getU32("features", E.Features, E.Features) ||
          !getU32("dynamic_align", E.DynamicAlign, E.DynamicAlign) ||
          !getU32("hidden_words", E.HiddenWords, E.HiddenWords)) {
        Err = "manifest: invalid resource field in entry '" + E.Name + "'";
        return false;
      }
      uint64_t Fl = E.Flags;
      if (!getUInt(*EO, "flags", Fl, Fl) || Fl > 0xFFFF)
        return Err = "manifest: invalid flags in entry '" + E.Name + "'", false;
      E.Flags = static_cast<uint16_t>(Fl);
      if (auto *Args = EO->getArray("args")) {
        for (auto &AV : *Args) {
          auto *AO = AV.getAsObject();
          if (!AO) {
            Err = "manifest: arg must be an object";
            return false;
          }
          ArgSpec A;
          uint64_t KindId = 0;
          bool HaveId = false;
          if (auto KI = AO->getInteger("kind_id")) {
            if (*KI < 0 || *KI > ArgBytes)
              return Err = "manifest: invalid arg kind_id", false;
            KindId = static_cast<uint64_t>(*KI);
            HaveId = true;
          }
          std::string KindName;
          if (AO->getString("kind") && !getStringField(*AO, "kind", KindName, false)) {
            return Err = "manifest: invalid arg kind", false;
          }
          if (!KindName.empty()) {
            uint32_t ParsedKind = 0;
            if (!parseArgKindName(KindName, ParsedKind))
              return Err = "manifest: unknown arg kind '" + KindName + "'", false;
            if (HaveId && ParsedKind != KindId)
              return Err = "manifest: arg kind/kind_id disagreement", false;
            A.Kind = ParsedKind;
          } else if (HaveId) {
            A.Kind = static_cast<uint32_t>(KindId);
          } else {
            return Err = "manifest: arg missing kind", false;
          }
          uint64_t Words = 0;
          if (!getUInt(*AO, "words", expectedWords(A.Kind), Words) ||
              Words > 1000)
            return Err = "manifest: invalid arg words", false;
          A.Words = static_cast<uint32_t>(Words);
          uint64_t AFlags = 0;
          if (!getUInt(*AO, "flags", 0, AFlags) || AFlags > 0xFFFF)
            return Err = "manifest: invalid arg flags", false;
          A.Flags = static_cast<uint32_t>(AFlags);
          E.Args.push_back(A);
        }
      }
      Spec.Entries.push_back(std::move(E));
    }
  }
  if (auto *Globals = Obj->getArray("globals")) {
    for (auto &Val : *Globals) {
      auto *GO = Val.getAsObject();
      if (!GO) {
        Err = "manifest: global must be an object";
        return false;
      }
      GlobalSpec G;
      if (!getStringField(*GO, "symbol", G.Name, true)) {
        Err = "manifest: global missing symbol";
        return false;
      }
      std::string Kind;
      if (GO->getString("kind") && !getStringField(*GO, "kind", Kind, false)) {
        Err = "manifest: invalid global kind";
        return false;
      }
      if (Kind.empty() || Kind == "data")
        G.Kind = KindData;
      else if (Kind == "rodata")
        G.Kind = KindRodata;
      else if (Kind == "bss")
        G.Kind = KindBss;
      else {
        Err = "manifest: unknown global kind '" + Kind + "'";
        return false;
      }
      std::string File;
      getStringField(*GO, "file", File, false);
      if (!File.empty()) {
        if (!readFile(resolve(File), G.Data, Err)) {
          Err = "manifest: global '" + G.Name + "': " + Err;
          return false;
        }
      }
      uint64_t X = 0;
      if (!getUInt(*GO, "mem_size", G.Data.size(), X))
        return Err = "manifest: invalid global mem_size", false;
      G.MemSize = X;
      if (!getUInt(*GO, "alignment", 8, X) || X > 65536)
        return Err = "manifest: invalid global alignment", false;
      G.Alignment = static_cast<uint32_t>(X);
      uint64_t DefaultFlags = G.Kind == KindRodata ? 0 : FlagWritable;
      if (!getUInt(*GO, "flags", DefaultFlags, X) || X > 0xFFFF)
        return Err = "manifest: invalid global flags", false;
      G.Flags = static_cast<uint16_t>(X);
      Spec.Globals.push_back(std::move(G));
    }
  }
  std::vector<uint8_t> Out;
  if (!packKgmod(Spec, Out, Err))
    return false;
  return writeFile(OutPath, Out, Err);
}

static bool unpackModule(const std::string &InPath, const std::string &Dir,
                         std::string &Err) {
  std::vector<uint8_t> Bytes;
  if (!readFile(InPath, Bytes, Err))
    return false;
  ParsedImage Image;
  if (!parseKgmod(Bytes, Image, Err, /*VerifyCode=*/false))
    return false;
  std::error_code EC = sys::fs::create_directories(Dir);
  if (EC) {
    Err = "cannot create output directory '" + Dir + "': " + EC.message();
    return false;
  }
  std::string Abi = "kgpu-abi-v1", Isa = "kisa-v1", Cpu = "kgpu-v1",
              FpMode = "native";
  std::vector<std::string> Features;
  if (Image.HasMeta) {
    auto Parsed = json::parse(Image.MetaJson);
    if (Parsed) {
      if (auto *MO = Parsed->getAsObject()) {
        getStringField(*MO, "abi", Abi, false);
        getStringField(*MO, "isa", Isa, false);
        getStringField(*MO, "cpu", Cpu, false);
        getStringField(*MO, "fp_mode", FpMode, false);
        if (auto *FA = MO->getArray("features")) {
          for (auto &Item : *FA)
            if (auto S = Item.getAsString())
              Features.push_back(S->str());
        }
      }
    }
  }
  std::ostringstream Man;
  Man << "{\n  \"layout_id\": " << Image.LayoutId << ",\n"
      << "  \"abi\": \"" << jsonEscape(Abi) << "\",\n"
      << "  \"isa\": \"" << jsonEscape(Isa) << "\",\n"
      << "  \"cpu\": \"" << jsonEscape(Cpu) << "\",\n"
      << "  \"fp_mode\": \"" << jsonEscape(FpMode) << "\",\n"
      << "  \"features\": [";
  for (size_t I = 0; I < Features.size(); ++I) {
    if (I)
      Man << ", ";
    Man << "\"" << jsonEscape(Features[I]) << "\"";
  }
  Man << "],\n  \"include_debug\": " << (Image.HasDebug ? "true" : "false")
      << ",\n  \"entries\": [\n";
  bool First = true;
  for (const ParsedEntry &E : Image.Entries) {
    if (E.Kind != KindCode)
      continue;
    std::string CodeFile =
        "code_" + std::to_string(E.Index) + "_" + sanitize(E.Name) + ".bin";
    if (!writeFile(Dir + "/" + CodeFile,
                   ArrayRef<uint8_t>(Image.Base + E.Offset,
                                     static_cast<size_t>(E.Size)),
                   Err))
      return false;
    if (!First)
      Man << ",\n";
    First = false;
    Man << "    {\"symbol\": \"" << jsonEscape(E.Name) << "\","
        << " \"code\": \"" << CodeFile << "\","
        << " \"warps\": " << E.Warps << ", \"regs\": " << E.Regs
        << ", \"threads\": " << E.Threads << ", \"smem\": " << E.Smem
        << ", \"features\": " << E.Features
        << ", \"dynamic_align\": " << E.DynamicAlign
        << ", \"hidden_words\": " << E.HiddenWords
        << ", \"flags\": " << E.Flags << ", \"args\": [";
    for (size_t A = 0; A < E.Args.size(); ++A) {
      const ParsedArg &Arg = E.Args[A];
      if (A)
        Man << ", ";
      Man << "{\"kind\": \"" << argKindName(Arg.Kind) << "\", \"kind_id\": "
          << Arg.Kind << ", \"words\": " << Arg.Words
          << ", \"flags\": " << Arg.Flags << "}";
    }
    Man << "]}";
  }
  Man << "\n  ],\n  \"globals\": [\n";
  First = true;
  for (const ParsedEntry &E : Image.Entries) {
    if (E.Kind != KindRodata && E.Kind != KindData && E.Kind != KindBss)
      continue;
    if (!First)
      Man << ",\n";
    First = false;
    Man << "    {\"symbol\": \"" << jsonEscape(E.Name) << "\", \"kind\": \""
        << kindName(E.Kind) << "\"";
    if (E.Kind != KindBss) {
      std::string GFile = "global_" + std::to_string(E.Index) + "_" +
                          sanitize(E.Name) + ".bin";
      if (!writeFile(Dir + "/" + GFile,
                     ArrayRef<uint8_t>(Image.Base + E.Offset,
                                       static_cast<size_t>(E.Size)),
                     Err))
        return false;
      Man << ", \"file\": \"" << GFile << "\"";
    }
    Man << ", \"mem_size\": " << E.MemSize
        << ", \"alignment\": " << E.Alignment << ", \"flags\": " << E.Flags
        << "}";
  }
  Man << "\n  ]\n}\n";
  std::string ManText = Man.str();
  return writeFile(Dir + "/manifest.json",
                   ArrayRef<uint8_t>(
                       reinterpret_cast<const uint8_t *>(ManText.data()),
                       ManText.size()),
                   Err);
}

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "KGPU kgmod v1 packer / unpacker\n");
  std::string Err;
  if (!Unpack.empty()) {
    if (OutDir.empty()) {
      errs() << "kgpu-pack: --unpack requires --out-dir\n";
      return 1;
    }
    if (!unpackModule(Unpack, OutDir, Err)) {
      errs() << "kgpu-pack: " << Err << "\n";
      return 1;
    }
    return 0;
  }
  if (Manifest.empty()) {
    errs() << "kgpu-pack: specify --manifest or --unpack\n";
    return 1;
  }
  if (OutputFilename.empty()) {
    errs() << "kgpu-pack: specify -o <module.kgmod>\n";
    return 1;
  }
  if (!packFromManifest(Manifest, OutputFilename, Err)) {
    errs() << "kgpu-pack: " << Err << "\n";
    return 1;
  }
  return 0;
}
