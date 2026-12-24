//===-- kgpu-objdump.cpp - kgmod v1 module inspector ---------------------===//

#include "KGPUKgmod.h"
#include "KGPURawAssembler.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <map>
#include <string>
#include <vector>

using namespace llvm;
using namespace kgpukgmod;

static cl::opt<std::string> InputFilename(cl::Positional,
                                          cl::desc("<module.kgmod>"),
                                          cl::init("-"));
static cl::opt<bool> Disassemble("disassemble", cl::desc("Disassemble code"),
                                 cl::init(false));
static cl::opt<bool> ShowControl("show-control",
                                 cl::desc("Show exact control headers"),
                                 cl::init(false));
static cl::opt<bool> ShowSource("show-source",
                                cl::desc("Annotate disassembly with source map"),
                                cl::init(false));

static cl::opt<bool> Json("json", cl::desc("Print canonical metadata JSON"),
                          cl::init(false));
static cl::opt<bool> SymbolsOnly("symbols", cl::desc("Print registered symbols"),
                                 cl::init(false));
static cl::opt<bool> Verify("verify", cl::desc("Verify code and metadata"),
                            cl::init(false));
static cl::opt<std::string> Extract("extract",
                                    cl::desc("Extract payloads to directory"),
                                    cl::value_desc("dir"), cl::init(""));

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

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);
  cl::ParseCommandLineOptions(argc, argv,
                              "KGPU kgmod v1 object dump and extraction\n");
  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOr =
      MemoryBuffer::getFileOrSTDIN(InputFilename);
  if (!BufOr) {
    errs() << "kgpu-objdump: " << InputFilename << ": "
           << BufOr.getError().message() << "\n";
    return 1;
  }
  ArrayRef<uint8_t> Bytes(
      reinterpret_cast<const uint8_t *>(BufOr->get()->getBufferStart()),
      BufOr->get()->getBufferSize());
  ParsedImage Image;
  std::string Err;
  if (!parseKgmod(Bytes, Image, Err, Verify || Disassemble || ShowControl)) {
    errs() << "kgpu-objdump: " << Err << "\n";
    return 1;
  }
  if (Json) {
    if (!Image.HasMeta) {
      errs() << "kgpu-objdump: module has no .kgpu.meta entry\n";
      return 1;
    }
    outs() << Image.MetaJson;
    if (!Image.MetaJson.empty() && Image.MetaJson.back() != '\n')
      outs() << "\n";
    return 0;
  }
  if (SymbolsOnly) {
    for (const ParsedEntry &E : Image.Entries) {
      if (E.Kind == KindCode)
        outs() << "function " << E.Name << " offset=" << E.Offset
               << " size=" << E.Size << " warps=" << E.Warps
               << " regs=" << E.Regs << " threads=" << E.Threads
               << " smem=" << E.Smem << "\n";
      else if (E.Kind == KindRodata || E.Kind == KindData ||
               E.Kind == KindBss)
        outs() << "global " << E.Name << " kind=" << kindName(E.Kind)
               << " offset=" << E.Offset << " size=" << E.Size
               << " mem_size=" << E.MemSize << " align=" << E.Alignment
               << " flags=" << E.Flags << "\n";
    }
    if (Extract.empty())
      return 0;
  } else {
    outs() << "kgmod v" << Image.Major << "." << Image.Minor
           << " size=" << Image.FileSize << " entries=" << Image.EntryCount
           << " layout_id=" << Image.LayoutId << " abi=" << Image.Abi
           << " isa=" << Image.Isa << "\n";
    for (const ParsedEntry &E : Image.Entries) {
      outs() << "entry[" << E.Index << "] " << kindName(E.Kind) << " name="
             << E.Name << " flags=0x" << Twine::utohexstr(E.Flags)
             << " offset=" << E.Offset << " size=" << E.Size
             << " mem_size=" << E.MemSize << " align=" << E.Alignment;
      if (E.Kind == KindCode) {
        outs() << " warps=" << E.Warps << " regs=" << E.Regs
               << " threads=" << E.Threads << " smem=" << E.Smem
               << " dynamic_align=" << E.DynamicAlign
               << " hidden_words=" << E.HiddenWords
               << " features=" << E.Features
               << " visible_words=" << E.VisibleWords
               << " total_words=" << E.TotalWords << " aux=";
        if (E.Aux == AuxNone)
          outs() << "none";
        else
          outs() << E.Aux;
        outs() << "\n";
        for (size_t I = 0; I < E.Args.size(); ++I) {
          const ParsedArg &A = E.Args[I];
          outs() << "  arg[" << I << "] kind=" << argKindName(A.Kind)
                 << "(" << A.Kind << ") words=" << A.Words
                 << " flags=" << A.Flags << "\n";
        }
      } else {
        outs() << "\n";
      }
    }
    outs() << "symbols:\n";
    for (const ParsedEntry &E : Image.Entries) {
      if (E.Kind == KindCode)
        outs() << "  function " << E.Name << "\n";
      else if (E.Kind == KindRodata || E.Kind == KindData ||
               E.Kind == KindBss)
        outs() << "  global " << E.Name << " (" << kindName(E.Kind) << ")\n";
    }
  }

  if (!Extract.empty()) {
    std::error_code EC = sys::fs::create_directories(Extract);
    if (EC) {
      errs() << "kgpu-objdump: cannot create " << Extract << ": "
             << EC.message() << "\n";
      return 1;
    }
    for (const ParsedEntry &E : Image.Entries) {
      if (E.Size == 0)
        continue;
      std::string Path = Extract + "/" + kindName(E.Kind) + "_" +
                         sanitize(E.Name) + ".bin";
      std::error_code WEC;
      raw_fd_ostream OS(Path, WEC, sys::fs::OF_None);
      if (WEC) {
        errs() << "kgpu-objdump: cannot write " << Path << ": "
               << WEC.message() << "\n";
        return 1;
      }
      OS.write(reinterpret_cast<const char *>(Image.Base + E.Offset),
               E.Size);
      OS.close();
      if (OS.has_error()) {
        errs() << "kgpu-objdump: write failed for " << Path << "\n";
        return 1;
      }
    }
  }

  if (SymbolsOnly)
    return 0;
  struct SourceLoc {
    std::string File;
    int64_t Line = 0;
    int64_t Col = 0;
    std::string Inline;
  };
  std::map<std::string, std::map<int64_t, SourceLoc>> SourceMap;
  if (ShowSource && !Image.DebugJson.empty()) {
    auto Parsed = json::parse(Image.DebugJson);
    if (!Parsed) {
      errs() << "kgpu-objdump: invalid .debug map: "
             << toString(Parsed.takeError()) << "\n";
      return 1;
    }
    if (auto *Root = Parsed->getAsObject()) {
      if (auto *Src = Root->getObject("source")) {
        if (auto *Entries = Src->getArray("entries")) {
          for (const json::Value &EV : *Entries) {
            auto *EO = EV.getAsObject();
            if (!EO)
              continue;
            auto Sym = EO->getString("symbol");
            auto *Pcs = EO->getArray("pcs");
            if (!Sym || !Pcs)
              continue;
            auto &Dst = SourceMap[Sym->str()];
            for (const json::Value &PV : *Pcs) {
              auto *PO = PV.getAsObject();
              if (!PO)
                continue;
              auto Mi = PO->getInteger("mi");
              auto File = PO->getString("file");
              auto Line = PO->getInteger("line");
              auto Col = PO->getInteger("col");
              auto Inline = PO->getString("inline");
              if (!Mi || !File || !Line || !Col)
                continue;
              SourceLoc L;
              L.File = File->str();
              L.Line = *Line;
              L.Col = *Col;
              L.Inline = Inline ? Inline->str() : std::string();
              Dst[*Mi] = std::move(L);
            }
          }
        }
      }
    }
  }
  if (Disassemble || ShowControl || ShowSource) {
    for (const ParsedEntry &E : Image.Entries) {
      if (E.Kind != KindCode)
        continue;
      ArrayRef<uint8_t> Code(Image.Base + E.Offset,
                             static_cast<size_t>(E.Size));
      std::string Kasm;
      std::string DE;
      if (!kgpumc::disassembleExact(Code, Kasm, DE)) {
        errs() << "kgpu-objdump: " << DE << "\n";
        return 1;
      }
      outs() << "--- disassembly " << E.Name << " ---\n";
      if (ShowSource) {
        auto It = SourceMap.find(E.Name);
        int64_t MI = 0;
        size_t Pos = 0;
        while (Pos <= Kasm.size()) {
          size_t Eol = Kasm.find('\n', Pos);
          StringRef Line = (Eol == std::string::npos)
                               ? StringRef(Kasm).drop_front(Pos)
                               : StringRef(Kasm).slice(Pos, Eol);
          Pos = (Eol == std::string::npos) ? Kasm.size() + 1 : Eol + 1;
          StringRef T = Line.trim();
          bool IsInst = !T.empty() && T[0] != '.' && !T.starts_with("//") &&
                        !T.starts_with("#") && !T.starts_with(";") &&
                        !T.ends_with(":");
          if (!IsInst) {
            if (!Line.empty())
              outs() << Line << "\n";
            continue;
          }
          outs() << format_hex_no_prefix(uint64_t(MI) * 8u, 4, false) << "  "
                 << Line;
          if (It != SourceMap.end()) {
            auto PCIt = It->second.find(MI);
            if (PCIt != It->second.end()) {
              outs() << " ; source " << PCIt->second.File << ":"
                     << PCIt->second.Line << ":" << PCIt->second.Col;
              if (!PCIt->second.Inline.empty())
                outs() << " inline=" << PCIt->second.Inline;
            } else {
              outs() << " ; source unavailable";
            }
          } else {
            outs() << " ; source unavailable";
          }
          outs() << "\n";
          ++MI;
        }
        continue;
      }
      outs() << Kasm;
      if (!Kasm.empty() && Kasm.back() != '\n')
        outs() << "\n";
    }
  }
  return 0;
}
