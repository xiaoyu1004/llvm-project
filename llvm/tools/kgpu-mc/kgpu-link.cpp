//===-- kgpu-link.cpp - KGPU device linker and kgmod v1 packer -----------===//

#include "KGPUKgmod.h"
#include "KGPURawAssembler.h"
#include "KGPUIRPasses.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/Archive.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

using namespace llvm;
using namespace kgpukgmod;

extern "C" void LLVMInitializeKGPUTargetInfo();
extern "C" void LLVMInitializeKGPUTarget();
extern "C" void LLVMInitializeKGPUTargetMC();
extern "C" void LLVMInitializeKGPUAsmPrinter();
extern "C" void LLVMInitializeKGPUAsmParser();
extern "C" void LLVMInitializeKGPUDisassembler();
extern "C" void LLVMInitializeX86TargetInfo();
extern "C" void LLVMInitializeX86Target();
extern "C" void LLVMInitializeX86TargetMC();
extern "C" void LLVMInitializeX86AsmPrinter();

static cl::list<std::string> InputFiles(cl::Positional, cl::desc("<inputs>"),
                                        cl::ZeroOrMore);
static cl::opt<std::string> OutputFilename("o", cl::desc("Output kgmod"),
                                           cl::value_desc("module.kgmod"),
                                           cl::init(""));
static cl::list<std::string> EntryOpts(
    "entry", cl::desc("Kernel entry symbol (repeatable)"), cl::ZeroOrMore);
static cl::opt<std::string> CpuOpt("cpu", cl::desc("Target CPU"),
                                   cl::init("kgpu-v1"));
static cl::opt<std::string> FeaturesOpt(
    "features", cl::desc("Comma-separated target feature names"), cl::init(""));
static cl::opt<std::string> FpModeOpt(
    "fp-mode", cl::desc("Expected FP mode: native or strict"), cl::init(""));
static cl::opt<unsigned> LayoutIdOpt("layout-id", cl::desc("ABI layout id"),
                                     cl::init(7));
static cl::opt<bool> NoDebug("no-debug", cl::desc("Omit .debug debug map"),
                             cl::init(false));
static cl::opt<std::string> EmitIR("emit-ll", cl::desc("Emit linked IR"),
                                   cl::value_desc("file"), cl::init(""));
static cl::opt<std::string> EmitKasmDir("emit-kasm-dir",
                                        cl::desc("Emit per-entry KASM"),
                                        cl::value_desc("dir"), cl::init(""));
static cl::opt<std::string> EmitRawDir("emit-raw-dir",
                                       cl::desc("Emit per-entry raw code"),
                                       cl::value_desc("dir"), cl::init(""));
static cl::opt<std::string> EmitMeta("emit-meta",
                                     cl::desc("Emit canonical metadata JSON"),
                                     cl::value_desc("file"), cl::init(""));
static cl::opt<std::string> EmitDebugMap(
    "emit-debug-map", cl::desc("Emit PC-to-source debug map sidecar"),
    cl::value_desc("file"), cl::init(""));
static cl::opt<std::string> EmitHostObj(
    "emit-host-obj",
    cl::desc("Emit host x86-64 registration object embedding the kgmod"),
    cl::value_desc("file"), cl::init(""));
static cl::opt<bool> Verbose("verbose", cl::desc("Verbose diagnostics"),
                             cl::init(false));

static std::vector<std::string> *GLinkErrors = nullptr;

static void linkDiagHandler(const DiagnosticInfo *DI, void *) {
  if (!DI || !GLinkErrors)
    return;
  std::string Msg;
  raw_string_ostream OS(Msg);
  DiagnosticPrinterRawOStream DP(OS);
  DI->print(DP);
  OS.flush();
  GLinkErrors->push_back(Msg);
}

static std::string sanitizeName(StringRef Name) {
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

static bool writeFile(const std::string &Path, ArrayRef<uint8_t> Data,
                      std::string &Err) {
  StringRef Parent = sys::path::parent_path(Path);
  if (!Parent.empty()) {
    std::error_code EC = sys::fs::create_directories(Parent);
    if (EC) {
      Err = "cannot create directory '" + Parent.str() + "': " + EC.message();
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

static bool writeText(const std::string &Path, StringRef Data,
                      std::string &Err) {
  return writeFile(
      Path,
      ArrayRef<uint8_t>(reinterpret_cast<const uint8_t *>(Data.data()),
                        Data.size()),
      Err);
}

static uint64_t alignUp(uint64_t V, uint64_t A) {
  if (A <= 1)
    return V;
  uint64_t R = V % A;
  return R == 0 ? V : V + (A - R);
}

static bool getI32MD(Metadata *MD, uint32_t &Out) {
  auto *CAM = dyn_cast<ConstantAsMetadata>(MD);
  if (!CAM)
    return false;
  auto *CI = dyn_cast<ConstantInt>(CAM->getValue());
  if (!CI || CI->getBitWidth() > 64)
    return false;
  Out = static_cast<uint32_t>(CI->getZExtValue());
  return true;
}

static std::string jsonEscapeLocal(StringRef S) {
  std::string Out;
  Out.reserve(S.size() + 8);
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
      break;
    }
  }
  return Out;
}

struct SourcePC {
  uint32_t MI = 0;
  uint64_t PC = 0;
  std::string File;
  uint32_t Line = 0;
  uint32_t Column = 0;
  std::string Inline;
};

static void parseKasmSourceLoc(StringRef Text, std::vector<SourcePC> &Out) {
  Out.clear();
  std::string File;
  std::string Inline;
  uint32_t Line = 0, Column = 0;
  bool Have = false;
  uint32_t MI = 0;
  size_t Pos = 0;
  while (Pos <= Text.size()) {
    size_t Eol = Text.find('\n', Pos);
    StringRef Raw = (Eol == StringRef::npos) ? Text.drop_front(Pos)
                                             : Text.slice(Pos, Eol);
    Pos = (Eol == StringRef::npos) ? Text.size() + 1 : Eol + 1;
    StringRef T = Raw.trim();
    if (T.empty() || T[0] == '#' || T[0] == ';' || T.starts_with("//"))
      continue;
    if (T.starts_with(".loc ")) {
      StringRef Rest = T.drop_front(5).trim();
      SmallVector<StringRef, 4> Parts;
      Rest.split(Parts, '\t');
      if (Parts.size() >= 3) {
        File = Parts[0].str();
        uint32_t V = 0;
        if (!Parts[1].getAsInteger(10, V))
          Line = V;
        V = 0;
        if (!Parts[2].getAsInteger(10, V))
          Column = V;
        Inline = Parts.size() >= 4 ? Parts[3].str() : std::string();
        Have = true;
      }
      continue;
    }
    if (T.starts_with("."))
      continue;
    if (T.ends_with(":"))
      continue;
    if (Have) {
      SourcePC S;
      S.MI = MI;
      S.PC = uint64_t(MI) * 8u;
      S.File = File;
      S.Line = Line;
      S.Column = Column;
      S.Inline = Inline;
      Out.push_back(std::move(S));
    }
    ++MI;
  }
}

static StringRef getMDStringOrEmpty(Metadata *MD) {
  if (auto *S = dyn_cast<MDString>(MD))
    return S->getString();
  return StringRef();
}

struct ModInfo {
  std::string Display;
  std::unique_ptr<Module> M;
  std::set<std::string> Defin;
  std::set<std::string> Referenced;
  std::map<std::string, std::string> StrongDefs;
};

static void collectConstRefs(Value *V, std::set<std::string> &Refs,
                             std::set<Value *> &Visited) {
  if (!V)
    return;
  if (!Visited.insert(V).second)
    return;
  if (auto *F = dyn_cast<Function>(V)) {
    if (F->isDeclaration()) {
      StringRef N = F->getName();
      if (!F->isIntrinsic() && !N.starts_with("llvm.") && N != "threadIdx")
        Refs.insert(N.str());
    }
    return;
  }
  if (auto *GV = dyn_cast<GlobalVariable>(V)) {
    if (GV->isDeclaration()) {
      StringRef N = GV->getName();
      if (!N.starts_with("llvm.") && N != "threadIdx")
        Refs.insert(N.str());
    }
    return;
  }
  if (auto *C = dyn_cast<Constant>(V)) {
    for (Value *Op : C->operands())
      collectConstRefs(Op, Refs, Visited);
  }
}

static void scanModuleSymbols(Module &M, std::set<std::string> &Defined,
                              std::set<std::string> &Referenced) {
  std::set<Value *> Visited;
  for (GlobalVariable &GV : M.globals()) {
    if (!GV.isDeclaration()) {
      Defined.insert(GV.getName().str());
    } else {
      StringRef N = GV.getName();
      if (!N.starts_with("llvm.") && N != "threadIdx")
        Referenced.insert(N.str());
    }
  }
  for (Function &F : M) {
    if (!F.isDeclaration())
      Defined.insert(F.getName().str());
  }
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    for (Instruction &I : instructions(F)) {
      for (Value *Op : I.operands())
        collectConstRefs(Op, Referenced, Visited);
    }
  }
  for (GlobalVariable &GV : M.globals()) {
    if (GV.isDeclaration() || !GV.hasInitializer())
      continue;
    collectConstRefs(GV.getInitializer(), Referenced, Visited);
  }
  for (const auto &N : Referenced)
    Defined.erase(N);
}

static bool parseModuleFromBuffer(MemoryBufferRef Buf, const std::string &Display,
                                  LLVMContext &Ctx, ModInfo &Out,
                                  std::string &Err) {
  SMDiagnostic Diag;
  std::unique_ptr<Module> M = parseIR(Buf, Diag, Ctx);
  if (!M) {
    std::string Msg;
    raw_string_ostream OS(Msg);
    Diag.print("kgpu-link", OS);
    OS.flush();
    Err = "cannot parse device input '" + Display + "': " + Msg;
    return false;
  }
  Out.Display = Display;
  Out.M = std::move(M);
  scanModuleSymbols(*Out.M, Out.Defin, Out.Referenced);
  for (GlobalValue &GV : Out.M->global_values()) {
    if (GV.isDeclaration())
      continue;
    if (!GV.hasExternalLinkage())
      continue;
    StringRef N = GV.getName();
    if (N.starts_with("llvm.") || N == "threadIdx")
      continue;
    Out.StrongDefs[N.str()] = Display;
  }
  return true;
}

struct ArchiveMember {
  std::string Display;
  ModInfo Info;
  bool Pulled = false;
};

struct ArchiveInput {
  std::string Path;
  std::vector<ArchiveMember> Members;
};

static bool parseArchiveInput(const std::string &Path,
                              const std::vector<uint8_t> &Bytes,
                              LLVMContext &Ctx, ArchiveInput &Out,
                              std::string &Err) {
  Out.Path = Path;
  StringRef BaseName = sys::path::filename(Path);
  MemoryBufferRef Buf(StringRef(reinterpret_cast<const char *>(Bytes.data()),
                                Bytes.size()),
                      BaseName);
  auto ArOr = object::Archive::create(Buf);
  if (!ArOr) {
    Err = "cannot open archive '" + Path + "': " +
          toString(ArOr.takeError());
    return false;
  }
  std::unique_ptr<object::Archive> Ar = std::move(*ArOr);
  Error IterErr = Error::success();
  for (const object::Archive::Child &Child : Ar->children(IterErr)) {
    auto NameOr = Child.getName();
    std::string MemberName =
        NameOr ? NameOr->str() : ("member_" + std::to_string(Out.Members.size()));
    auto MemberBufOr = Child.getMemoryBufferRef();
    if (!MemberBufOr) {
      Err = "cannot read archive member '" + MemberName + "' in '" + Path +
            "': " + toString(MemberBufOr.takeError());
      return false;
    }
    MemoryBufferRef MemberBuf = *MemberBufOr;
    ArchiveMember Member;
    Member.Display =
        BaseName.str() + "(" + sys::path::filename(MemberName).str() + ")";
    if (!parseModuleFromBuffer(MemberBuf, Member.Display, Ctx, Member.Info,
                               Err))
      return false;
    Out.Members.push_back(std::move(Member));
  }
  if (IterErr) {
    Err = "cannot iterate archive '" + Path + "': " + toString(std::move(IterErr));
    return false;
  }
  return true;
}

static bool parseFeaturesString(StringRef Str, std::set<std::string> &Out,
                                std::string &Err) {
  Str = Str.trim();
  if (Str.empty())
    return true;
  SmallVector<StringRef, 8> Parts;
  Str.split(Parts, ',', -1, false);
  for (StringRef Part : Parts) {
    Part = Part.trim();
    if (Part.empty())
      continue;
    if (Part[0] == '+' || Part[0] == '-')
      Part = Part.drop_front();
    if (Part.empty()) {
      Err = "empty target feature name";
      return false;
    }
    if (Part != "tma" && Part != "tmem" && Part != "tcu" &&
        Part != "fedp4" && Part != "fedp8") {
      Err = "unsupported target feature '" + Part.str() + "'";
      return false;
    }
    Out.insert(Part.str());
  }
  if (Out.count("fedp4") && Out.count("fedp8")) {
    Err = "ABI conflict: features +fedp4 and +fedp8 are mutually exclusive";
    return false;
  }
  return true;
}

static bool parseFunctionFeatures(Function &F, std::set<std::string> &Out,
                                  std::string &Err) {
  Attribute FA = F.getFnAttribute("target-features");
  if (!FA.isValid())
    return true;
  if (!FA.isStringAttribute())
    return Err = "ABI conflict: malformed target-features attribute", false;
  StringRef S = FA.getValueAsString();
  SmallVector<StringRef, 8> Parts;
  S.split(Parts, ',', -1, false);
  for (StringRef Part : Parts) {
    Part = Part.trim();
    if (Part.empty())
      continue;
    char Sign = Part[0];
    if (Sign != '+' && Sign != '-') {
      Err = "ABI conflict: malformed target feature token '" + Part.str() + "'";
      return false;
    }
    StringRef Name = Part.drop_front(1);
    if (Name != "tma" && Name != "tmem" && Name != "tcu" &&
        Name != "fedp4" && Name != "fedp8") {
      Err = "ABI conflict: unsupported target feature '" + Name.str() + "'";
      return false;
    }
    if (Sign == '+')
      Out.insert(Name.str());
    else
      Out.erase(Name.str());
  }
  if (Out.count("fedp4") && Out.count("fedp8")) {
    Err = "ABI conflict: features +fedp4 and +fedp8 are mutually exclusive";
    return false;
  }
  return true;
}

static std::string getModuleFpMode(Module &M, std::string &Err) {
  std::string Mode = "native";
  bool Seen = false;
  if (NamedMDNode *NM = M.getNamedMetadata("kgpu.fp_mode")) {
    for (MDNode *N : NM->operands()) {
      if (!N)
        continue;
      bool Found = false;
      for (Metadata *MD : N->operands()) {
        StringRef S = getMDStringOrEmpty(MD);
        if (S == "strict") {
          Mode = "strict";
          Found = true;
        } else if (S == "native") {
          Mode = "native";
          Found = true;
        }
      }
      if (Found)
        Seen = true;
    }
  }
  if (!Seen) {
    if (NamedMDNode *MF = M.getNamedMetadata("llvm.module.flags")) {
      for (MDNode *N : MF->operands()) {
        if (!N || N->getNumOperands() < 3)
          continue;
        StringRef Key = getMDStringOrEmpty(N->getOperand(1));
        if (Key != "kgpu.fp_mode" && Key != "kgpu-fp-mode")
          continue;
        if (auto *CAM = dyn_cast<ConstantAsMetadata>(N->getOperand(2))) {
          if (auto *CI = dyn_cast<ConstantInt>(CAM->getValue())) {
            Mode = CI->isZero() ? "native" : "strict";
            Seen = true;
          }
        } else {
          StringRef Val = getMDStringOrEmpty(N->getOperand(2));
          if (Val == "strict" || Val == "native") {
            Mode = Val.str();
            Seen = true;
          }
        }
      }
    }
  }
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    for (StringRef Name : {"kgpu-fp-mode", "kgpu_fp_mode"}) {
      Attribute A = F.getFnAttribute(Name);
      if (!A.isValid() || !A.isStringAttribute())
        continue;
      StringRef V = A.getValueAsString();
      if (V != "strict" && V != "native") {
        Err = "ABI conflict: invalid function FP mode'" + V.str() + "'";
        return std::string();
      }
      if (V != Mode) {
        Err = "ABI conflict: function FP mode '" + V.str() +
              "' conflicts with module FP mode '" + Mode + "'";
        return std::string();
      }
    }
  }
  return Mode;
}

static bool checkModuleABI(Module &M, const std::string &Display,
                           const std::string &ExpectedDL,
                           const std::string &Cpu,
                           const std::string &RequestedFp,
                           const std::set<std::string> &RequestedFeat,
                           bool HaveRequestedFeat, std::set<std::string> &ModFeat,
                           std::string &ModFp, std::string &Err) {
  if (M.getTargetTriple() != "kgpu-unknown-none") {
    Err = "ABI conflict: TU '" + Display + "' has target triple '" +
          M.getTargetTriple() + "', expected 'kgpu-unknown-none'";
    return false;
  }
  if (M.getDataLayoutStr() != ExpectedDL) {
    Err = "ABI conflict: TU '" + Display +
          "' has incompatible data layout '" + M.getDataLayoutStr() + "'";
    return false;
  }
  ModFeat.clear();
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    Attribute CA = F.getFnAttribute("target-cpu");
    if (!CA.isValid() || !CA.isStringAttribute() ||
        CA.getValueAsString() != Cpu) {
      Err = "ABI conflict: TU '" + Display + "' function '" +
            F.getName().str() + "' targets CPU '" +
            (CA.isValid() && CA.isStringAttribute()
                 ? CA.getValueAsString().str()
                 : std::string("<none>")) +
            "', expected '" + Cpu + "'";
      return false;
    }
    std::set<std::string> Feat;
    if (!parseFunctionFeatures(F, Feat, Err)) {
      Err = "TU '" + Display + "': " + Err;
      return false;
    }
    if (ModFeat.empty())
      ModFeat = Feat;
    else if (ModFeat != Feat) {
      Err = "ABI conflict: TU '" + Display +
            "' mixes different target-features within one module";
      return false;
    }
  }
  if (M.empty() || ModFeat.empty()) {
    bool HasFn = false;
    for (Function &F : M)
      if (!F.isDeclaration())
        HasFn = true;
    if (!HasFn) {
      Err = "ABI conflict: TU '" + Display + "' has no device definitions";
      return false;
    }
  }
  if (HaveRequestedFeat && ModFeat != RequestedFeat) {
    Err = "ABI conflict: TU '" + Display + "' target features differ from "
          "the link feature set";
    return false;
  }
  std::string FpErr;
  ModFp = getModuleFpMode(M, FpErr);
  if (!FpErr.empty()) {
    Err = "TU '" + Display + "': " + FpErr;
    return false;
  }
  if (!RequestedFp.empty() && ModFp != RequestedFp) {
    Err = "ABI conflict: TU '" + Display + "' FP mode '" + ModFp +
          "' differs from requested '" + RequestedFp + "'";
    return false;
  }
  return true;
}

static bool serializeAPInt(const APInt &V, uint64_t Off,
                           std::vector<uint8_t> &Buf) {
  unsigned Bits = V.getBitWidth();
  unsigned Bytes = (Bits + 7) / 8;
  if (Off + Bytes > Buf.size())
    return false;
  for (unsigned I = 0; I < Bytes; ++I)
    Buf[Off + I] = static_cast<uint8_t>((V.lshr(I * 8) & 0xFF).getZExtValue());
  return true;
}

static bool serializeConstant(Constant *C, const DataLayout &DL, uint64_t Off,
                              std::vector<uint8_t> &Buf, std::string &Err) {
  if (isa<ConstantAggregateZero>(C) || isa<UndefValue>(C) ||
      isa<PoisonValue>(C) || isa<ConstantPointerNull>(C))
    return true;
  if (auto *CI = dyn_cast<ConstantInt>(C)) {
    if (!serializeAPInt(CI->getValue(), Off, Buf)) {
      Err = "initializer exceeds global object bounds";
      return false;
    }
    return true;
  }
  if (auto *CF = dyn_cast<ConstantFP>(C)) {
    if (!serializeAPInt(CF->getValueAPF().bitcastToAPInt(), Off, Buf)) {
      Err = "FP initializer exceeds global object bounds";
      return false;
    }
    return true;
  }
  if (auto *CDS = dyn_cast<ConstantDataSequential>(C)) {
    Type *ET = CDS->getElementType();
    uint64_t ES = DL.getTypeAllocSize(ET).getFixedValue();
    for (unsigned I = 0; I < CDS->getNumElements(); ++I) {
      if (!serializeConstant(CDS->getElementAsConstant(I), DL, Off + I * ES,
                             Buf, Err))
        return false;
    }
    return true;
  }
  if (auto *CA = dyn_cast<ConstantArray>(C)) {
    Type *ET = CA->getType()->getElementType();
    uint64_t ES = DL.getTypeAllocSize(ET).getFixedValue();
    for (unsigned I = 0; I < CA->getNumOperands(); ++I) {
      if (!serializeConstant(CA->getOperand(I), DL, Off + I * ES, Buf, Err))
        return false;
    }
    return true;
  }
  if (auto *CV = dyn_cast<ConstantVector>(C)) {
    Type *ET = CV->getType()->getElementType();
    uint64_t ES = DL.getTypeAllocSize(ET).getFixedValue();
    for (unsigned I = 0; I < CV->getNumOperands(); ++I) {
      if (!serializeConstant(CV->getOperand(I), DL, Off + I * ES, Buf, Err))
        return false;
    }
    return true;
  }
  if (auto *CS = dyn_cast<ConstantStruct>(C)) {
    const StructLayout *SL = DL.getStructLayout(CS->getType());
    for (unsigned I = 0; I < CS->getNumOperands(); ++I) {
      if (!serializeConstant(CS->getOperand(I), DL,
                             Off + SL->getElementOffset(I), Buf, Err))
        return false;
    }
    return true;
  }
  Err = "unsupported relocation/pointer initializer in module global";
  return false;
}

static bool isEligibleGlobal(const GlobalVariable &GV) {
  if (GV.isDeclaration())
    return false;
  unsigned AS = GV.getAddressSpace();
  if (AS != 1 && AS != 4)
    return false;
  StringRef Name = GV.getName();
  if (Name.empty() || Name.starts_with("llvm.") || Name == "threadIdx")
    return false;
  if (GV.getSection() == "llvm.metadata")
    return false;
  return true;
}

static uint64_t globalAlignment(const GlobalVariable &GV, const DataLayout &DL) {
  if (GV.getAlign())
    return GV.getAlign()->value();
  uint64_t A = DL.getABITypeAlign(GV.getValueType()).value();
  return A == 0 ? 1 : A;
}

static bool collectModuleGlobals(
    Module &M, std::vector<GlobalSpec> &Globals,
    std::vector<std::pair<std::string, uint64_t>> &Layout, std::string &Err) {
  const DataLayout &DL = M.getDataLayout();
  SmallVector<GlobalVariable *, 16> GVs;
  for (GlobalVariable &GV : M.globals())
    if (isEligibleGlobal(GV))
      GVs.push_back(&GV);
  std::sort(GVs.begin(), GVs.end(),
            [](const GlobalVariable *A, const GlobalVariable *B) {
              return A->getName() < B->getName();
            });
  uint64_t Cursor = 0;
  for (GlobalVariable *GV : GVs) {
    uint64_t Align = globalAlignment(*GV, DL);
    Cursor = alignUp(Cursor, Align);
    uint64_t MemSize =
        DL.getTypeAllocSize(GV->getValueType()).getFixedValue();
    Layout.emplace_back(GV->getName().str(), Cursor);
    GlobalSpec G;
    G.Name = GV->getName().str();
    G.MemSize = MemSize;
    G.Alignment = static_cast<uint32_t>(Align);
    std::vector<uint8_t> Bytes(static_cast<size_t>(MemSize), 0);
    if (GV->hasInitializer()) {
      if (!serializeConstant(GV->getInitializer(), DL, 0, Bytes, Err)) {
        Err = "global '" + G.Name + "': " + Err;
        return false;
      }
    }
    bool AllZero = true;
    for (uint8_t B : Bytes)
      if (B != 0) {
        AllZero = false;
        break;
      }
    if (GV->isConstant()) {
      G.Kind = KindRodata;
      G.Flags = 0;
      G.Data = Bytes;
    } else if (AllZero) {
      G.Kind = KindBss;
      G.Flags = FlagWritable;
    } else {
      G.Kind = KindData;
      G.Flags = FlagWritable;
      G.Data = Bytes;
    }
    Globals.push_back(std::move(G));
    Cursor += MemSize;
  }
  return true;
}

static void collectValueRefs(Value *V, std::set<Function *> &Funcs,
                             std::set<GlobalVariable *> &Globals,
                             std::set<Value *> &Visited) {
  if (!V)
    return;
  if (!Visited.insert(V).second)
    return;
  if (auto *F = dyn_cast<Function>(V)) {
    if (!F->isDeclaration() && !F->isIntrinsic())
      Funcs.insert(F);
    return;
  }
  if (auto *GV = dyn_cast<GlobalVariable>(V)) {
    if (isEligibleGlobal(*GV))
      Globals.insert(GV);
    return;
  }
  if (auto *C = dyn_cast<Constant>(V)) {
    for (Value *Op : C->operands())
      collectValueRefs(Op, Funcs, Globals, Visited);
  }
}

static std::unique_ptr<Module>
cloneAndPruneForEntry(Module &Linked, Function *EntryOrig,
                      const std::string &Symbol, std::string &Err) {
  ValueToValueMapTy VMap;
  std::unique_ptr<Module> Clone = CloneModule(Linked, VMap);
  Function *Entry = Clone->getFunction(Symbol);
  if (!Entry || Entry->isDeclaration()) {
    Err = "internal error: entry function '" + Symbol +
          "' missing from cloned module";
    return nullptr;
  }

  // Remove llvm.used/llvm.compiler.used roots. They keep other kernels and
  // globals alive and reference values we are about to prune.
  for (StringRef Name : {"llvm.used", "llvm.compiler.used"}) {
    if (GlobalVariable *GV = Clone->getGlobalVariable(Name))
      GV->eraseFromParent();
  }

  // Rebuild !kgpu.kernels to only contain this entry.
  NamedMDNode *Kernels = Clone->getNamedMetadata("kgpu.kernels");
  if (!Kernels) {
    Err = "internal error: missing kgpu.kernels metadata after cloning";
    return nullptr;
  }
  MDNode *KeepNode = nullptr;
  for (MDNode *N : Kernels->operands()) {
    if (!N || N->getNumOperands() < 3)
      continue;
    auto *VAM = dyn_cast<ValueAsMetadata>(N->getOperand(2).get());
    if (!VAM)
      continue;
    auto *F = dyn_cast<Function>(VAM->getValue());
    if (F && F->getName() == Entry->getName()) {
      KeepNode = N;
      break;
    }
  }
  if (!KeepNode) {
    Err = "internal error: entry '" + Symbol +
          "' has no kgpu.kernels metadata operand";
    return nullptr;
  }
  Kernels->clearOperands();
  Kernels->addOperand(KeepNode);

  // Compute functions and globals reachable from the entry.
  std::set<Function *> ReachableFuncs;
  std::set<GlobalVariable *> ReachableGlobals;
  std::set<Value *> Visited;
  std::vector<Function *> Worklist;
  Worklist.push_back(Entry);
  ReachableFuncs.insert(Entry);
  for (size_t I = 0; I < Worklist.size(); ++I) {
    Function *F = Worklist[I];
    for (Instruction &Inst : instructions(*F)) {
      for (Value *Op : Inst.operands()) {
        std::set<Function *> NewFuncs;
        collectValueRefs(Op, NewFuncs, ReachableGlobals, Visited);
        for (Function *NF : NewFuncs) {
          if (ReachableFuncs.insert(NF).second)
            Worklist.push_back(NF);
        }
      }
    }
  }

  SmallVector<Function *, 16> DeadFuncs;
  for (Function &F : *Clone) {
    if (F.isDeclaration())
      continue;
    if (!ReachableFuncs.count(&F))
      DeadFuncs.push_back(&F);
  }
  for (Function *F : DeadFuncs)
    F->dropAllReferences();
  for (Function *F : DeadFuncs)
    F->eraseFromParent();

  SmallVector<GlobalVariable *, 16> DeadGlobals;
  for (GlobalVariable &GV : Clone->globals()) {
    if (!isEligibleGlobal(GV))
      continue;
    if (!ReachableGlobals.count(&GV))
      DeadGlobals.push_back(&GV);
  }
  for (GlobalVariable *GV : DeadGlobals) {
    if (!GV->use_empty()) {
      const DataLayout &DL = Clone->getDataLayout();
      std::vector<uint8_t> Zeros(
          static_cast<size_t>(DL.getTypeAllocSize(GV->getValueType())
                                  .getFixedValue()),
          0);
      Type *ByteTy = Type::getInt8Ty(Clone->getContext());
      Constant *ZeroInit = ConstantDataArray::get(
          Clone->getContext(),
          ArrayRef<uint8_t>(Zeros.data(), Zeros.size()));
      Constant *TypedZero = Constant::getNullValue(GV->getType());
      (void)ByteTy;
      GV->replaceAllUsesWith(TypedZero);
      (void)ZeroInit;
    }
    GV->eraseFromParent();
  }
  return Clone;
}

struct KasmDirectives {
  unsigned Warps = 0;
  unsigned Regs = 0;
  unsigned Smem = 0;
  unsigned Hidden = 0;
  unsigned Scratch = 0;
  bool HasWarps = false;
  bool HasRegs = false;
};

static void parseKasmDirectives(StringRef Text, KasmDirectives &Out) {
  SmallVector<StringRef, 128> Lines;
  Text.split(Lines, '\n', -1, false);
  for (StringRef L : Lines) {
    L = L.trim();
    if (L.empty())
      continue;
    if (!L.starts_with("."))
      continue;
    auto ParseNum = [&](StringRef Prefix, unsigned &Val) {
      if (L.starts_with(Prefix)) {
        StringRef Rest = L.drop_front(Prefix.size()).trim();
        Rest.getAsInteger(0, Val);
      }
    };
    ParseNum(".warps ", Out.Warps);
    ParseNum(".regs ", Out.Regs);
    ParseNum(".smem ", Out.Smem);
    ParseNum(".hidden ", Out.Hidden);
    ParseNum(".scratch ", Out.Scratch);
    if (L.starts_with(".warps "))
      Out.HasWarps = true;
    if (L.starts_with(".regs "))
      Out.HasRegs = true;
  }
}

static bool runDevicePipeline(Module &M, TargetMachine &TM, std::string &Err) {
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;
  PassBuilder PB(&TM);
  TM.registerPassBuilderCallbacks(PB);
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  ModulePassManager MPM;
  addKGPUDevicePipeline(MPM, /*EnableOpt=*/true);
  if (GLinkErrors)
    GLinkErrors->clear();
  MPM.run(M, MAM);
  if (GLinkErrors && !GLinkErrors->empty()) {
    Err = GLinkErrors->front();
    GLinkErrors->clear();
    return false;
  }
  if (verifyModule(M, &errs())) {
    Err = "device IR verification failed after optimization";
    return false;
  }
  return true;
}

static bool getEntryArgs(Module &M, Function &F, MDNode *KernelNode,
                         std::vector<ArgSpec> &Args, std::string &Err) {
  uint32_t ArgCount = 0, ParamBytes = 0;
  if (KernelNode->getNumOperands() < 2 ||
      !getI32MD(KernelNode->getOperand(3), ArgCount) ||
      !getI32MD(KernelNode->getOperand(4), ParamBytes)) {
    Err = "malformed kgpu.kernel.v1 metadata for '" + F.getName().str() + "'";
    return false;
  }
  if (KernelNode->getNumOperands() < 5 + ArgCount) {
    Err = "truncated argument metadata for '" + F.getName().str() + "'";
    return false;
  }
  uint32_t WordOffset = 0;
  for (uint32_t I = 0; I < ArgCount; ++I) {
    MDNode *AN = dyn_cast_or_null<MDNode>(KernelNode->getOperand(5 + I));
    if (!AN || AN->getNumOperands() != 6) {
      Err = "malformed argument node in '" + F.getName().str() + "'";
      return false;
    }
    uint32_t Ord = 0, ByteOff = 0, ByteSize = 0, Align = 0, AS = 0;
    if (!getI32MD(AN->getOperand(0), Ord) ||
        !getI32MD(AN->getOperand(2), ByteOff) ||
        !getI32MD(AN->getOperand(3), ByteSize) ||
        !getI32MD(AN->getOperand(4), Align) ||
        !getI32MD(AN->getOperand(5), AS) || Ord != I) {
      Err = "invalid argument metadata in '" + F.getName().str() + "'";
      return false;
    }
    StringRef Kind = getMDStringOrEmpty(AN->getOperand(1));
    ArgSpec A;
    if (Kind == "ptr") {
      if (ByteSize != 4) {
        Err = "pointer argument must be 4 bytes in '" + F.getName().str() + "'";
        return false;
      }
      A.Kind = ArgPtr;
      A.Words = 1;
      A.Flags = ArgFlagPointer | (AS == 4 ? ArgFlagConst : 0);
    } else if (Kind == "f32") {
      if (ByteSize != 4) {
        Err = "unsupported floating argument size in '" + F.getName().str() +
              "'";
        return false;
      }
      A.Kind = ArgF32;
      A.Words = 1;
    } else if (Kind == "bool") {
      A.Kind = ArgBool;
      A.Words = 1;
    } else if (Kind == "s32" || Kind == "u32") {
      if (ByteSize == 8) {
        A.Kind = Kind == "s32" ? ArgS64 : ArgU64;
        A.Words = 2;
      } else if (ByteSize == 4) {
        A.Kind = Kind == "s32" ? ArgS32 : ArgU32;
        A.Words = 1;
      } else {
        Err = "unsupported integer argument size in '" + F.getName().str() +
              "'";
        return false;
      }
    } else {
      Err = "unsupported kernel argument kind '" + Kind.str() + "' in '" +
            F.getName().str() + "'";
      return false;
    }
    if (A.Kind == ArgU64 || A.Kind == ArgS64) {
      if (WordOffset & 1u)
        ++WordOffset;
    }
    if (ByteOff != WordOffset * 4) {
      Err = "ABI conflict: argument " + std::to_string(I) + " byte offset " +
            std::to_string(ByteOff) + " does not match module layout word " +
            std::to_string(WordOffset) + " in '" + F.getName().str() + "'";
      return false;
    }
    WordOffset += A.Words;
    Args.push_back(A);
  }
  if (WordOffset * 4 != ParamBytes) {
    Err = "ABI conflict: parameter block size mismatch in '" +
          F.getName().str() + "'";
    return false;
  }
  return true;
}


static bool emitHostRegistrationObject(StringRef Path,
                                       ArrayRef<uint8_t> Image,
                                       ArrayRef<std::string> EntryNames,
                                       uint32_t LayoutId, std::string &Err) {
  std::string HErr;
  const Target *X86 = TargetRegistry::lookupTarget("x86_64-unknown-linux-gnu",
                                                   HErr);
  if (!X86) {
    Err = "host target lookup failed: " + HErr;
    return false;
  }
  TargetOptions HOpts;
  HOpts.UseInitArray = true;
  std::unique_ptr<TargetMachine> HTM(X86->createTargetMachine(
      "x86_64-unknown-linux-gnu", "x86-64", "", HOpts, Reloc::PIC_,
      CodeModel::Small, CodeGenOptLevel::Default, false));
  if (!HTM) {
    Err = "cannot create host x86-64 target machine";
    return false;
  }
  std::string Digest;
  if (!sha256Hex(Image, Digest))
    return false;
  std::string Id = Digest.substr(0, 16);

  LLVMContext HCtx;
  auto HM = std::make_unique<Module>("kgpu_registration_" + Id, HCtx);
  HM->setTargetTriple("x86_64-unknown-linux-gnu");
  HM->setDataLayout(HTM->createDataLayout());

  Type *I8Ty = Type::getInt8Ty(HCtx);
  Type *I32Ty = Type::getInt32Ty(HCtx);
  Type *I64Ty = Type::getInt64Ty(HCtx);
  PointerType *PtrTy = PointerType::getUnqual(HCtx);
  Type *VoidTy = Type::getVoidTy(HCtx);
  StructType *EntryKeyTy = StructType::create(
      HCtx, {PtrTy, I64Ty, PtrTy, I32Ty, I32Ty, I32Ty, I32Ty},
      "kgpu.entry_key");

  ArrayType *ImageTy = ArrayType::get(I8Ty, Image.size());
  Constant *ImageInit = ConstantDataArray::get(HCtx, Image);
  std::string ImageName = "__kgpu_module_image_" + Id;
  auto *ImageGV = new GlobalVariable(
      *HM, ImageTy, true, GlobalValue::InternalLinkage, ImageInit, ImageName);
  ImageGV->setAlignment(Align(64));
  ImageGV->setUnnamedAddr(GlobalValue::UnnamedAddr::None);

  std::string HandleName = "__kgpu_module_handle_" + Id;
  auto *HandleGV = new GlobalVariable(
      *HM, I64Ty, false, GlobalValue::InternalLinkage,
      ConstantInt::get(I64Ty, 0), HandleName);
  HandleGV->setAlignment(Align(8));

  for (size_t I = 0; I < EntryNames.size(); ++I) {
    const std::string &Sym = EntryNames[I];
    Constant *SymInit = ConstantDataArray::getString(HCtx, Sym, true);
    ArrayType *SymTy = ArrayType::get(I8Ty, Sym.size() + 1);
    std::string SymName = "__kgpu_entry_symbol_" + Id + "_" +
                          std::to_string(I);
    auto *SymGV = new GlobalVariable(
        *HM, SymTy, true, GlobalValue::InternalLinkage, SymInit, SymName);
    SymGV->setAlignment(Align(1));

    Constant *KeyInit = ConstantStruct::get(
        EntryKeyTy,
        {ImageGV, ConstantInt::get(I64Ty, Image.size()), SymGV,
         ConstantInt::get(I32Ty, Sym.size()),
         ConstantInt::get(I32Ty, LayoutId),
         ConstantInt::get(I32Ty, (1u << 16) | 0u),
         ConstantInt::get(I32Ty, 0)});
    std::string KeyName = "__kgpu_entry_key_" + Sym;
    auto *KeyGV = new GlobalVariable(
        *HM, EntryKeyTy, true, GlobalValue::ExternalLinkage, KeyInit, KeyName);
    KeyGV->setVisibility(GlobalValue::HiddenVisibility);
    KeyGV->setAlignment(Align(8));
  }

  FunctionType *RegFTy =
      FunctionType::get(I32Ty, {PtrTy, I64Ty, PtrTy}, false);
  FunctionCallee RegFn =
      HM->getOrInsertFunction("__kgpuRegisterImage", RegFTy);
  FunctionCallee UnregFn = HM->getOrInsertFunction(
      "__kgpuUnregisterImage", FunctionType::get(I32Ty, {I64Ty}, false));

  Function *Ctor = Function::Create(
      FunctionType::get(VoidTy, false), GlobalValue::InternalLinkage,
      "__kgpu_module_ctor_" + Id, HM.get());
  {
    BasicBlock *BB = BasicBlock::Create(HCtx, "entry", Ctor);
    IRBuilder<> B(BB);
    CallInst *Call = B.CreateCall(
        RegFn, {ImageGV, ConstantInt::get(I64Ty, Image.size()), HandleGV});
    Call->setCallingConv(CallingConv::C);
    B.CreateRetVoid();
  }
  Function *Dtor = Function::Create(
      FunctionType::get(VoidTy, {PtrTy}, false),
      GlobalValue::InternalLinkage, "__kgpu_module_dtor_" + Id, HM.get());
  {
    BasicBlock *BB = BasicBlock::Create(HCtx, "entry", Dtor);
    IRBuilder<> B(BB);
    Value *H = B.CreateLoad(I64Ty, HandleGV);
    CallInst *Call = B.CreateCall(UnregFn, {H});
    Call->setCallingConv(CallingConv::C);
    B.CreateRetVoid();
  }

  auto *DsoHandle = new GlobalVariable(
      *HM, I8Ty, false, GlobalValue::ExternalLinkage, nullptr, "__dso_handle");
  DsoHandle->setVisibility(GlobalValue::HiddenVisibility);
  FunctionCallee AtexitFn = HM->getOrInsertFunction(
      "__cxa_atexit", FunctionType::get(I32Ty, {PtrTy, PtrTy, PtrTy}, false));
  {
    BasicBlock &BB = Ctor->getEntryBlock();
    Instruction *Ret = BB.getTerminator();
    IRBuilder<> B(Ret);
    CallInst *Call = B.CreateCall(
        AtexitFn, {Dtor, ConstantPointerNull::get(PtrTy), DsoHandle});
    Call->setCallingConv(CallingConv::C);
  }

  StructType *GuardST = StructType::create(
      HCtx, {I32Ty, PtrTy, PtrTy}, "llvm.global_ctors.entry");
  Constant *GuardEntry = ConstantStruct::get(
      GuardST, {ConstantInt::get(I32Ty, 65535), Ctor,
                ConstantPointerNull::get(PtrTy)});
  ArrayType *GuardAT = ArrayType::get(GuardST, 1);
  auto *GuardGV = new GlobalVariable(
      *HM, GuardAT, false, GlobalValue::AppendingLinkage,
      ConstantArray::get(GuardAT, {GuardEntry}), "llvm.global_ctors");
  GuardGV->setSection("");

  SmallVector<char, 0> Obj;
  raw_svector_ostream OS(Obj);
  legacy::PassManager PM;
  if (HTM->addPassesToEmitFile(PM, OS, nullptr, CodeGenFileType::ObjectFile)) {
    Err = "host object emission is not supported";
    return false;
  }
  PM.run(*HM);
  return writeFile(Path.str(), ArrayRef<uint8_t>(
                                  reinterpret_cast<const uint8_t *>(Obj.data()),
                                  Obj.size()),
                   Err);
}

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);
  cl::ParseCommandLineOptions(
      argc, argv, "KGPU device bitcode linker and kgmod v1 packer\n");
  LLVMInitializeKGPUTargetInfo();
  LLVMInitializeKGPUTarget();
  LLVMInitializeKGPUTargetMC();
  LLVMInitializeKGPUAsmPrinter();
  LLVMInitializeKGPUAsmParser();
  LLVMInitializeKGPUDisassembler();
  LLVMInitializeX86TargetInfo();
  LLVMInitializeX86Target();
  LLVMInitializeX86TargetMC();
  LLVMInitializeX86AsmPrinter();

  if (InputFiles.empty()) {
    errs() << "kgpu-link: no input files\n";
    return 1;
  }
  if (OutputFilename.empty()) {
    errs() << "kgpu-link: missing -o <module.kgmod>\n";
    return 1;
  }
  if (CpuOpt != "kgpu-v1") {
    errs() << "kgpu-link: ABI conflict: unsupported CPU '" << CpuOpt
           << "' (expected 'kgpu-v1')\n";
    return 1;
  }
  std::string Err;

  // Create target machine and expected data layout.
  std::string TargetErr;
  const Target *TheTarget =
      TargetRegistry::lookupTarget("kgpu-unknown-none", TargetErr);
  if (!TheTarget) {
    errs() << "kgpu-link: cannot look up KGPU target: " << TargetErr << "\n";
    return 1;
  }
  Triple TT("kgpu-unknown-none");
  TargetOptions Opts;
  std::unique_ptr<TargetMachine> TM(TheTarget->createTargetMachine(
      TT.str(), CpuOpt, "", Opts, Reloc::Model::Static,
      CodeModel::Model::Small, CodeGenOptLevel::Default, false));
  if (!TM) {
    errs() << "kgpu-link: cannot create KGPU target machine\n";
    return 1;
  }
  std::string ExpectedDL = TM->createDataLayout().getStringRepresentation();

  LLVMContext Ctx;
  GLinkErrors = new std::vector<std::string>();
  Ctx.setDiagnosticHandlerCallBack(linkDiagHandler, nullptr);

  std::vector<ModInfo> Direct;
  std::vector<ArchiveInput> Archives;
  for (const std::string &Path : InputFiles) {
    std::vector<uint8_t> Bytes;
    ErrorOr<std::unique_ptr<MemoryBuffer>> BufOr =
        MemoryBuffer::getFile(Path);
    if (!BufOr) {
      errs() << "kgpu-link: cannot read '" << Path
             << "': " << BufOr.getError().message() << "\n";
      return 1;
    }
    StringRef Data = BufOr->get()->getBuffer();
    bool IsArchive = Data.size() >= 8 && Data.substr(0, 8) == "!<arch>\n";
    if (IsArchive) {
      Bytes.assign(reinterpret_cast<const uint8_t *>(Data.data()),
                   reinterpret_cast<const uint8_t *>(Data.data()) + Data.size());
      ArchiveInput Ar;
      if (!parseArchiveInput(Path, Bytes, Ctx, Ar, Err)) {
        errs() << "kgpu-link: " << Err << "\n";
        return 1;
      }
      Archives.push_back(std::move(Ar));
    } else {
      MemoryBufferRef MBRef(Data, sys::path::filename(Path));
      ModInfo MI;
      if (!parseModuleFromBuffer(MBRef, sys::path::filename(Path).str(), Ctx,
                                 MI, Err)) {
        errs() << "kgpu-link: " << Err << "\n";
        return 1;
      }
      Direct.push_back(std::move(MI));
    }
  }

  // Archive extraction: pull members that define needed symbols until a
  // fixpoint is reached.
  std::set<std::string> Needed;
  std::map<std::string, std::set<std::string>> DeclSources;
  auto AddRefs = [&](const ModInfo &MI) {
    for (const std::string &Sym : MI.Referenced) {
      Needed.insert(Sym);
      DeclSources[Sym].insert(MI.Display);
    }
  };
  for (const ModInfo &MI : Direct)
    AddRefs(MI);
  for (const std::string &E : EntryOpts)
    Needed.insert(E);

  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (ArchiveInput &Ar : Archives) {
      for (ArchiveMember &Mem : Ar.Members) {
        if (Mem.Pulled)
          continue;
        bool DefinesNeeded = false;
        for (const std::string &Sym : Mem.Info.Defin)
          if (Needed.count(Sym)) {
            DefinesNeeded = true;
            break;
          }
        if (!DefinesNeeded)
          continue;
        Mem.Pulled = true;
        Changed = true;
        Needed.insert(Mem.Info.Referenced.begin(), Mem.Info.Referenced.end());
        for (const std::string &Sym : Mem.Info.Referenced)
          DeclSources[Sym].insert(Mem.Info.Display);
      }
    }
  }

  std::vector<ModInfo *> Selected;
  for (ModInfo &MI : Direct)
    Selected.push_back(&MI);
  for (ArchiveInput &Ar : Archives)
    for (ArchiveMember &Mem : Ar.Members)
      if (Mem.Pulled)
        Selected.push_back(&Mem.Info);
  if (Selected.empty()) {
    errs() << "kgpu-link: no device modules selected\n";
    return 1;
  }

  // Feature set setup.
  std::set<std::string> RequestedFeat;
  bool HaveRequestedFeat = false;
  if (!FeaturesOpt.empty()) {
    if (!parseFeaturesString(FeaturesOpt, RequestedFeat, Err)) {
      errs() << "kgpu-link: " << Err << "\n";
      return 1;
    }
    HaveRequestedFeat = true;
  }

  // Check ABI of each module and collect feature set if not explicit.
  std::set<std::string> ModuleFeat;
  std::string ModuleFp;
  bool HaveFp = false;
  for (ModInfo *MI : Selected) {
    std::set<std::string> Feat;
    std::string Fp;
    std::string ABIErr;
    if (!checkModuleABI(*MI->M, MI->Display, ExpectedDL, CpuOpt, FpModeOpt,
                        RequestedFeat, HaveRequestedFeat, Feat, Fp, ABIErr)) {
      errs() << "kgpu-link: " << ABIErr << "\n";
      return 1;
    }
    if (ModuleFeat.empty())
      ModuleFeat = Feat;
    else if (ModuleFeat != Feat) {
      errs() << "kgpu-link: ABI conflict: TU '" << MI->Display
             << "' target features differ from other inputs\n";
      return 1;
    }
    if (!HaveFp) {
      ModuleFp = Fp;
      HaveFp = true;
    } else if (ModuleFp != Fp) {
      errs() << "kgpu-link: ABI conflict: TU '" << MI->Display
             << "' FP mode '" << Fp << "' differs from earlier TU mode '"
             << ModuleFp << "'\n";
      return 1;
    }
  }
  if (!HaveRequestedFeat)
    RequestedFeat = ModuleFeat;
  if (ModuleFp.empty())
    ModuleFp = "native";
  if (!FpModeOpt.empty() && ModuleFp != FpModeOpt) {
    errs() << "kgpu-link: ABI conflict: module FP mode '" << ModuleFp
           << "' differs from requested '" << FpModeOpt << "'\n";
    return 1;
  }

  // Duplicate strong symbol pre-check with provenance.
  std::map<std::string, std::pair<std::string, size_t>> StrongDefs;
  for (size_t Idx = 0; Idx < Selected.size(); ++Idx) {
    ModInfo *MI = Selected[Idx];
    for (const auto &KV : MI->StrongDefs) {
      auto It = StrongDefs.find(KV.first);
      if (It != StrongDefs.end()) {
        errs() << "kgpu-link: duplicate strong symbol '" << KV.first
               << "' defined in '" << It->second.first << "' (#"
               << It->second.second << ") and '" << MI->Display << "' (#"
               << Idx << ")\n";
        return 1;
      }
      StrongDefs[KV.first] = {MI->Display, Idx};
    }
  }

  // Link all selected modules in deterministic input order.
  Module &Dest = *Selected[0]->M;
  Linker L(Dest);
  for (size_t I = 1; I < Selected.size(); ++I) {
    std::string LinkErr;
    if (L.linkInModule(std::move(Selected[I]->M))) {
      errs() << "kgpu-link: link failed while linking TU '"
             << Selected[I]->Display << "'";
      if (I == 0) {
        // unreachable, keep formatting simple
      }
      if (!GLinkErrors->empty()) {
        errs() << ":";
        for (const std::string &E : *GLinkErrors)
          errs() << " " << E;
      }
      errs() << "\n";
      return 1;
    }
  }
  GLinkErrors->clear();

  // Deduplicate kernel metadata merged from multiple TUs.
  NamedMDNode *Kernels = Dest.getNamedMetadata("kgpu.kernels");
  if (!Kernels || Kernels->getNumOperands() == 0) {
    errs() << "kgpu-link: linked module has no !kgpu.kernels metadata\n";
    return 1;
  }
  std::map<std::string, MDNode *> KernelBySymbol;
  for (MDNode *N : Kernels->operands()) {
    if (!N || N->getNumOperands() < 5) {
      errs() << "kgpu-link: malformed !kgpu.kernels operand\n";
      return 1;
    }
    StringRef Version = getMDStringOrEmpty(N->getOperand(0));
    if (Version != "kgpu.kernel.v1") {
      errs() << "kgpu-link: unsupported kernel metadata version '"
             << Version.str() << "'\n";
      return 1;
    }
    auto *VAM = dyn_cast<ValueAsMetadata>(N->getOperand(2).get());
    auto *F = VAM ? dyn_cast<Function>(VAM->getValue()) : nullptr;
    if (!F) {
      errs() << "kgpu-link: kernel metadata has no function operand\n";
      return 1;
    }
    std::string Sym = F->getName().str();
    auto It = KernelBySymbol.find(Sym);
    if (It != KernelBySymbol.end()) {
      std::string S1, S2;
      raw_string_ostream OS1(S1), OS2(S2);
      It->second->print(OS1);
      N->print(OS2);
      if (S1 != S2) {
        errs() << "kgpu-link: ABI conflict: conflicting duplicate kernel "
                  "metadata for '"
               << Sym << "'\n";
        return 1;
      }
      continue;
    }
    KernelBySymbol[Sym] = N;
  }
  Kernels->clearOperands();
  for (const auto &KV : KernelBySymbol)
    Kernels->addOperand(KV.second);

  // Normalize and validate fixed block shape metadata from device TUs.
  bool HasFixedBlock = false;
  uint32_t ShapeX = 0, ShapeY = 0, ShapeZ = 0;
  if (NamedMDNode *ShapeNM = Dest.getNamedMetadata("kgpu.block_shape")) {
    for (MDNode *N : ShapeNM->operands()) {
      if (!N || N->getNumOperands() != 3 ||
          !isa<ConstantAsMetadata>(N->getOperand(0)) ||
          !isa<ConstantAsMetadata>(N->getOperand(1)) ||
          !isa<ConstantAsMetadata>(N->getOperand(2))) {
        errs() << "kgpu-link: malformed !kgpu.block_shape metadata\n";
        return 1;
      }
      uint32_t D[3] = {0, 0, 0};
      for (unsigned I = 0; I != 3; ++I) {
        auto *CI = dyn_cast<ConstantInt>(
            cast<ConstantAsMetadata>(N->getOperand(I))->getValue());
        if (!CI || CI->getBitWidth() != 32 || CI->getZExtValue() < 1 ||
            CI->getZExtValue() > 256) {
          errs() << "kgpu-link: invalid !kgpu.block_shape dimension\n";
          return 1;
        }
        D[I] = static_cast<uint32_t>(CI->getZExtValue());
      }
      if (uint64_t{D[0]} * D[1] * D[2] > 256) {
        errs() << "kgpu-link: !kgpu.block_shape exceeds 256 threads\n";
        return 1;
      }
      if (!HasFixedBlock) {
        ShapeX = D[0];
        ShapeY = D[1];
        ShapeZ = D[2];
        HasFixedBlock = true;
      } else if (ShapeX != D[0] || ShapeY != D[1] || ShapeZ != D[2]) {
        errs() << "kgpu-link: ABI conflict: !kgpu.block_shape differs "
                  "between TUs\n";
        return 1;
      }
    }
    if (HasFixedBlock) {
      ShapeNM->clearOperands();
      Metadata *Ops[] = {
          ConstantAsMetadata::get(
              ConstantInt::get(Type::getInt32Ty(Ctx), ShapeX)),
          ConstantAsMetadata::get(
              ConstantInt::get(Type::getInt32Ty(Ctx), ShapeY)),
          ConstantAsMetadata::get(
              ConstantInt::get(Type::getInt32Ty(Ctx), ShapeZ))};
      ShapeNM->addOperand(MDNode::get(Ctx, Ops));
    }
  }

  // Resolve selected entries.
  struct EntryRef {
    Function *F = nullptr;
    MDNode *Node = nullptr;
  };
  std::vector<EntryRef> Entries;
  if (!EntryOpts.empty()) {
    std::set<std::string> Seen;
    for (const std::string &Req : EntryOpts) {
      if (!Seen.insert(Req).second) {
        errs() << "kgpu-link: duplicate --entry '" << Req << "'\n";
        return 1;
      }
      EntryRef Found;
      for (const auto &KV : KernelBySymbol) {
        Function *F = dyn_cast_or_null<Function>(
            dyn_cast<ValueAsMetadata>(KV.second->getOperand(2).get())
                ? dyn_cast<ValueAsMetadata>(KV.second->getOperand(2).get())
                      ->getValue()
                : nullptr);
        if (!F)
          continue;
        StringRef SourceName = getMDStringOrEmpty(KV.second->getOperand(1));
        if (F->getName() == Req || SourceName == Req) {
          if (Found.F) {
            errs() << "kgpu-link: --entry '" << Req
                   << "' ambiguously matches multiple kernels\n";
            return 1;
          }
          Found = {F, KV.second};
        }
      }
      if (!Found.F) {
        errs() << "kgpu-link: --entry '" << Req
               << "' is not defined by the selected inputs\n";
        return 1;
      }
      Entries.push_back(Found);
    }
  } else {
    for (const auto &KV : KernelBySymbol) {
      auto *VAM = dyn_cast<ValueAsMetadata>(KV.second->getOperand(2).get());
      auto *F = VAM ? dyn_cast<Function>(VAM->getValue()) : nullptr;
      if (F)
        Entries.push_back({F, KV.second});
    }
  }
  std::sort(Entries.begin(), Entries.end(),
            [](const EntryRef &A, const EntryRef &B) {
              return A.F->getName() < B.F->getName();
            });

  // Validate unresolved declarations across all linked definitions.
  std::set<std::string> DefinedSyms;
  for (GlobalValue &GV : Dest.global_values())
    if (!GV.isDeclaration())
      DefinedSyms.insert(GV.getName().str());
  std::set<std::string> Missing;
  std::set<Value *> Visited;
  for (Function &F : Dest) {
    if (F.isDeclaration())
      continue;
    for (Instruction &I : instructions(F)) {
      for (Value *Op : I.operands()) {
        std::set<std::string> Refs;
        collectConstRefs(Op, Refs, Visited);
        for (const std::string &Sym : Refs)
          if (!DefinedSyms.count(Sym))
            Missing.insert(Sym);
      }
    }
  }
  for (GlobalVariable &GV : Dest.globals()) {
    if (GV.isDeclaration() || !GV.hasInitializer())
      continue;
    std::set<std::string> Refs;
    collectConstRefs(GV.getInitializer(), Refs, Visited);
    for (const std::string &Sym : Refs)
      if (!DefinedSyms.count(Sym))
        Missing.insert(Sym);
  }
  if (!Missing.empty()) {
    std::string Sym = *Missing.begin();
    std::ostringstream OS;
    OS << "kgpu-link: undefined symbol '" << Sym << "'";
    auto It = DeclSources.find(Sym);
    if (It != DeclSources.end() && !It->second.empty()) {
      OS << " (referenced by TU '" << *It->second.begin() << "')";
    }
    errs() << OS.str() << "\n";
    return 1;
  }

  // Collect module globals and their deterministic offsets.
  std::vector<GlobalSpec> Globals;
  std::vector<std::pair<std::string, uint64_t>> GlobalLayout;
  if (!collectModuleGlobals(Dest, Globals, GlobalLayout, Err)) {
    errs() << "kgpu-link: " << Err << "\n";
    return 1;
  }
  if (NamedMDNode *Old = Dest.getNamedMetadata("kgpu.global.offsets"))
    Old->eraseFromParent();
  NamedMDNode *OffsetsMD = Dest.getOrInsertNamedMetadata("kgpu.global.offsets");
  for (const auto &KV : GlobalLayout) {
    Metadata *Ops[] = {
        MDString::get(Ctx, KV.first),
        ConstantAsMetadata::get(
            ConstantInt::get(Type::getInt64Ty(Ctx), KV.second))};
    OffsetsMD->addOperand(MDNode::get(Ctx, Ops));
  }

  if (!EmitIR.empty()) {
    std::string IRText;
    raw_string_ostream OS(IRText);
    Dest.print(OS, nullptr);
    OS.flush();
    if (!writeText(EmitIR, IRText, Err)) {
      errs() << "kgpu-link: " << Err << "\n";
      return 1;
    }
  }

  std::set<std::string> FeatSet = RequestedFeat;
  std::vector<std::string> FeatureList(FeatSet.begin(), FeatSet.end());
  std::string FeatureFS;
  for (size_t I = 0; I < FeatureList.size(); ++I) {
    if (I)
      FeatureFS += ",";
    FeatureFS += "+" + FeatureList[I];
  }
  if (FeatureFS != "") {
    TM.reset(TheTarget->createTargetMachine(
        TT.str(), CpuOpt, FeatureFS, Opts, Reloc::Model::Static,
        CodeModel::Model::Small, CodeGenOptLevel::Default, false));
  }

  ModuleSpec Spec;
  Spec.LayoutId = LayoutIdOpt;
  Spec.Abi = "kgpu-abi-v1";
  Spec.Isa = "kisa-v1";
  Spec.Cpu = CpuOpt;
  Spec.FpMode = ModuleFp;
  Spec.Features = FeatureList;
  Spec.Globals = Globals;
  Spec.IncludeDebug = !NoDebug;
  Spec.HasFixedBlock = HasFixedBlock;
  Spec.FixedBlockX = ShapeX;
  Spec.FixedBlockY = ShapeY;
  Spec.FixedBlockZ = ShapeZ;

  if (!EmitKasmDir.empty() || !EmitRawDir.empty()) {
    if (!EmitKasmDir.empty()) {
      std::error_code EC = sys::fs::create_directories(EmitKasmDir);
      if (EC) {
        errs() << "kgpu-link: cannot create " << EmitKasmDir << ": "
               << EC.message() << "\n";
        return 1;
      }
    }
    if (!EmitRawDir.empty()) {
      std::error_code EC = sys::fs::create_directories(EmitRawDir);
      if (EC) {
        errs() << "kgpu-link: cannot create " << EmitRawDir << ": "
               << EC.message() << "\n";
        return 1;
      }
    }
  }

  struct RawEmit {
    std::string Name;
    std::vector<uint8_t> Bytes;
  };
  std::vector<RawEmit> RawEmits;
  struct SourceEntry {
    std::string Symbol;
    std::vector<SourcePC> PCs;
  };
  std::vector<SourceEntry> SourceEntries;

  for (const EntryRef &ER : Entries) {
    Function *F = ER.F;
    std::string Sym = F->getName().str();
    std::vector<ArgSpec> Args;
    if (!getEntryArgs(Dest, *F, ER.Node, Args, Err)) {
      errs() << "kgpu-link: " << Err << "\n";
      return 1;
    }
    uint32_t ArgCount = 0, ParamBytes = 0;
    getI32MD(ER.Node->getOperand(3), ArgCount);
    getI32MD(ER.Node->getOperand(4), ParamBytes);
    (void)ArgCount;

    std::unique_ptr<Module> Clone = cloneAndPruneForEntry(Dest, F, Sym, Err);
    if (!Clone) {
      errs() << "kgpu-link: " << Err << "\n";
      return 1;
    }
    if (!runDevicePipeline(*Clone, *TM, Err)) {
      errs() << "kgpu-link: entry '" << Sym << "': " << Err << "\n";
      return 1;
    }

    SmallString<16384> KasmBuf;
    raw_svector_ostream KasmOS(KasmBuf);
    legacy::PassManager PM;
    if (TM->addPassesToEmitFile(PM, KasmOS, nullptr,
                                CodeGenFileType::AssemblyFile,
                                /*DisableVerify=*/false)) {
      errs() << "kgpu-link: target cannot emit KASM for entry '" << Sym
             << "'\n";
      return 1;
    }
    PM.run(*Clone);
    StringRef KasmText = KasmOS.str();
    std::vector<uint8_t> Raw;
    std::string Exact;
    if (!kgpumc::scheduleKasmText(KasmText, Raw, Exact, Err)) {
      errs() << "kgpu-link: entry '" << Sym << "': " << Err << "\n";
      return 1;
    }
    if (Raw.empty() || Raw.size() % 8 != 0) {
      errs() << "kgpu-link: entry '" << Sym << "' produced invalid code size\n";
      return 1;
    }
    KasmDirectives KD;
    parseKasmDirectives(KasmText, KD);
    if (!KD.HasWarps) {
      errs() << "kgpu-link: entry '" << Sym
             << "' KASM has no .warps directive\n";
      return 1;
    }
    if (!KD.HasRegs) {
      errs() << "kgpu-link: entry '" << Sym
             << "' KASM has no .regs directive\n";
      return 1;
    }
    EntrySpec ES;
    ES.Name = Sym;
    ES.Code = Raw;
    ES.Warps = KD.Warps;
    ES.Regs = KD.Regs;
    ES.Smem = KD.Smem;
    uint32_t Threads = KD.Warps * 32u;
    Attribute MaxT = F->getFnAttribute("kgpu-max-threads");
    if (MaxT.isValid() && MaxT.isStringAttribute()) {
      unsigned V = 0;
      if (!MaxT.getValueAsString().getAsInteger(0, V))
        if (V >= 1 && V <= ES.Warps * 32 && (V + 31) / 32 == ES.Warps)
          Threads = V;
    }
    ES.Threads = Threads;
    ES.HiddenWords = KD.Hidden;
    ES.DynamicAlign = 64;
    ES.Features = HasFixedBlock ? 0x2u : 0u;
    ES.Flags = FlagMain;
    ES.Args = Args;
    if (!NoDebug) {
      SourceEntry SE;
      SE.Symbol = Sym;
      parseKasmSourceLoc(Exact, SE.PCs);
      if (!SE.PCs.empty())
        SourceEntries.push_back(std::move(SE));
    }
    if (ES.HiddenWords == 0 && KD.Scratch > 0) {
      errs() << "kgpu-link: entry '" << Sym
             << "' uses scratch without hidden words\n";
      return 1;
    }
    if (ParamBytes / 4 + ES.HiddenWords > 1020) {
      errs() << "kgpu-link: entry '" << Sym
             << "' exceeds the 1020-word parameter window\n";
      return 1;
    }
    if (Verbose) {
      errs() << "kgpu-link: entry " << Sym << " insts=" << Raw.size() / 8
             << " warps=" << ES.Warps << " regs=" << ES.Regs
             << " smem=" << ES.Smem << " hidden=" << ES.HiddenWords << "\n";
    }
    Spec.Entries.push_back(ES);
    RawEmits.push_back({Sym, Raw});

    std::string San = sanitizeName(Sym);
    if (!EmitKasmDir.empty()) {
      if (!writeText(EmitKasmDir + "/" + San + ".kasm", KasmText, Err)) {
        errs() << "kgpu-link: " << Err << "\n";
        return 1;
      }
    }
    if (!EmitRawDir.empty()) {
      if (!writeFile(EmitRawDir + "/" + San + ".bin", Raw, Err)) {
        errs() << "kgpu-link: " << Err << "\n";
        return 1;
      }
    }
  }

  std::string SourceJson;
  if (!NoDebug && !SourceEntries.empty()) {
    std::ostringstream JS;
    JS << "{\"version\":1,\"entries\":[";
    for (size_t I = 0; I < SourceEntries.size(); ++I) {
      if (I)
        JS << ",";
      JS << "{\"symbol\":\"" << jsonEscapeLocal(SourceEntries[I].Symbol)
         << "\",\"pcs\":[";
      for (size_t P = 0; P < SourceEntries[I].PCs.size(); ++P) {
        const SourcePC &PC = SourceEntries[I].PCs[P];
        if (P)
          JS << ",";
        JS << "{\"entry\":\"" << jsonEscapeLocal(SourceEntries[I].Symbol)
           << "\",\"mi\":" << PC.MI << ",\"pc\":" << PC.PC
           << ",\"file\":\"" << jsonEscapeLocal(PC.File) << "\",\"line\":"
           << PC.Line << ",\"col\":" << PC.Column << ",\"inline\":\""
           << jsonEscapeLocal(PC.Inline) << "\"}";
      }
      JS << "]}";
    }
    JS << "]}";
    SourceJson = JS.str();
    Spec.DebugSourceJson = SourceJson;
  }
  if (!EmitDebugMap.empty()) {
    std::string Map = SourceJson.empty()
                          ? std::string("{\"version\":1,\"entries\":[]}\n")
                          : SourceJson + "\n";
    if (!writeText(EmitDebugMap, Map, Err)) {
      errs() << "kgpu-link: " << Err << "\n";
      return 1;
    }
  }
  if (!EmitMeta.empty()) {
    std::string M = canonicalMetadataJson(Spec);
    if (M.empty()) {
      errs() << "kgpu-link: failed to build canonical metadata\n";
      return 1;
    }
    if (!writeText(EmitMeta, M, Err)) {
      errs() << "kgpu-link: " << Err << "\n";
      return 1;
    }
  }

  std::vector<uint8_t> Out;
  if (!packKgmod(Spec, Out, Err)) {
    errs() << "kgpu-link: " << Err << "\n";
    return 1;
  }
  if (!writeFile(OutputFilename, Out, Err)) {
    errs() << "kgpu-link: " << Err << "\n";
    return 1;
  }
  ParsedImage Checked;
  if (!verifyKgmod(Out, Checked, Err)) {
    errs() << "kgpu-link: internal verification failed: " << Err << "\n";
    return 1;
  }
  if (!EmitHostObj.empty()) {
    std::vector<std::string> EntryNames;
    for (const EntrySpec &E : Spec.Entries)
      EntryNames.push_back(E.Name);
    if (!emitHostRegistrationObject(EmitHostObj, Out, EntryNames,
                                    LayoutIdOpt, Err)) {
      errs() << "kgpu-link: " << Err << "\n";
      return 1;
    }
  }
  return 0;
}
