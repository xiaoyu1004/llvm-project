//===-- KGPURawAssembler.cpp - Raw K-ISA assembler/disassembler ---------===//

#include "KGPURawAssembler.h"
#include "MCTargetDesc/KGPUControl.h"
#include "MCTargetDesc/KGPUInstCodec.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAssembler.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCFixup.h"
#include "llvm/MC/MCFragment.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCObjectStreamer.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSection.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/MCValue.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include <algorithm>
#include <cctype>
#include <map>
#include <cctype>

using namespace llvm;

extern "C" void LLVMInitializeKGPUTargetInfo();
extern "C" void LLVMInitializeKGPUTargetMC();
extern "C" void LLVMInitializeKGPUAsmParser();

namespace {

class KGPURawStreamer : public MCObjectStreamer {
public:
  KGPURawStreamer(MCContext &Ctx, std::unique_ptr<MCAsmBackend> TAB,
                  std::unique_ptr<MCObjectWriter> OW,
                  std::unique_ptr<MCCodeEmitter> Emitter)
      : MCObjectStreamer(Ctx, std::move(TAB), std::move(OW),
                         std::move(Emitter)) {}

  void emitInstToData(const MCInst &Inst,
                      const MCSubtargetInfo &STI) override {
    MCAssembler &Assembler = getAssembler();
    MCDataFragment *DF = getOrCreateDataFragment(&STI);
    size_t FixupStartIndex = DF->getFixups().size();
    size_t CodeOffset = DF->getContents().size();
    Assembler.getEmitter().encodeInstruction(Inst, DF->getContents(),
                                             DF->getFixups(), STI);
    auto Fixups = MutableArrayRef(DF->getFixups()).slice(FixupStartIndex);
    for (auto &Fixup : Fixups)
      Fixup.setOffset(Fixup.getOffset() + CodeOffset);
    DF->setHasInstructions(STI);
  }

  void initSections(bool /*NoExecStack*/,
                    const MCSubtargetInfo & /*STI*/) override {
    MCSection *Text = getContext().getObjectFileInfo()->getTextSection();
    if (!Text) {
      getContext().reportError(SMLoc(), "KGPU raw streamer has no .text section");
      return;
    }
    switchSection(Text);
  }

  bool emitSymbolAttribute(MCSymbol *Symbol, MCSymbolAttr /*Attribute*/) override {
    getAssembler().registerSymbol(*Symbol);
    return true;
  }

  void emitCommonSymbol(MCSymbol * /*Symbol*/, uint64_t /*Size*/,
                        Align /*ByteAlignment*/) override {
    getContext().reportError(
        SMLoc(), "common symbols are not allowed in a raw K-ISA image");
  }

  void emitZerofill(MCSection * /*Section*/, MCSymbol * /*Symbol*/,
                    uint64_t /*Size*/, Align /*ByteAlignment*/,
                    SMLoc Loc) override {
    getContext().reportError(
        Loc, "zero-fill storage is not allowed in a raw K-ISA image");
  }
};

class KGPURawObjectWriter : public MCObjectWriter {
  raw_ostream &OS;

public:
  explicit KGPURawObjectWriter(raw_ostream &OS) : OS(OS) {}

  void recordRelocation(MCAssembler &Asm, const MCFragment * /*Fragment*/,
                        const MCFixup &Fixup, MCValue Target,
                        uint64_t & /*FixedValue*/) override {
    std::string Name;
    if (const MCSymbolRefExpr *A = Target.getSymA())
      Name = A->getSymbol().getName().str();
    Asm.getContext().reportError(
        Fixup.getLoc(),
        "unresolved relocation" + (Name.empty() ? std::string() : " to '" + Name + "'") +
            " (external symbols are not allowed in a raw K-ISA image)");
  }

  uint64_t writeObject(MCAssembler &Asm) override {
    uint64_t Start = OS.tell();
    const MCSection *Text =
        Asm.getContext().getObjectFileInfo()->getTextSection();
    if (!Text)
      return 0;
    for (MCSection &Sec : Asm) {
      if (&Sec != Text) {
        uint64_t Sz = Asm.getSectionFileSize(Sec);
        if (Sz != 0)
          Asm.getContext().reportError(
              SMLoc(), "non-empty section '" + Sec.getName() +
                           "' is not allowed in a raw K-ISA image");
      }
    }
    Asm.writeSectionData(OS, Text);
    return OS.tell() - Start;
  }
};

static std::string trimCopy(StringRef S) {
  return S.trim().str();
}

static bool isDirectiveLine(StringRef S) {
  return !S.empty() && S.front() == '.';
}

static bool isLabelOnlyLine(StringRef S) {
  return !S.empty() && S.back() == ':';
}

// Preprocess KASM text for the generic MC lexer: move leading exact control
// blocks to the end of the instruction (parseKasmLine accepts both forms),
// strip // comments, and validate exact-mode requirement before parsing.
static bool preprocessText(StringRef Text, bool RequireControl,
                           std::string &Out, std::string &Err) {
  Out.clear();
  size_t Pos = 0;
  unsigned LineNo = 0;
  while (Pos <= Text.size()) {
    size_t Eol = Text.find('\n', Pos);
    StringRef Raw = (Eol == StringRef::npos)
                        ? Text.drop_front(Pos)
                        : Text.slice(Pos, Eol);
    ++LineNo;
    if (!Raw.empty() && Raw.back() == '\r')
      Raw = Raw.drop_back();
    size_t Comment = Raw.find("//");
    if (Comment != StringRef::npos)
      Raw = Raw.slice(0, Comment);
    std::string T = trimCopy(Raw);
    if (T.empty()) {
      Out += "\n";
      if (Eol == StringRef::npos)
        break;
      Pos = Eol + 1;
      continue;
    }
    bool HadControl = false;
    if (T.front() == '[') {
      size_t Close = T.find(']');
      if (Close == std::string::npos) {
        Err = "line " + std::to_string(LineNo) +
              ": unterminated control block";
        return false;
      }
      std::string Ctrl = T.substr(0, Close + 1);
      std::string Rest = trimCopy(StringRef(T).drop_front(Close + 1));
      if (Rest.empty()) {
        Err = "line " + std::to_string(LineNo) +
              ": control block without instruction";
        return false;
      }
      T = Rest + " " + Ctrl;
      HadControl = true;
    } else {
      size_t Open = T.rfind('[');
      if (Open != std::string::npos && T.back() == ']') {
        StringRef Inner = StringRef(T).slice(Open + 1, T.size() - 1);
        if (Inner.contains('='))
          HadControl = true;
      }
    }
    if (RequireControl && !isDirectiveLine(T) && !isLabelOnlyLine(T) &&
        !HadControl) {
      Err = "line " + std::to_string(LineNo) +
            ": exact mode requires an explicit control block";
      return false;
    }
    // The generic MC lexer does not accept '@!P' as a leading identifier.
    // Move the negation after the register; parseKasmLine accepts both forms.
    if (T.size() > 2 && T[0] == '@' && T[1] == '!') {
      size_t Ws = T.find_first_of(" \t");
      if (Ws != std::string::npos) {
        std::string Guard = T.substr(2, Ws - 2);
        std::string Rest = trimCopy(StringRef(T).drop_front(Ws));
        T = "@" + Guard + "! " + Rest;
      }
    }
    Out += T;
    Out += "\n";
    if (Eol == StringRef::npos)
      break;
    Pos = Eol + 1;
  }
  return true;
}

static void diagHandler(const SMDiagnostic &D, void *Ctx) {
  auto *Out = static_cast<std::string *>(Ctx);
  raw_string_ostream OS(*Out);
  D.print("kgpu-mc", OS, false);
  OS.flush();
}

} // namespace

bool kgpumc::assembleToRaw(StringRef Text, bool RequireControl,
                           std::vector<uint8_t> &Out, std::string &Err) {
  Err.clear();
  Out.clear();
  std::string Processed;
  if (!preprocessText(Text, RequireControl, Processed, Err))
    return false;

  LLVMInitializeKGPUTargetInfo();
  LLVMInitializeKGPUTargetMC();
  LLVMInitializeKGPUAsmParser();

  std::string TargetErr;
  const Target *TheTarget =
      TargetRegistry::lookupTarget("kgpu-unknown-none", TargetErr);
  if (!TheTarget) {
    Err = "unable to look up kgpu target: " + TargetErr;
    return false;
  }
  Triple TheTriple("kgpu-unknown-none");
  MCTargetOptions MCOptions;
  std::unique_ptr<MCRegisterInfo> MRI(
      TheTarget->createMCRegInfo(TheTriple.str()));
  std::unique_ptr<MCAsmInfo> MAI(
      TheTarget->createMCAsmInfo(*MRI, TheTriple.str(), MCOptions));
  std::unique_ptr<MCSubtargetInfo> STI(
      TheTarget->createMCSubtargetInfo(TheTriple.str(), "kgpu-v1", ""));
  std::unique_ptr<MCInstrInfo> MCII(TheTarget->createMCInstrInfo());
  if (!MRI || !MAI || !STI || !MCII) {
    Err = "unable to initialize KGPU MC components";
    return false;
  }

  SourceMgr SrcMgr;
  SrcMgr.setDiagHandler(diagHandler, &Err);
  ErrorOr<std::unique_ptr<MemoryBuffer>> Buf =
      MemoryBuffer::getMemBufferCopy(Processed, "<kgpu-mc>");
  if (!Buf) {
    Err = "unable to create input buffer";
    return false;
  }
  SrcMgr.AddNewSourceBuffer(std::move(*Buf), SMLoc());

  MCContext Ctx(TheTriple, MAI.get(), MRI.get(), STI.get(), &SrcMgr,
                &MCOptions);
  std::unique_ptr<MCObjectFileInfo> MOFI(
      TheTarget->createMCObjectFileInfo(Ctx, /*PIC=*/false));
  Ctx.setObjectFileInfo(MOFI.get());

  std::unique_ptr<MCCodeEmitter> CE(TheTarget->createMCCodeEmitter(*MCII, Ctx));
  std::unique_ptr<MCAsmBackend> MAB(
      TheTarget->createMCAsmBackend(*STI, *MRI, MCOptions));
  if (!CE || !MAB) {
    Err = "unable to create KGPU MC encoder/backend";
    return false;
  }
  SmallString<0> Buffer;
  raw_svector_ostream OS(Buffer);
  auto Writer = std::make_unique<KGPURawObjectWriter>(OS);
  KGPURawStreamer Str(Ctx, std::move(MAB), std::move(Writer), std::move(CE));
  std::unique_ptr<MCAsmParser> Parser(createMCAsmParser(SrcMgr, Ctx, Str, *MAI));
  std::unique_ptr<MCTargetAsmParser> TAP(
      TheTarget->createMCAsmParser(*STI, *Parser, *MCII, MCOptions));
  if (!TAP) {
    Err = "KGPU target does not support assembly parsing";
    return false;
  }
  Parser->setTargetParser(*TAP);
  bool Failed = Parser->Run(/*NoInitialTextSection=*/false);
  if (Failed || Ctx.hadError()) {
    if (Err.empty())
      Err = "assembly failed";
    return false;
  }
  Out.assign(Buffer.begin(), Buffer.end());
  return true;
}

bool kgpumc::disassembleExact(ArrayRef<uint8_t> Bytes, std::string &Out,
                              std::string &Err) {
  Err.clear();
  Out.clear();
  if (Bytes.empty()) {
    Err = "empty raw image";
    return false;
  }
  if (Bytes.size() % 8 != 0) {
    Err = "raw image size " + std::to_string(Bytes.size()) +
          " is not a multiple of 8";
    return false;
  }
  for (size_t I = 0; I < Bytes.size(); I += 8) {
    uint64_t Word = 0;
    for (unsigned J = 0; J < 8; ++J)
      Word |= uint64_t(Bytes[I + J]) << (8 * J);
    KGPU::DecodedInst DI;
    std::string DErr;
    if (!KGPU::decodeWord(Word, DI, DErr)) {
      Err = "instruction " + std::to_string(I / 8) + " at byte " +
            std::to_string(I) + ": invalid encoding (" + DErr + ")";
      return false;
    }
    Out += KGPU::formatInst(DI, /*Exact=*/true);
    Out += "\n";
  }
  return true;
}

namespace {

static bool isLabelToken(StringRef S, std::string &Name) {
  if (S.empty() || S.back() != ':')
    return false;
  StringRef T = S.drop_back();
  if (T.empty())
    return false;
  if (!(std::isalpha(static_cast<unsigned char>(T[0])) || T[0] == '_'))
    return false;
  for (char C : T)
    if (!(std::isalnum(static_cast<unsigned char>(C)) || C == '_'))
      return false;
  Name = T.str();
  return true;
}

} // namespace

bool kgpumc::scheduleKasmText(StringRef Text, std::vector<uint8_t> &RawOut,
                              std::string &ExactKasm, std::string &Err) {
  Err.clear();
  RawOut.clear();
  ExactKasm.clear();
  struct Item {
    enum Kind { Directive, Label, Inst } K = Directive;
    std::string Text;
    int Idx = -1;
  };
  std::vector<Item> Items;
  std::vector<KGPU::DecodedInst> Insts;
  std::map<std::string, int> Labels;
  size_t Pos = 0;
  size_t LineNo = 0;
  while (Pos <= Text.size()) {
    size_t Eol = Text.find('\n', Pos);
    StringRef Raw = (Eol == StringRef::npos) ? Text.drop_front(Pos)
                                             : Text.slice(Pos, Eol);
    ++LineNo;
    if (!Raw.empty() && Raw.back() == '\r')
      Raw = Raw.drop_back();
    std::string T = trimCopy(Raw);
    if (T.empty()) {
      if (Eol == StringRef::npos)
        break;
      Pos = Eol + 1;
      continue;
    }
    if (T[0] == '#' || T[0] == ';' || (T.size() > 1 && T[0] == '/' && T[1] == '/')) {
      if (Eol == StringRef::npos)
        break;
      Pos = Eol + 1;
      continue;
    }
    std::string Label;
    if (isLabelToken(StringRef(T), Label)) {
      if (Labels.count(Label)) {
        Err = "line " + std::to_string(LineNo) + ": duplicate label '" + Label + "'";
        return false;
      }
      Labels[Label] = static_cast<int>(Insts.size());
      Items.push_back(Item{Item::Label, Label + ":", -1});
    } else if (T[0] == '.') {
      Items.push_back(Item{Item::Directive, T, -1});
    } else {
      KGPU::DecodedInst DI;
      std::string PErr;
      if (!KGPU::parseKasmLine(StringRef(T), DI, /*RequireControl=*/false, PErr)) {
        Err = "line " + std::to_string(LineNo) + ": " + PErr;
        return false;
      }
      int Idx = static_cast<int>(Insts.size());
      Insts.push_back(DI);
      Items.push_back(Item{Item::Inst, T, Idx});
    }
    if (Eol == StringRef::npos)
      break;
    Pos = Eol + 1;
  }
  // Resolve branch targets now that all instruction indices are known.
  for (size_t I = 0; I < Insts.size(); ++I) {
    KGPU::DecodedInst &DI = Insts[I];
    if (!DI.HasTargetSymbol)
      continue;
    auto It = Labels.find(DI.TargetSymbol);
    if (It == Labels.end()) {
      Err = "unresolved external symbol '" + DI.TargetSymbol +
            "' in a raw K-ISA image";
      return false;
    }
    int Delta = It->second - static_cast<int>(I);
    DI.Imm24 = static_cast<uint32_t>(Delta) & 0xFFFFFFu;
  }
  KGPU::annotateReuse(Insts);
  KGPU::ScheduleStats Stats;
  if (!KGPU::scheduleControls(Insts, Stats, Err))
    return false;
  std::vector<uint64_t> Words(Insts.size(), 0);
  for (size_t I = 0; I < Insts.size(); ++I) {
    std::string EErr;
    if (!KGPU::encodeWord(Insts[I], Words[I], EErr)) {
      Err = "instruction " + std::to_string(I) + ": " + EErr;
      return false;
    }
  }
  std::string VErr;
  if (!KGPU::verifyImage(llvm::ArrayRef<uint64_t>(Words), VErr)) {
    Err = "C++ raw verifier rejected scheduled image: " + VErr;
    return false;
  }
  for (uint64_t W : Words) {
    for (unsigned B = 0; B < 8; ++B)
      RawOut.push_back(static_cast<uint8_t>((W >> (8 * B)) & 0xFF));
  }
  for (const Item &It : Items) {
    if (It.K == Item::Inst)
      ExactKasm += KGPU::formatInst(Insts[It.Idx], /*Exact=*/true) + "\n";
    else
      ExactKasm += It.Text + "\n";
  }
  return true;
}
