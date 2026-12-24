//===-- kgpu-mc.cpp - Raw K-ISA assembler / exact disassembler -----------===//

#include "KGPURawAssembler.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

static cl::opt<std::string> InputFilename(cl::Positional,
                                          cl::desc("<input file>"),
                                          cl::init("-"));
static cl::opt<std::string> OutputFilename("o", cl::desc("Output filename"),
                                           cl::value_desc("filename"),
                                           cl::init("-"));
static cl::opt<bool> ExactMode("exact",
                               cl::desc("Require explicit control blocks"),
                               cl::init(false));
static cl::opt<bool> Disassemble("disassemble",
                                 cl::desc("Disassemble a raw image to exact KASM"),
                                 cl::init(false));

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "KGPU raw machine code tools\n");

  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOrErr =
      MemoryBuffer::getFileOrSTDIN(InputFilename);
  if (!BufOrErr) {
    errs() << "kgpu-mc: " << InputFilename << ": "
           << BufOrErr.getError().message() << "\n";
    return 1;
  }
  StringRef Input = BufOrErr->get()->getBuffer();
  std::string Err;
  std::string TextOut;
  std::vector<uint8_t> RawOut;

  if (Disassemble) {
    if (!kgpumc::disassembleExact(
            ArrayRef<uint8_t>(reinterpret_cast<const uint8_t *>(Input.data()),
                              Input.size()),
            TextOut, Err)) {
      errs() << "kgpu-mc: " << Err << "\n";
      return 1;
    }
    std::error_code EC;
    ToolOutputFile Out(OutputFilename, EC, sys::fs::OF_None);
    if (EC) {
      errs() << "kgpu-mc: " << EC.message() << "\n";
      return 1;
    }
    Out.os() << TextOut;
    Out.keep();
    return 0;
  }

  if (!kgpumc::assembleToRaw(Input, ExactMode, RawOut, Err)) {
    if (!Err.empty())
      errs() << Err;
    if (Err.empty() || Err.back() != '\n')
      errs() << "\n";
    return 1;
  }
  std::error_code EC;
  ToolOutputFile Out(OutputFilename, EC, sys::fs::OF_None);
  if (EC) {
    errs() << "kgpu-mc: " << EC.message() << "\n";
    return 1;
  }
  Out.os().write(reinterpret_cast<const char *>(RawOut.data()), RawOut.size());
  Out.keep();
  return 0;
}
