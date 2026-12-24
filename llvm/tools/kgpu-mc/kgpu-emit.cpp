//===-- kgpu-emit.cpp - Emit KASM from llc into a raw K-ISA image --------===//

#include "KGPURawAssembler.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

static cl::opt<std::string> InputFilename(cl::Positional,
                                          cl::desc("<kasm file>"),
                                          cl::init("-"));
static cl::opt<std::string> OutputFilename("o", cl::desc("Output filename"),
                                           cl::value_desc("filename"),
                                           cl::init("-"));
static cl::opt<bool> ExactMode("exact",
                               cl::desc("Require explicit control blocks"),
                               cl::init(false));

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);
  cl::ParseCommandLineOptions(
      argc, argv, "KGPU raw emitter (KASM text -> flat K-ISA image)\n");

  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOrErr =
      MemoryBuffer::getFileOrSTDIN(InputFilename);
  if (!BufOrErr) {
    errs() << "kgpu-emit: " << InputFilename << ": "
           << BufOrErr.getError().message() << "\n";
    return 1;
  }
  std::string Err;
  std::vector<uint8_t> RawOut;
  if (!kgpumc::assembleToRaw(BufOrErr->get()->getBuffer(), ExactMode, RawOut,
                             Err)) {
    if (!Err.empty())
      errs() << Err;
    if (Err.empty() || Err.back() != '\n')
      errs() << "\n";
    return 1;
  }
  std::error_code EC;
  ToolOutputFile Out(OutputFilename, EC, sys::fs::OF_None);
  if (EC) {
    errs() << "kgpu-emit: " << EC.message() << "\n";
    return 1;
  }
  Out.os().write(reinterpret_cast<const char *>(RawOut.data()), RawOut.size());
  Out.keep();
  return 0;
}
