//===-- kgpu-verify.cpp - Independent K-ISA verifier / control scheduler --===//

#include "KGPURawAssembler.h"
#include "MCTargetDesc/KGPUControl.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdio>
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
