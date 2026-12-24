//===-- kgpu-index.cpp - KGPU device bitcode symbol index ----------------===//

#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include <set>
#include <string>

using namespace llvm;

static cl::opt<std::string> InputFilename(cl::Positional,
                                          cl::desc("<device.bc>"),
                                          cl::Required);

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);
  cl::ParseCommandLineOptions(argc, argv,
                              "KGPU device bitcode index extractor\n");
  LLVMContext Ctx;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseIRFile(InputFilename, Err, Ctx);
  if (!M) {
    Err.print(argv[0], errs());
    return 1;
  }
  std::set<std::string> Entries;
  if (NamedMDNode *Kernels = M->getNamedMetadata("kgpu.kernels")) {
    for (MDNode *N : Kernels->operands()) {
      if (!N || N->getNumOperands() < 3)
        continue;
      if (auto *VAM = dyn_cast<ValueAsMetadata>(N->getOperand(2).get()))
        if (auto *F = dyn_cast<Function>(VAM->getValue()))
          if (!F->isDeclaration())
            Entries.insert(F->getName().str());
    }
  }
  std::set<std::string> Defs;
  std::set<std::string> Refs;
  for (Function &F : *M) {
    if (!F.hasName() || F.isIntrinsic())
      continue;
    if (F.isDeclaration()) {
      Refs.insert(F.getName().str());
    } else if (F.hasExternalLinkage() || F.hasWeakLinkage() ||
               F.hasCommonLinkage() || F.hasLinkOnceLinkage() ||
               F.hasAvailableExternallyLinkage() || F.hasAppendingLinkage()) {
      Defs.insert(F.getName().str());
    }
  }
  for (GlobalVariable &G : M->globals()) {
    if (!G.hasName())
      continue;
    if (G.isDeclaration()) {
      Refs.insert(G.getName().str());
    } else if (G.hasExternalLinkage() || G.hasWeakLinkage() ||
               G.hasCommonLinkage() || G.hasLinkOnceLinkage() ||
               G.hasAvailableExternallyLinkage()) {
      Defs.insert(G.getName().str());
    }
  }
  outs() << "kgpu-index-v1\n";
  for (const std::string &S : Entries)
    outs() << "entry " << S << "\n";
  for (const std::string &S : Defs)
    outs() << "def " << S << "\n";
  for (const std::string &S : Refs)
    outs() << "ref " << S << "\n";
  return 0;
}
