//===-- KGPUSchedV1.td - K-GPU v1 static scheduling model ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Static machine model for K-ISA v1.  The model describes issue width, pipe
// occupancy and fixed-latency estimates; dynamic completion and scoreboard
// waits are handled by the final control-header scheduler and verifier.
//
//===----------------------------------------------------------------------===//

def KGPUV1Model : SchedMachineModel {
  let IssueWidth = 1;
  let MicroOpBufferSize = 0;
  let LoadLatency = 8;
  let MispredictPenalty = 4;
  let PostRAScheduler = 1;
  let CompleteModel = 1;
  let EnableIntervals = 1;
}

def WriteKNOP : SchedWrite;
def WriteKExit : SchedWrite;
def WriteKBranch : SchedWrite;
def WriteKFast : SchedWrite;
def WriteKMul : SchedWrite;
def WriteKFP : SchedWrite;
def WriteKIP : SchedWrite;
def WriteKSFU : SchedWrite;
def WriteKUDP : SchedWrite;
def WriteKUDPPred : SchedWrite;
def WriteKUMul : SchedWrite;
def WriteKR2UR : SchedWrite;
def WriteKLDG32 : SchedWrite;
def WriteKLDG64 : SchedWrite;
def WriteKLDG128 : SchedWrite;
def WriteKSTG32 : SchedWrite;
def WriteKSTG64 : SchedWrite;
def WriteKSTG128 : SchedWrite;
def WriteKLDS32 : SchedWrite;
def WriteKLDS64 : SchedWrite;
def WriteKLDS128 : SchedWrite;
def WriteKSTS32 : SchedWrite;
def WriteKSTS64 : SchedWrite;
def WriteKSTS128 : SchedWrite;
def WriteKATOM : SchedWrite;
def WriteKSHFL : SchedWrite;
def WriteKMEMBAR : SchedWrite;
def WriteKBAR : SchedWrite;

let SchedModel = KGPUV1Model in {
  let BufferSize = 0 in {
    def KVecIn : ProcResource<1>;
    def KFast : ProcResource<1>;
    def KMul : ProcResource<1>;
    def KFP : ProcResource<1>;
    def KSFU : ProcResource<1>;
    def KUDP : ProcResource<1>;
    def KMemSubmit : ProcResource<1>;
    def KTCUSubmit : ProcResource<1>;
    def KShared : ProcResource<1>;
    def KBarrier : ProcResource<1>;
  }

  class KVecWrite<SchedWrite W, ProcResourceKind P, int L, int II>
      : WriteRes<W, [KVecIn, P]> {
    let NumMicroOps = 1;
    let Latency = L;
    let ReleaseAtCycles = [4, II];
  }

  def : WriteRes<WriteKNOP, [KFast]> {
    let NumMicroOps = 1;
    let Latency = 1;
    let ReleaseAtCycles = [1];
  }
  def : WriteRes<WriteKExit, [KBarrier]> {
    let NumMicroOps = 1;
    let Latency = 1;
    let ReleaseAtCycles = [1];
  }
  def : WriteRes<WriteKBranch, [KBarrier]> {
    let NumMicroOps = 1;
    let Latency = 3;
    let ReleaseAtCycles = [1];
  }
  def : KVecWrite<WriteKFast, KFast, 6, 4>;
  def : KVecWrite<WriteKMul, KMul, 8, 4>;
  def : KVecWrite<WriteKFP, KFP, 10, 4>;
  def : KVecWrite<WriteKIP, KFP, 8, 4>;
  def : KVecWrite<WriteKSFU, KSFU, 34, 8>;
  def : WriteRes<WriteKUDP, [KUDP]> {
    let NumMicroOps = 1;
    let Latency = 3;
    let ReleaseAtCycles = [1];
  }
  def : WriteRes<WriteKUDPPred, [KUDP]> {
    let NumMicroOps = 1;
    let Latency = 3;
    let ReleaseAtCycles = [1];
  }
  def : WriteRes<WriteKUMul, [KUDP]> {
    let NumMicroOps = 1;
    let Latency = 4;
    let ReleaseAtCycles = [1];
  }
  def : WriteRes<WriteKR2UR, [KUDP]> {
    let NumMicroOps = 1;
    let Latency = 8;
    let ReleaseAtCycles = [1];
  }
  class KMemWrite<SchedWrite W, ProcResourceKind P, int L, int II>
      : WriteRes<W, [P]> {
    let NumMicroOps = 1;
    let Latency = L;
    let ReleaseAtCycles = [II];
  }
  def : KMemWrite<WriteKLDG32, KMemSubmit, 8, 4>;
  def : KMemWrite<WriteKLDG64, KMemSubmit, 12, 8>;
  def : KMemWrite<WriteKLDG128, KMemSubmit, 20, 16>;
  def : KMemWrite<WriteKSTG32, KMemSubmit, 1, 4>;
  def : KMemWrite<WriteKSTG64, KMemSubmit, 2, 8>;
  def : KMemWrite<WriteKSTG128, KMemSubmit, 4, 16>;
  def : KMemWrite<WriteKLDS32, KShared, 4, 4>;
  def : KMemWrite<WriteKLDS64, KShared, 8, 8>;
  def : KMemWrite<WriteKLDS128, KShared, 16, 16>;
  def : KMemWrite<WriteKSTS32, KShared, 1, 4>;
  def : KMemWrite<WriteKSTS64, KShared, 2, 8>;
  def : KMemWrite<WriteKSTS128, KShared, 4, 16>;
  def : KMemWrite<WriteKATOM, KMemSubmit, 20, 4>;
  def : KMemWrite<WriteKSHFL, KShared, 6, 4>;
  def : KMemWrite<WriteKMEMBAR, KBarrier, 1, 1>;
  def : KMemWrite<WriteKBAR, KBarrier, 1, 1>;
}

