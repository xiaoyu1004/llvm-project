//===- KGPUInstrSched.td - K-GPU Scheduling Definitions --*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Minimal scheduling model for the KGPU target. This is intentionally small
// for the initial MC bring-up; detailed latency and resource modelling is
// added with the full scheduler.
//
//===----------------------------------------------------------------------===//

def KGPUSchedModel : SchedMachineModel {
  let IssueWidth = 1;
  let MicroOpBufferSize = 0;
  let LoadLatency = 1;
  let MispredictPenalty = 4;
  let CompleteModel = 0;
}

def KGPUDispatch : ProcResource<1>;

def KGPUWriteALU : SchedWrite;
def KGPUWriteNOP : SchedWrite;

let SchedModel = KGPUSchedModel in {
  def : WriteRes<KGPUWriteALU, [KGPUDispatch]> { let Latency = 1; }
  def : WriteRes<KGPUWriteNOP, [KGPUDispatch]> { let Latency = 1; }
}
