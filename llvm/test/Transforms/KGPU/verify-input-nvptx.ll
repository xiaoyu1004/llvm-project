; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-verify-input' -disable-output %s 2>&1 | FileCheck %s
; CHECK: error: KGPU: forbidden NVIDIA symbol 'llvm.nvvm.barrier0'

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
declare void @llvm.nvvm.barrier0()
define dso_local void @k() #0 {
entry:
  call void @llvm.nvvm.barrier0()
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 0, i32 0}
