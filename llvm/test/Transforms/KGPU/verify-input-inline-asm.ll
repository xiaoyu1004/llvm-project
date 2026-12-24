; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-verify-input' -disable-output %s 2>&1 | FileCheck %s
; CHECK: error: KGPU: inline assembly is not supported in KGPU IR

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
define dso_local void @k() #0 {
entry:
  call void asm sideeffect "", "~{memory}"()
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 0, i32 0}
