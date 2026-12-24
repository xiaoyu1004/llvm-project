; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-verify-input' -disable-output %s 2>&1 | FileCheck %s
; CHECK: error: KGPU: duplicate !kgpu.kernels entry for function 'k'

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
define dso_local void @k(i32 %x) #0 { ret void }
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0, !1}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 1, i32 4, !2}
!1 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 1, i32 4, !2}
!2 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}
