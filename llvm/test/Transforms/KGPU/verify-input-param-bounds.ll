; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-verify-input' -disable-output %s 2>&1 | FileCheck %s
; CHECK: error: KGPU: KGPU kernel 'maxarg' parameter block is 4084 bytes, exceeding the 4080 byte (1020 word) limit

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@out = addrspace(1) global i32 zeroinitializer
define dso_local void @maxarg(i32 %x) #0 {
entry:
  store i32 %x, ptr addrspace(1) @out
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"maxarg", ptr @maxarg, i32 1, i32 4084, !1}
!1 = !{i32 0, !"u32", i32 4076, i32 4, i32 4, i32 0}
