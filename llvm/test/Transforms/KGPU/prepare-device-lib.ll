; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-device-pipeline-o0' -S %s | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

; CHECK-LABEL: define dso_local void @kernel() #{{[0-9]+}} {
; CHECK: %v.i = add i32 %{{[^,]+}}, 1
; CHECK: store i32 %v.i, ptr addrspace(1) @out
; CHECK: ret void
; CHECK-NOT: call i32 @helper
define dso_local void @kernel(i32 %x) #0 {
entry:
  %v = call i32 @helper(i32 %x)
  store i32 %v, ptr addrspace(1) @out
  ret void
}

define internal i32 @helper(i32 %x) #1 {
entry:
  %v = add i32 %x, 1
  ret i32 %v
}

@out = addrspace(1) global i32 zeroinitializer
attributes #0 = { noinline optnone "kgpu-kernel" }
attributes #1 = { noinline optnone }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"kernel", ptr @kernel, i32 1, i32 4, !1}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}
