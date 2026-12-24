; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-device-pipeline,kgpu-device-pipeline' -S %s | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

; CHECK-COUNT-1: define dso_local void @idem() #{{[0-9]+}} {
; CHECK: %kgpu.param = call i32 @llvm.kgpu.param.load.i32(i32 0)
; CHECK-COUNT-1: call i32 @llvm.kgpu.param.load.i32(i32 1)
; CHECK-NOT: llvm.kgpu.param.load.i32(i32 0)
; CHECK: store i32 %{{[^,]+}}, ptr addrspace(1) @out
; CHECK: ret void
define dso_local void @idem(i32 %a, i32 %b) #0 {
entry:
  %p = load i32, ptr addrspace(1) @out
  %sum = add i32 %a, %b
  store i32 %sum, ptr addrspace(1) @out
  ret void
}

@out = addrspace(1) global i32 zeroinitializer
@llvm.used = appending global [1 x ptr] [ptr @idem], section "llvm.metadata"
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"idem", ptr @idem, i32 2, i32 8, !1, !2}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}
!2 = !{i32 1, !"u32", i32 4, i32 4, i32 4, i32 0}
