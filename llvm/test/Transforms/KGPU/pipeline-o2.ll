; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-device-pipeline-o2' -S %s | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

; CHECK-LABEL: define dso_local void @sum() #{{[0-9]+}} {
; CHECK-NOT: alloca
; CHECK-NOT: optnone
; CHECK: call i32 @llvm.kgpu.param.load.i32(i32 0)
; CHECK: call i32 @llvm.kgpu.param.load.i32(i32 1)
; CHECK: fadd contract float
; CHECK: store float %{{[^,]+}}, ptr addrspace(1)
; CHECK: ret void
define dso_local void @sum(ptr %p, i32 %n) #0 {
entry:
  %p.addr = alloca ptr, align 4
  %n.addr = alloca i32, align 4
  store ptr %p, ptr %p.addr, align 4
  store i32 %n, ptr %n.addr, align 4
  %a = load ptr, ptr %p.addr, align 4
  %x = load float, ptr %a, align 4
  %y = fadd contract float %x, %x
  store float %y, ptr %a, align 4
  ret void
}
attributes #0 = { optnone noinline "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"sum", ptr @sum, i32 2, i32 8, !1, !2}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!2 = !{i32 1, !"u32", i32 4, i32 4, i32 4, i32 0}
