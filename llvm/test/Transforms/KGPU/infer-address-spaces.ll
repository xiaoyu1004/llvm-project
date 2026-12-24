; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-verify-input,kgpu-infer-address-spaces' -S %s | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

; CHECK-LABEL: define dso_local void @dual(ptr addrspace(1) %{{[^,]+}}, ptr addrspace(3) %{{[^,]+}}, i32 %{{[^)]+}})
; CHECK: %p = getelementptr i32, ptr addrspace(1)
; CHECK: %q = getelementptr i32, ptr addrspace(3)
; CHECK: store i32 7, ptr addrspace(1) %p
; CHECK: store i32 9, ptr addrspace(3) %q
; CHECK: %v = alloca ptr addrspace(1), align 4, addrspace(5)
; CHECK: store ptr addrspace(1) %{{[^,]+}}, ptr addrspace(5) %v
define dso_local void @dual(ptr %g, ptr %s, i32 %i) #0 {
entry:
  %p = getelementptr i32, ptr %g, i32 %i
  %q = getelementptr i32, ptr %s, i32 %i
  store i32 7, ptr %p
  store i32 9, ptr %q
  %v = alloca ptr, align 4
  store ptr %g, ptr %v
  ret void
}

attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"dual", ptr @dual, i32 3, i32 12, !1, !2, !3}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!2 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 3}
!3 = !{i32 2, !"u32", i32 8, i32 4, i32 4, i32 0}
