; RUN: not llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -filetype=asm %s -o /dev/null 2>&1 | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @strict_kernel(ptr addrspace(1) %a, ptr addrspace(1) %out) #0 {
entry:
  %x = load float, ptr addrspace(1) %a, align 4
  %y = fadd float %x, %x
  store float %y, ptr addrspace(1) %out, align 4
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"strict_kernel", ptr @strict_kernel, i32 2, i32 8, !1, !2}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!2 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 1}
!kgpu.fp_mode = !{!3}
!3 = !{!"strict"}

; CHECK: strict KGPU FP mode is unsupported
