; RUN: rm -rf %t && split-file %s %t
; RUN: not llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -filetype=asm %t/warps.ll -o %t/warps.kasm 2>&1 | FileCheck %s --check-prefix=WARPS
; RUN: test ! -e %t/warps.kasm
; RUN: not llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -filetype=asm %t/stack.ll -o %t/stack.kasm 2>&1 | FileCheck %s --check-prefix=STACK
; RUN: test ! -e %t/stack.kasm

# WARPS: KGPU: kernel 'k' requests unsupported warp count 9 (supported range is 1..8)
# STACK: KGPU: stack alloca remains after promotion; frame-index stack frames are not supported in C05 (kernel 'k')

#--- warps.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
define void @k() #0 {
entry:
  ret void
}
attributes #0 = { "kgpu-kernel" "kgpu-warps"="9" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 0, i32 0}

#--- stack.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
define void @k(i32 %n) #0 {
entry:
  %buf = alloca [16 x i32], align 4
  %idx = getelementptr inbounds [16 x i32], ptr %buf, i32 0, i32 %n
  store i32 %n, ptr %idx, align 4
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 1, i32 4, !1}
!1 = !{i32 0, !"i32", i32 0, i32 4, i32 4, i32 0}