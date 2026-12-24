; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-device-pipeline-o0' -S %s | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

@out = addrspace(1) global [6 x i32] zeroinitializer

; CHECK-LABEL: define dso_local void @words() #{{[0-9]+}} {
; CHECK: call i32 @llvm.kgpu.param.load.i32(i32 0)
; CHECK: call i32 @llvm.kgpu.param.load.i32(i32 1)
; CHECK: call i32 @llvm.kgpu.param.load.i32(i32 7)
; CHECK: call i32 @llvm.kgpu.param.load.i32(i32 12)
; CHECK: call i32 @llvm.kgpu.param.load.i32(i32 13)
; CHECK-NOT: param.load.i32(i32 8)
define dso_local void @words(i32 %w0, i32 %w1, i32 %w7, i32 %w8, i32 %w9) #0 {
entry:
  store i32 %w0, ptr addrspace(1) @out
  %p1 = getelementptr i32, ptr addrspace(1) @out, i32 1
  store i32 %w1, ptr addrspace(1) %p1
  %p2 = getelementptr i32, ptr addrspace(1) @out, i32 2
  store i32 %w7, ptr addrspace(1) %p2
  %p3 = getelementptr i32, ptr addrspace(1) @out, i32 3
  store i32 %w8, ptr addrspace(1) %p3
  %p4 = getelementptr i32, ptr addrspace(1) @out, i32 4
  store i32 %w9, ptr addrspace(1) %p4
  ret void
}

; CHECK-LABEL: define dso_local void @unused() #{{[0-9]+}} {
; CHECK-NOT: param.load.i32(i32 0)
; CHECK: call i32 @llvm.kgpu.param.load.i32(i32 1)
define dso_local void @unused(i32 %unused, i32 %used) #0 {
entry:
  %p = getelementptr i32, ptr addrspace(1) @out, i32 1
  store i32 %used, ptr addrspace(1) %p
  ret void
}

; CHECK-LABEL: define dso_local void @maxarg() #{{[0-9]+}} {
; CHECK: call i32 @llvm.kgpu.param.load.i32(i32 1023)
; CHECK: !kgpu.kernels = !{!{{[0-9]+}}, !{{[0-9]+}}, !{{[0-9]+}}}
define dso_local void @maxarg(i32 %x) #0 {
entry:
  store i32 %x, ptr addrspace(1) @out
  ret void
}

attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0, !6, !8}
!0 = !{!"kgpu.kernel.v1", !"words", ptr @words, i32 5, i32 40, !1, !2, !3, !4, !5}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}
!2 = !{i32 1, !"u32", i32 4, i32 4, i32 4, i32 0}
!3 = !{i32 2, !"u32", i32 28, i32 4, i32 4, i32 0}
!4 = !{i32 3, !"u32", i32 32, i32 4, i32 4, i32 0}
!5 = !{i32 4, !"u32", i32 36, i32 4, i32 4, i32 0}
!6 = !{!"kgpu.kernel.v1", !"unused", ptr @unused, i32 2, i32 8, !7, !2}
!7 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}
!8 = !{!"kgpu.kernel.v1", !"maxarg", ptr @maxarg, i32 1, i32 4080, !9}
!9 = !{i32 0, !"u32", i32 4076, i32 4, i32 4, i32 0}
