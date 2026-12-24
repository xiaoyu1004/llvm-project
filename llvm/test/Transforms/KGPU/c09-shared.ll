; RUN: opt -mtriple=kgpu-unknown-none -passes=kgpu-device-pipeline-o0 -S %s | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

@sm = internal addrspace(3) global [4 x i32] undef, align 4

define void @shared_ok() #0 {
entry:
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %g = getelementptr inbounds [4 x i32], ptr addrspacecast (ptr addrspace(3) @sm to ptr), i32 0, i32 %tid
  store i32 %tid, ptr %g, align 4
  %v = load i32, ptr %g, align 4
  ret void
}

declare i32 @llvm.kgpu.read.tid.x()
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"shared_ok", ptr @shared_ok, i32 0, i32 0}

; CHECK: @sm = internal addrspace(3) global [4 x i32] undef, align 4
; CHECK: getelementptr inbounds [4 x i32], ptr addrspace(3) @sm, i32 0, i32 %tid
; CHECK: store i32 %tid, ptr addrspace(3) %g, align 4
; CHECK: load i32, ptr addrspace(3) %g, align 4
