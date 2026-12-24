; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-prepare-simt' -S %s -o /dev/null 2>&1 | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @bad_sync() #0 {
entry:
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %c = icmp ult i32 %tid, 16
  br i1 %c, label %then, label %end
then:
  call void @llvm.kgpu.barrier()
  br label %end
end:
  ret void
}

declare i32 @llvm.kgpu.read.tid.x()
declare void @llvm.kgpu.barrier()
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bad_sync", ptr @bad_sync, i32 0, i32 0}

; CHECK: KGPU: unsafe synchronization call 'llvm.kgpu.barrier' in divergent control flow
