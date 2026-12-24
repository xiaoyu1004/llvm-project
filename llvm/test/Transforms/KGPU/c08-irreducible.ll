; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-prepare-simt' -S %s -o /dev/null 2>&1 | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @bad_irreducible() #0 {
entry:
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %c = icmp ult i32 %tid, 16
  br i1 %c, label %A, label %B
A:
  br label %C
B:
  br label %C
C:
  %d = icmp ult i32 %tid, 8
  br i1 %d, label %A, label %exit
exit:
  ret void
}

declare i32 @llvm.kgpu.read.tid.x()
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bad_irreducible", ptr @bad_irreducible, i32 0, i32 0}

; CHECK: KGPU: irreducible multi-entry CFG in function 'bad_irreducible'
