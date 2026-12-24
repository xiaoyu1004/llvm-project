; RUN: split-file %s %t
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-verify-ir' -disable-output %t/cidx8.ll 2>&1 | FileCheck %s --check-prefix=CIDX
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-verify-ir' -disable-output %t/undeclared.ll 2>&1 | FileCheck %s --check-prefix=UNDECL
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-verify-ir' -disable-output %t/as0.ll 2>&1 | FileCheck %s --check-prefix=AS0

; CIDX: error: KGPU: llvm.kgpu.param.load.i32 must not read reserved constant slot c[8]
; UNDECL: error: KGPU: llvm.kgpu.param.load.i32 reads undeclared logical param word 7 in KGPU kernel 'k'
; AS0: error: KGPU: final KGPU IR still has store pointer in generic AS0

;--- cidx8.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
define dso_local void @k() #0 {
entry:
  %v = call i32 @llvm.kgpu.param.load.i32(i32 8)
  ret void
}
declare i32 @llvm.kgpu.param.load.i32(i32)
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 1, i32 4, !1}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}

;--- undeclared.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
define dso_local void @k() #0 {
entry:
  %v = call i32 @llvm.kgpu.param.load.i32(i32 7)
  ret void
}
declare i32 @llvm.kgpu.param.load.i32(i32)
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 1, i32 4, !1}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}

;--- as0.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@out = addrspace(1) global i32 zeroinitializer
define dso_local void @k() #0 {
entry:
  %i = call i32 @llvm.kgpu.param.load.i32(i32 0)
  %p = inttoptr i32 %i to ptr
  store i32 1, ptr %p
  ret void
}
declare i32 @llvm.kgpu.param.load.i32(i32)
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 1, i32 4, !1}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}
