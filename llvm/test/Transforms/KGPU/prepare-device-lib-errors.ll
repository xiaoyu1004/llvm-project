; RUN: split-file %s %t
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-prepare-device-lib' -disable-output %t/rec.ll 2>&1 | FileCheck %s --check-prefix=REC
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-prepare-device-lib' -disable-output %t/unres.ll 2>&1 | FileCheck %s --check-prefix=UNRES

; REC: error: KGPU: recursive or mutually recursive device call cycle is not supported: a, b
; UNRES: error: KGPU: unresolved non-intrinsic call to 'mystery' remaining in KGPU kernel 'k'

;--- rec.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@out = addrspace(1) global i32 zeroinitializer
define i32 @a(i32 %x) {
entry:
  %c = icmp eq i32 %x, 0
  br i1 %c, label %done, label %rec
rec:
  %r = call i32 @b(i32 %x)
  ret i32 %r
done:
  ret i32 0
}
define i32 @b(i32 %x) {
entry:
  %r = call i32 @a(i32 %x)
  ret i32 %r
}
define dso_local void @k(i32 %x) #0 {
entry:
  %r = call i32 @a(i32 %x)
  store i32 %r, ptr addrspace(1) @out
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 1, i32 4, !1}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}

;--- unres.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
declare i32 @mystery(i32)
define dso_local void @k(i32 %x) #0 {
entry:
  %r = call i32 @mystery(i32 %x)
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"k", ptr @k, i32 1, i32 4, !1}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}
