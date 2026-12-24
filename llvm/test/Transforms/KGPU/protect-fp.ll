; RUN: split-file %s %t
; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-protect-fp' -S %t/native.ll | FileCheck %s --check-prefix=NATIVE
; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-protect-fp' -S %t/strict.ll | FileCheck %s --check-prefix=STRICT
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-protect-fp' -disable-output %t/fast.ll 2>&1 | FileCheck %s --check-prefix=FAST

; NATIVE: %r = fadd contract float %a, %b
; NATIVE: attributes #0 = { "denormal-fp-math"="preserve-sign,preserve-sign" "denormal-fp-math-f32"="preserve-sign,preserve-sign" "kgpu-kernel" "no-infs-fp-math"="false" "no-nans-fp-math"="false" "unsafe-fp-math"="false" }
; STRICT: %r = fadd contract float %a, %b
; STRICT: attributes #0 = { "denormal-fp-math"="ieee,ieee" "denormal-fp-math-f32"="ieee,ieee" "kgpu-kernel" "no-infs-fp-math"="false" "no-nans-fp-math"="false" "unsafe-fp-math"="false" }
; FAST: error: KGPU: strict KGPU FP mode does not allow unsafe fast-math flags

;--- native.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@out = addrspace(1) global float 0.0
define dso_local void @fp(float %a, float %b) #0 {
entry:
  %r = fadd contract float %a, %b
  store float %r, ptr addrspace(1) @out
  ret void
}
attributes #0 = { "kgpu-kernel" }

;--- strict.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@out = addrspace(1) global float 0.0
define dso_local void @fp(float %a, float %b) #0 {
entry:
  %r = fadd contract float %a, %b
  store float %r, ptr addrspace(1) @out
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.fp_mode = !{!0}
!0 = !{!"strict"}

;--- fast.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@out = addrspace(1) global float 0.0
define dso_local void @fp(float %a, float %b) #0 {
entry:
  %r = fadd fast float %a, %b
  store float %r, ptr addrspace(1) @out
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.fp_mode = !{!0}
!0 = !{!"strict"}
