; RUN: opt -mtriple=kgpu-unknown-none -passes='print<cost-model>' -disable-output %s 2>&1 | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

; CHECK-LABEL: Printing analysis 'Cost Model Analysis' for function 'i32_ops':
; CHECK: Cost Model: Found an estimated cost of 1 for instruction:   %x = add i32 %a, %b
; CHECK: Cost Model: Found an estimated cost of 2 for instruction:   %y = mul i32 %x, %b
; CHECK: Cost Model: Found an estimated cost of 32 for instruction:   %z = sdiv i32 %y, %a
; CHECK: Cost Model: Found an estimated cost of 1 for instruction:   %l = load i32, ptr addrspace(1) %p, align 4
; CHECK: Cost Model: Found an estimated cost of 1 for instruction:   %r = add i32 %z, %l
define i32 @i32_ops(i32 %a, i32 %b, ptr addrspace(1) %p) {
  %x = add i32 %a, %b
  %y = mul i32 %x, %b
  %z = sdiv i32 %y, %a
  %l = load i32, ptr addrspace(1) %p
  %r = add i32 %z, %l
  ret i32 %r
}

; CHECK-LABEL: Printing analysis 'Cost Model Analysis' for function 'i64_ops':
; CHECK: Cost Model: Found an estimated cost of 2 for instruction:   %x = add i64 %a, %b
; CHECK: Cost Model: Found an estimated cost of 4 for instruction:   %y = mul i64 %x, %b
; CHECK: Cost Model: Found an estimated cost of 64 for instruction:   %z = sdiv i64 %y, %a
; CHECK: Cost Model: Found an estimated cost of 2 for instruction:   %l = load i64, ptr addrspace(1) %p, align 8
; CHECK: Cost Model: Found an estimated cost of 2 for instruction:   %r = add i64 %z, %l
define i64 @i64_ops(i64 %a, i64 %b, ptr addrspace(1) %p) {
  %x = add i64 %a, %b
  %y = mul i64 %x, %b
  %z = sdiv i64 %y, %a
  %l = load i64, ptr addrspace(1) %p
  %r = add i64 %z, %l
  ret i64 %r
}
