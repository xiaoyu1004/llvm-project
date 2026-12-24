source_filename = "empty.cu"
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

@llvm.used = appending global [1 x ptr] [ptr @_Z12empty_kernelv], section "llvm.metadata"

; Function Attrs: convergent mustprogress noinline norecurse nounwind optnone
define dso_local void @_Z12empty_kernelv() #0 {
entry:
  ret void
}

; Function Attrs: convergent mustprogress noinline nounwind optnone
define dso_local noundef i32 @_Z13device_helperi(i32 noundef %x) #1 {
entry:
  %x.addr = alloca i32, align 4
  store i32 %x, ptr %x.addr, align 4
  %0 = load i32, ptr %x.addr, align 4
  %add = add nsw i32 %0, 1
  ret i32 %add
}

attributes #0 = { convergent mustprogress noinline norecurse nounwind optnone "kgpu-kernel" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="kgpu-v1" "target-features"="+fedp4,+tcu,+tma,+tmem" "uniform-work-group-size"="true" }
attributes #1 = { convergent mustprogress noinline nounwind optnone "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="kgpu-v1" "target-features"="+fedp4,+tcu,+tma,+tmem" }

!llvm.module.flags = !{!0}
!llvm.ident = !{!1}
!kgpu.kernels = !{!2}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{!"clang version 20.1.8 (git@github.com:xiaoyu1004/llvm-project.git b4a5e81fc1ac1bf3940f44202dbcd2624b718f37)"}
!2 = !{!"kgpu.kernel.v1", !"empty_kernel", ptr @_Z12empty_kernelv, i32 0, i32 0}
