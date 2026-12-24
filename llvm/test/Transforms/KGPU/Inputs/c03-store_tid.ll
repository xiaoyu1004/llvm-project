source_filename = "store_tid.cu"
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

%struct.__kgpu_builtin_blockIdx_t = type { i8 }
%struct.__kgpu_builtin_blockDim_t = type { i8 }
%struct.__kgpu_builtin_threadIdx_t = type { i8 }
%struct.__kgpu_builtin_gridDim_t = type { i8 }

@blockIdx = extern_weak addrspace(1) global %struct.__kgpu_builtin_blockIdx_t, align 1
@blockDim = extern_weak addrspace(1) global %struct.__kgpu_builtin_blockDim_t, align 1
@threadIdx = extern_weak addrspace(1) global %struct.__kgpu_builtin_threadIdx_t, align 1
@gridDim = extern_weak addrspace(1) global %struct.__kgpu_builtin_gridDim_t, align 1
@llvm.used = appending global [2 x ptr] [ptr @_Z9store_tidPj, ptr @_Z18store_dim_productsPj], section "llvm.metadata"

; Function Attrs: convergent mustprogress noinline norecurse nounwind optnone
define dso_local void @_Z9store_tidPj(ptr noundef %out) #0 {
entry:
  %out.addr = alloca ptr, align 4
  %idx = alloca i32, align 4
  store ptr %out, ptr %out.addr, align 4
  %kgpu.read.i = call noundef i32 @llvm.kgpu.read.ctaid.x()
  %kgpu.read.i3 = call noundef i32 @llvm.kgpu.read.ntid.x()
  %mul = mul i32 %kgpu.read.i, %kgpu.read.i3
  %kgpu.read.i4 = call noundef i32 @llvm.kgpu.read.tid.x()
  %add = add i32 %mul, %kgpu.read.i4
  store i32 %add, ptr %idx, align 4
  %0 = load i32, ptr %idx, align 4
  %1 = load ptr, ptr %out.addr, align 4
  %2 = load i32, ptr %idx, align 4
  %arrayidx = getelementptr inbounds nuw i32, ptr %1, i32 %2
  store i32 %0, ptr %arrayidx, align 4
  ret void
}

; Function Attrs: convergent mustprogress noinline norecurse nounwind optnone
define dso_local void @_Z18store_dim_productsPj(ptr noundef %out) #0 {
entry:
  %out.addr = alloca ptr, align 4
  store ptr %out, ptr %out.addr, align 4
  %kgpu.read.i = call noundef i32 @llvm.kgpu.read.tid.x()
  %kgpu.read.i7 = call noundef i32 @llvm.kgpu.read.nctaid.y()
  %mul = mul i32 %kgpu.read.i, %kgpu.read.i7
  %kgpu.read.i8 = call noundef i32 @llvm.kgpu.read.ctaid.z()
  %add = add i32 %mul, %kgpu.read.i8
  %0 = load ptr, ptr %out.addr, align 4
  %arrayidx = getelementptr inbounds i32, ptr %0, i32 0
  store i32 %add, ptr %arrayidx, align 4
  %kgpu.read.i9 = call noundef i32 @llvm.kgpu.read.ntid.z()
  %kgpu.read.i10 = call noundef i32 @llvm.kgpu.read.nctaid.x()
  %add5 = add i32 %kgpu.read.i9, %kgpu.read.i10
  %1 = load ptr, ptr %out.addr, align 4
  %arrayidx6 = getelementptr inbounds i32, ptr %1, i32 1
  store i32 %add5, ptr %arrayidx6, align 4
  ret void
}

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.ctaid.x() #1

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.ntid.x() #1

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.tid.x() #1

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.nctaid.y() #1

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.ctaid.z() #1

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.ntid.z() #1

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.nctaid.x() #1

attributes #0 = { convergent mustprogress noinline norecurse nounwind optnone "kgpu-kernel" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="kgpu-v1" "target-features"="+fedp4,+tcu,+tma,+tmem" "uniform-work-group-size"="true" }
attributes #1 = { nounwind memory(none) }

!llvm.module.flags = !{!0}
!llvm.ident = !{!1}
!kgpu.kernels = !{!2, !4}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{!"clang version 20.1.8 (git@github.com:xiaoyu1004/llvm-project.git b4a5e81fc1ac1bf3940f44202dbcd2624b718f37)"}
!2 = !{!"kgpu.kernel.v1", !"store_tid", ptr @_Z9store_tidPj, i32 1, i32 4, !3}
!3 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!4 = !{!"kgpu.kernel.v1", !"store_dim_products", ptr @_Z18store_dim_productsPj, i32 1, i32 4, !3}
