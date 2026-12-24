source_filename = "vadd.cu"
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
@llvm.used = appending global [2 x ptr] [ptr @_Z4vaddPKfS0_Pfj, ptr @_Z6vscalePKfPffj], section "llvm.metadata"

; Function Attrs: convergent mustprogress noinline norecurse nounwind optnone
define dso_local void @_Z4vaddPKfS0_Pfj(ptr noundef %A, ptr noundef %B, ptr noundef %C, i32 noundef %n) #0 {
entry:
  %a.addr.i = alloca float, align 4
  %b.addr.i = alloca float, align 4
  %A.addr = alloca ptr, align 4
  %B.addr = alloca ptr, align 4
  %C.addr = alloca ptr, align 4
  %n.addr = alloca i32, align 4
  %idx = alloca i32, align 4
  store ptr %A, ptr %A.addr, align 4
  store ptr %B, ptr %B.addr, align 4
  store ptr %C, ptr %C.addr, align 4
  store i32 %n, ptr %n.addr, align 4
  %kgpu.read.i = call noundef i32 @llvm.kgpu.read.ctaid.x()
  %kgpu.read.i6 = call noundef i32 @llvm.kgpu.read.ntid.x()
  %mul = mul i32 %kgpu.read.i, %kgpu.read.i6
  %kgpu.read.i7 = call noundef i32 @llvm.kgpu.read.tid.x()
  %add = add i32 %mul, %kgpu.read.i7
  store i32 %add, ptr %idx, align 4
  %0 = load i32, ptr %idx, align 4
  %1 = load i32, ptr %n.addr, align 4
  %cmp = icmp ult i32 %0, %1
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %2 = load ptr, ptr %A.addr, align 4
  %3 = load i32, ptr %idx, align 4
  %arrayidx = getelementptr inbounds nuw float, ptr %2, i32 %3
  %4 = load float, ptr %arrayidx, align 4
  %5 = load ptr, ptr %B.addr, align 4
  %6 = load i32, ptr %idx, align 4
  %arrayidx3 = getelementptr inbounds nuw float, ptr %5, i32 %6
  %7 = load float, ptr %arrayidx3, align 4
  store float %4, ptr %a.addr.i, align 4
  store float %7, ptr %b.addr.i, align 4
  %8 = load float, ptr %a.addr.i, align 4
  %9 = load float, ptr %b.addr.i, align 4
  %add.i = fadd contract float %8, %9
  %10 = load ptr, ptr %C.addr, align 4
  %11 = load i32, ptr %idx, align 4
  %arrayidx5 = getelementptr inbounds nuw float, ptr %10, i32 %11
  store float %add.i, ptr %arrayidx5, align 4
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  ret void
}

; Function Attrs: convergent mustprogress noinline norecurse nounwind optnone
define dso_local void @_Z6vscalePKfPffj(ptr noundef %A, ptr noundef %C, float noundef %s, i32 noundef %n) #0 {
entry:
  %x.addr.i = alloca float, align 4
  %s.addr.i = alloca float, align 4
  %A.addr = alloca ptr, align 4
  %C.addr = alloca ptr, align 4
  %s.addr = alloca float, align 4
  %n.addr = alloca i32, align 4
  %stride = alloca i32, align 4
  %idx = alloca i32, align 4
  store ptr %A, ptr %A.addr, align 4
  store ptr %C, ptr %C.addr, align 4
  store float %s, ptr %s.addr, align 4
  store i32 %n, ptr %n.addr, align 4
  %kgpu.read.i12 = call noundef i32 @llvm.kgpu.read.nctaid.x()
  %kgpu.read.i10 = call noundef i32 @llvm.kgpu.read.ntid.x()
  %mul = mul i32 %kgpu.read.i12, %kgpu.read.i10
  store i32 %mul, ptr %stride, align 4
  %kgpu.read.i = call noundef i32 @llvm.kgpu.read.ctaid.x()
  %kgpu.read.i9 = call noundef i32 @llvm.kgpu.read.ntid.x()
  %mul4 = mul i32 %kgpu.read.i, %kgpu.read.i9
  %kgpu.read.i11 = call noundef i32 @llvm.kgpu.read.tid.x()
  %add = add i32 %mul4, %kgpu.read.i11
  store i32 %add, ptr %idx, align 4
  br label %for.cond

for.cond:                                         ; preds = %for.inc, %entry
  %0 = load i32, ptr %idx, align 4
  %1 = load i32, ptr %n.addr, align 4
  %cmp = icmp ult i32 %0, %1
  br i1 %cmp, label %for.body, label %for.end

for.body:                                         ; preds = %for.cond
  %2 = load ptr, ptr %A.addr, align 4
  %3 = load i32, ptr %idx, align 4
  %arrayidx = getelementptr inbounds nuw float, ptr %2, i32 %3
  %4 = load float, ptr %arrayidx, align 4
  %5 = load float, ptr %s.addr, align 4
  store float %4, ptr %x.addr.i, align 4
  store float %5, ptr %s.addr.i, align 4
  %6 = load float, ptr %x.addr.i, align 4
  %7 = load float, ptr %s.addr.i, align 4
  %mul.i = fmul contract float %6, %7
  %8 = load ptr, ptr %C.addr, align 4
  %9 = load i32, ptr %idx, align 4
  %arrayidx7 = getelementptr inbounds nuw float, ptr %8, i32 %9
  store float %mul.i, ptr %arrayidx7, align 4
  br label %for.inc

for.inc:                                          ; preds = %for.body
  %10 = load i32, ptr %stride, align 4
  %11 = load i32, ptr %idx, align 4
  %add8 = add i32 %11, %10
  store i32 %add8, ptr %idx, align 4
  br label %for.cond, !llvm.loop !9

for.end:                                          ; preds = %for.cond
  ret void
}

; Function Attrs: convergent mustprogress noinline nounwind optnone
define dso_local noundef i32 @_Z19kgpu_mode_is_devicev() #1 {
entry:
  ret i32 1
}

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.ctaid.x() #2

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.ntid.x() #2

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.tid.x() #2

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.nctaid.x() #2

attributes #0 = { convergent mustprogress noinline norecurse nounwind optnone "kgpu-kernel" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="kgpu-v1" "target-features"="+fedp4,+tcu,+tma,+tmem" "uniform-work-group-size"="true" }
attributes #1 = { convergent mustprogress noinline nounwind optnone "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="kgpu-v1" "target-features"="+fedp4,+tcu,+tma,+tmem" }
attributes #2 = { nounwind memory(none) }

!llvm.module.flags = !{!0}
!llvm.ident = !{!1}
!kgpu.kernels = !{!2, !7}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{!"clang version 20.1.8 (git@github.com:xiaoyu1004/llvm-project.git b4a5e81fc1ac1bf3940f44202dbcd2624b718f37)"}
!2 = !{!"kgpu.kernel.v1", !"vadd", ptr @_Z4vaddPKfS0_Pfj, i32 4, i32 16, !3, !4, !5, !6}
!3 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!4 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 1}
!5 = !{i32 2, !"ptr", i32 8, i32 4, i32 4, i32 1}
!6 = !{i32 3, !"u32", i32 12, i32 4, i32 4, i32 0}
!7 = !{!"kgpu.kernel.v1", !"vscale", ptr @_Z6vscalePKfPffj, i32 4, i32 16, !3, !4, !8, !6}
!8 = !{i32 2, !"f32", i32 8, i32 4, i32 4, i32 0}
!9 = distinct !{!9, !10}
!10 = !{!"llvm.loop.mustprogress"}
