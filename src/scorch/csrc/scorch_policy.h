// scorch_policy.h — single source of truth for scorch's OpenMP parallel policy.
//
// Two inline helpers compute a work-aware thread cap (`scorch_nthreads`) and an
// adaptive schedule chunk (`scorch_chunk`) from ONE formula. They are shared by
// all three parallel SpGEMM/SpMM code paths, which differ ONLY in their per-call
// work measure and grain:
//
//   * JIT codegen (compiler/codegen.py): the generated kernels call these two
//     helpers. scorch/csrc/header.h — the packaged JIT preamble — includes this
//     file, and src/scorch/_core/utils.py expands both resources into one self-contained
//     translation unit. The codegen flop path
//     passes SCORCH_GRAIN_CODEGEN_SPGEMM; A_nnz sites use the SCORCH_GRAIN_DEFAULT
//     default arg.
//   * prebuilt spmspm_csr (scorch/csrc/kernels.h): work = A_nnz*avg_B_row (flop),
//     grain = SCORCH_GRAIN_SPMSPM.
//   * prebuilt spmm_csr_float_v2 (scorch/csrc/spmm.h): work = A_nnz*k, grain = SCORCH_GRAIN_SPMM.
//
// WHY (validated on an Intel Core i9-14900K, a hybrid CPU with 8 performance and
// 16 efficiency cores, back-to-back vs the old unconditional-all-cores +
// coarse-fixed-chunk policy): an unconditional `#pragma omp parallel`
// over-threads small products (fork/join + O(rows) per-thread workspace dwarf
// the work — a 130-row product ran 4-7x SLOWER than PyTorch), and a coarse
// fixed chunk starves load-balancing so the join barrier stalls on the slowest
// cores. So (a) bound the worker count two ways and take the smaller — by WORK
// (>= one grain of work per worker) and by ROWS (>= ~16 rows per worker) — then
// (b) size the schedule chunk to ~7 chunks per worker so every core, fast or
// slow, stays fed. omp_get_num_procs() is the stable OS count
// (omp_get_max_threads() is mutated by torch run-to-run).
//
// ---- The tuning surface (per-host autotune) --------------------------------
// The constants below are the tuning surface. The values written here are tuned
// on an Intel Core i9-14900K and are robust-but-not-universally-optimal across
// CPUs (the policy SHAPE transfers with no P/E-topology constants; only the
// CONSTANTS vary by host). They are declared as #ifndef-guarded macros so a
// per-host autotune can override any subset WITHOUT editing this file:
//
//   * tools/autotune_policy.py measures THIS build host and writes
//     src/scorch/csrc/scorch_policy_tuned.h (gitignored) with `#define`s for the constants
//     it retunes. That file is #included FIRST below (when present), so its
//     defines win over the #ifndef defaults here.
//   * When the tuned header is absent — CI, cross-compile, `pip install` without
//     running the autotune — the defaults below, tuned on the i9-14900K, apply
//     and this header compiles standalone. This is the always-safe fallback.
//
// CACHE NOTE: the JIT kernel cache key (_kernel_name in src/scorch/_core/utils.py) folds
// in the text of THIS file and the tuned header, so retuning busts stale .so's.
// The prebuilt scorch_ops is rebuilt by the autotune, so it picks up new values
// directly.

// Include guard, not #pragma once: the kernel preamble expands this file into each
// kernel's main.cpp (kernel_support.h), where #pragma once draws a warning.
#ifndef SCORCH_POLICY_H
#define SCORCH_POLICY_H

#include <omp.h>

// Install-time autotune sweep hooks. Compiled ONLY when tools/autotune_policy.py
// builds an instrumented scorch_ops with -DSCORCH_TUNE_HOOKS (see _native_build.py
// SCORCH_BUILD_TUNE_HOOKS / utils.get_extra_cflags SCORCH_JIT_TUNE_HOOKS). Then a
// back-to-back threads x chunk sweep can force any cell in-process via env, with
// NO rebuild per cell. The shipped library defines nothing -> these evaporate and
// the helpers are pure computation (zero getenv overhead).
#include <cstdio>     // scorch_llc_bytes reads sysfs on Linux
#include <cstdlib>
#include <cstring>    // scorch_omp_is_libgomp matches the runtime's file name
#include <atomic>     // scorch_spmm_wide_reset
#include <cstdint>    // uintptr_t: ScorchWideLayout aligns its scratch
#include <type_traits>  // scorch_is_gather_call, scorch_is_panel_call
#include <vector>     // scorch_spmm_find_wide_rows
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>    // dladdr: which library the OpenMP runtime was loaded from
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(__linux__)
#include <sched.h>    // scorch_phys_cores_avail reads the process's affinity mask
#endif
// Three builds hold this file: scorch_ops (SCORCH_ABI_WATCH_OWNER), which reads torch's thread
// count; a generated kernel (SCORCH_KERNEL_RUNTIME, kernel_runtime.h), which includes no torch
// header and takes its ceiling from the call; and scorch_kernels (SCORCH_KERNEL_LIBRARY,
// kernel_library_support.h), which includes no torch header and asks scorch_ops for the ceiling
// (scorch_thread_ceiling below).
#if (defined(SCORCH_ABI_WATCH_OWNER) + defined(SCORCH_KERNEL_RUNTIME) + \
     defined(SCORCH_KERNEL_LIBRARY)) != 1
#error "scorch_policy.h is built into scorch_ops (SCORCH_ABI_WATCH_OWNER), a generated kernel (SCORCH_KERNEL_RUNTIME) or scorch_kernels (SCORCH_KERNEL_LIBRARY)"
#endif
#if defined(SCORCH_ABI_WATCH_OWNER)
#include <ATen/Parallel.h>  // scorch_thread_ceiling: torch's thread count
#endif

// The processor count, read once per process. On Linux, libgomp's omp_get_num_procs()
// re-reads the affinity mask with a sched_getaffinity system call on EVERY call, and the
// thread-count policy below asked for it 7 times per SpMM call: measured on an AMD EPYC 9334
// (Zen 4, Slurm cgroup) as 7 syscalls per call by strace, inside a 7.07 us fixed cost against
// 1.47 us for the same call on the M5. LLVM's libomp (the M5) already answers from a value
// it computed at initialisation, so this gives every platform the semantics one of them
// had. What it gives up: a process that narrows its own affinity mask after its first
// SpMM keeps the old count as a CEILING; the resolved thread count still comes from the
// work and the caller's pool, so the effect of a stale ceiling is an over-wide cap.
//
// noinline on purpose: each call site stays a plain call, exactly the shape the external
// omp_get_num_procs() call had. Inlined, the one-time-initialisation guard landed in every
// caller and re-shaped the 56 KB row worker (55.9 -> 59.5 KB), moving per-matrix timings
// on large SuiteSparse inputs by up to 10% in both directions for reasons unrelated to the
// syscalls this removes.
//
// Effect on the EPYC 9334 over a fixed 200-matrix screening sample (100 SuiteSparse + 100 DLMC,
// k = 2..32), together with the single-worker launch in spmm_csr_v2_core: the kernel is
// 1.22-1.31x faster per width (geometric mean), outputs bit-identical, fixed per-call
// cost 7.07 -> 3.17 us against MKL's 3.39 us single-threaded.
__attribute__((noinline)) inline int scorch_num_procs() {
  static const int n = omp_get_num_procs();
  return n;
}

// Which OpenMP runtime runs this module's parallel regions, asked of the process once at run
// time: true when it is GNU libgomp.
//
// It matters because the two runtimes treat a team narrower than the last one differently.
// libgomp releases the surplus threads of its pool and creates them again when the next region
// is wider, so a SpMM on a team of its own width beside a full-width torch op pays a resize on
// every call; LLVM's libomp keeps its threads. spmm_csr_v2_core launches differently on each.
//
// The answer used to be the OpenMP HEADER's: libgomp's omp.h defines _LIBGOMP_OMP_LOCK_DEFINED,
// LLVM's and Intel's define KMP_VERSION_MAJOR. The header is whichever omp.h comes first on the
// include path, which need not belong to the runtime the process loads. A conda environment
// that holds MKL ships intel-openmp's omp.h in $PREFIX/include, and Python's build flags pass
// that directory as -isystem, ahead of GCC's own omp.h. A build on an Intel Core i9-14900K
// compiled against it (KMP_VERSION_MAJOR 5) while the process ran conda's libgomp.so.1, so
// every product under pool * 16 rows launched a private team of its own width: gdb on
// GOMP_parallel showed an 8-wide region for a 128-row layer, strace 16 thread creations (clone3 +
// sched_setaffinity) per call, and the torch op after it took 186 us instead of 16.6.
//
// So the answer is the library that the address of omp_get_thread_num, as this module binds
// it, lives in: the dynamic linker resolves this module's GOMP_parallel and omp_get_thread_num
// through the same lookup, so that library runs our regions. Read once; noinline for the same
// reason as scorch_num_procs. If the address names no library (a static link), the header
// answers, as before.
__attribute__((noinline)) inline const char* scorch_omp_runtime_path() {
  static const char* const path = [] {
    const char* p = nullptr;
#if defined(__linux__) || defined(__APPLE__)
    Dl_info info;
    if (dladdr(reinterpret_cast<void*>(&omp_get_thread_num), &info) != 0 && info.dli_fname)
      p = info.dli_fname;
#endif
    return p;
  }();
  return path;
}
__attribute__((noinline)) inline bool scorch_omp_is_libgomp() {
  static const bool v = [] {
    const char* p = scorch_omp_runtime_path();
    if (p == nullptr) {
#if defined(_LIBGOMP_OMP_LOCK_DEFINED)
      return true;
#else
      return false;
#endif
    }
    const char* base = std::strrchr(p, '/');
    return std::strstr(base ? base + 1 : p, "libgomp") != nullptr;
  }();
  return v;
}

// --- The caller's thread setting -----------------------------------------------------------------
//
// scorch sizes each team from the work and has capped it at scorch_num_procs(), not at torch's
// pool, on purpose: on a hybrid CPU torch's pool is the performance cores, and the policy below
// recruits the others for large products. That is right while nobody has asked for a thread count
// and wrong once somebody has. Under torch.set_num_threads(1), under OMP_NUM_THREADS=1, or with any
// pool narrower than the allocation, the prebuilt SpGEMM, the drop-in SpMM's recruit decline, the
// tile kernels, the dense zero-fill and every generated kernel still ran teams as wide as the
// allocation: 7 threads more than the setting on an 8-CPU allocation under each route, and 16
// threads per process under OMP_NUM_THREADS=1 on 16 CPUs.
//
// So every site that capped at scorch_num_procs() caps at scorch_thread_ceiling() below. With no
// setting in force that is scorch_num_procs(), as before. With one, it is the smaller of
// scorch_num_procs() and torch's count: a count above the processors this process may use gives
// scorch_num_procs(), because a wider team only oversubscribes them. The count itself always comes
// from torch (at::get_num_threads()); scorch keeps no count of its own.
//
// Two bounds follow. No team is wider than a count the caller set. A team scorch sizes itself
// (scorch_nthreads, the SpMM thread decision, the zero-fill, the SpGEMM phases) is also no wider
// than the processors. A region whose team the runtime sizes -- a `#pragma omp parallel` with no
// num_threads clause, or torch's at::parallel_for / at::parallel_reduce pool -- takes the caller's
// count, as torch's own ops do, so above the processors it oversubscribes them exactly as torch
// does when asked to (measured on an Intel Xeon E5-2640 v4: such regions ran at twice the
// processors under a count of twice the processors, beside torch.mm and torch.add at the same
// width). Narrowing those teams instead would make libgomp release and re-create pool threads on
// every switch between them and torch's own ops (300-1064 us per alternation on an AMD EPYC 9334).
// Every region and who sizes it: tests/test_scorch/test_thread_sites.py.
//
// A setting is in force when any of these holds:
//   * torch's count differs from its count when scorch_ops loaded (`import scorch`);
//   * OMP_NUM_THREADS or MKL_NUM_THREADS was set, non-empty, when scorch_ops loaded;
//   * scorch.set_num_threads(n) has been called, for any n.
// Two calls to torch.set_num_threads cannot be seen, because each leaves torch's count where it
// was at load: one made before `import scorch`, and one that sets the count it had at load. Either
// reads as no setting, and the ceiling stays scorch_num_procs() -- twice the count on a pool of one
// thread per physical core whose SMT siblings the process may also use. scorch.set_num_threads(n)
// has neither gap.
//
// Not torch's DEFAULT count, which would have closed the first gap. torch exposes it as
// at::intraop_default_num_threads(), but a torch built with MKL starts its pool from
// mkl_get_max_threads() instead, and the two disagree: on a two-socket AMD EPYC 9334 (torch
// 2.13.0+cpu) the pool follows the allocation, 8, 16 and 32 under 8, 16 and 32 CPUs, while
// at::intraop_default_num_threads() read 128 in all three. Those three runs would still have kept
// their teams, because there the pool equals the processors; under 126 CPUs, where the pool is 64,
// a run with nothing set would have been capped at 64 of its 126 processors. On an Intel Xeon
// E5-2640 v4 (torch 2.14.1) the two agree.
//
// The state is one int, the count at which no setting is in force: torch's count at load, -1 once
// a setting has been recorded, and 0 until scorch_ops has loaded (torch's count is never -1 or 0,
// so both read as a setting). A call therefore costs one relaxed load, one at::get_num_threads()
// and one compare.
//
// The state lives in scorch_ops, the module SCORCH_ABI_WATCH_OWNER already marks as the owner of
// the write-witness table. A generated kernel reads no state: scorch_ops computes the ceiling
// when it calls the kernel and passes it in (kernel_abi.h, ScorchKernelRuntime::thread_ceiling).
#ifdef SCORCH_ABI_WATCH_OWNER

inline std::atomic<int>& scorch_thread_policy_owner_state() {
  static std::atomic<int> uncapped_at{0};
  return uncapped_at;
}

// Called once, when scorch_ops loads.
inline void scorch_thread_policy_record_load() {
  const char* omp = std::getenv("OMP_NUM_THREADS");
  const char* mkl = std::getenv("MKL_NUM_THREADS");
  const bool set = (omp != nullptr && *omp != '\0') || (mkl != nullptr && *mkl != '\0');
  scorch_thread_policy_owner_state().store(set ? -1 : at::get_num_threads(),
                                           std::memory_order_relaxed);
}

// scorch.set_num_threads(n): from now on a setting is in force, whatever n was.
inline void scorch_thread_policy_record_setting() {
  scorch_thread_policy_owner_state().store(-1, std::memory_order_relaxed);
}

static inline int scorch_thread_policy_uncapped_at() {
  return scorch_thread_policy_owner_state().load(std::memory_order_relaxed);
}

#endif  // SCORCH_ABI_WATCH_OWNER

#if defined(SCORCH_ABI_WATCH_OWNER)

// The most workers a team scorch launches may have (see above). noinline for the reason
// scorch_num_procs gives; static so that no kernel module's copy is merged with scorch_ops'.
__attribute__((noinline)) static inline int scorch_thread_ceiling() {
  const int procs = scorch_num_procs();
  const int pool = at::get_num_threads();
  if (pool == scorch_thread_policy_uncapped_at()) return procs;
  return pool < procs ? pool : procs;
}

#elif defined(SCORCH_KERNEL_LIBRARY)

// scorch_kernels' ceiling is scorch_ops' scorch_thread_ceiling() above, called through the
// service on the thread that asks, so every thread reads what it read when the kernels were
// compiled into scorch_ops. Two prebuilt calls can run at once (scorch_ops releases the GIL
// around some), so there is no per-call value to hold here, as a generated kernel holds one.
// noinline for the reason scorch_num_procs gives: each call site stays a plain call.
__attribute__((noinline)) static inline int scorch_thread_ceiling() {
  return scorch_kernels::services().thread_ceiling();
}

#else  // a generated kernel

// A generated kernel's ceiling is scorch_ops' scorch_thread_ceiling(), computed by the caller
// when the call begins (ScorchKernelRuntime::thread_ceiling) and held here for the whole call.
// Every thread of every team the kernel starts must read this one value, not only the calling
// thread: a schedule clause such as `schedule(dynamic, scorch_chunk(...))` is evaluated by each
// thread of the team, and threads that size their chunks differently take overlapping and
// missing iterations from the shared counter (a two-pass result then counts its rows under one
// partition and fills them under another). scorch_ops' ceiling is the processor count when no
// thread setting is in force, which a worker cannot derive from its own omp_get_max_threads().
// So the value is one per kernel library, not per thread. One is enough: scorch_ops holds the
// GIL from the call's start until the kernel returns (generated_kernel.cpp), so no two calls
// run at once, and nothing changes it during a call (torch.set_num_threads and
// scorch.set_num_threads need the GIL). kernel_runtime.h sets it on entry and restores the
// earlier value on exit; a team's start orders the write before every worker's read.
inline std::atomic<int> scorch_call_thread_ceiling{0};

// With no call in flight (nothing in this library reads it then), the ceiling is the value
// torch's OpenMP backend reports on this thread, its pool width (omp_get_max_threads()), capped
// at the processors, which is what a setting in force gives (see above).
__attribute__((noinline)) static inline int scorch_thread_ceiling() {
  const int ceiling = scorch_call_thread_ceiling.load(std::memory_order_relaxed);
  if (ceiling > 0) return ceiling;
  const int procs = scorch_num_procs();
  const int pool = omp_get_max_threads();
  return pool < procs ? pool : procs;
}

#endif  // SCORCH_ABI_WATCH_OWNER

// --- Per-host autotune overrides (optional, generated, gitignored) -----------
#if defined(__has_include)
#  if __has_include("scorch_policy_tuned.h")
#    include "scorch_policy_tuned.h"
#  endif
#endif

// --- Tunable policy constants (defaults tuned on an i9-14900K = the safe fallback) ----
// Per-kernel work grain: minimum "work" per worker thread. The work measure
// differs per call site, so the grain does too (flop vs A_nnz vs nnz*k).
#ifndef SCORCH_GRAIN_SPMSPM
#  define SCORCH_GRAIN_SPMSPM 3000L        // prebuilt spmspm_csr; work = A_nnz*avg_B_row
#endif
#ifndef SCORCH_GRAIN_SPMM
#  define SCORCH_GRAIN_SPMM 150000L        // prebuilt spmm_csr_float_v2; work = A_nnz*k
#endif
#ifndef SCORCH_GRAIN_DEFAULT
#  define SCORCH_GRAIN_DEFAULT 500L        // codegen A_nnz-path default arg
#endif
#ifndef SCORCH_GRAIN_CODEGEN_SPGEMM
#  define SCORCH_GRAIN_CODEGEN_SPGEMM 1500L  // codegen 2-phase SpGEMM flop path (heavier
                                             // generic kernel -> smaller grain than prebuilt)
#endif

// Minimum number of structurally-empty output ELEMENTS before the drop-in SpMM
// zeroes them with one pre-loop parallel span instead of a serial memset per row.
//
// This gates an A/B arm, not the shipped path. The drop-in SpMM zeroes an empty
// output row in the row loop that was going to visit it anyway (spmm.h, zero_mode
// 2), which needs no threshold at all: it spawns no second team and makes no second
// pass, so there is nothing for a size gate to protect. The constant survives
// because the pre-loop span is still one of the arms that path is priced against,
// and that arm needs the gate it was measured with.
//
// The value: measured on an Intel Core i9-14900K, the span arm beats the serial one
// by 2.099x (float32) / 3.152x (float64) on the 205 panel cells it fires on, and
// LOSES on 19 of the float32 ones, by up to 1.9x. Those losses sit entirely below an 8 MB
// output span and, within that band, on the cells with the most arithmetic after
// the zero -- the cost of the first team is paid by whatever runs next. 512K
// elements is where the gate was left; it is not the value that makes the span arm
// safe, because no value does.
#ifndef SCORCH_SPMM_ZERO_SPAN_ELEMS
#  define SCORCH_SPMM_ZERO_SPAN_ELEMS 524288L
#endif

#ifndef SCORCH_ROWS_PER_THREAD
#  define SCORCH_ROWS_PER_THREAD 16L      // >= this many rows per worker
#endif
// Rows per worker for the SpMM specifically. 16 is a proxy for "enough work to be
// worth waking a worker", and it is a proxy the SpMM does not need: it knows the
// work exactly (nnz*k) and scorch_nthreads already divides that by the grain. The
// proxy is wrong in the one direction that matters, because a row is not a fixed
// amount of work -- it is deg*k. A pruned ResNet-50 bottleneck layer is 64 rows of
// degree 288, so at k=512 it carries 9.4 M multiply-adds, which is 62 grains of
// work, and 16-rows-per-worker throttles it to 4 workers on a 24-core host. Those
// cells run at 0.53-0.63x of MKL, which splits the free dimension instead. 1 says
// the row axis can feed one worker per row and lets the work term do the bounding
// it was already doing.
//
// This can only change a decision where rows/16 is itself below the core count --
// under 384 rows on a 24-core host -- AND the per-row work clears the grain, which
// is deg*k > 9375. Every matrix with more rows than that gets the identical thread
// count, so the GCN and autoencoder shapes, and reddit, are untouched by
// construction rather than by measurement.
// Independent accumulator chains in the prebuilt SpMV row loop (kernels.h). 1 is what ships
// and what the disassembly shows the compiler produces on its own; see scorch_spmv_row for why
// the compiler will not widen it. Raise only once a grid on both hosts says so.
#ifndef SCORCH_SPMV_ACCUM
#  define SCORCH_SPMV_ACCUM 1
#endif

#ifndef SCORCH_SPMM_ROWS_PER_THREAD
#  define SCORCH_SPMM_ROWS_PER_THREAD 1L
#endif
// Whether the composition adoption below may give a call one worker per ROW, rather than one
// per SCORCH_ROWS_PER_THREAD rows, when the call runs on the caller's full-width team.
//
// The 16-rows-per-worker ceiling bounds how wide a team the call opens, because on a private team
// every worker is a thread to wake and, under libgomp, a pool to resize. A multi-worker drop-in
// call under libgomp now runs on torch's own intra-op team via at::parallel_for, which is always
// the full width: every pool thread wakes whatever the count, and the count only decides how many
// of them take rows. On that path the ceiling no longer buys anything it was there to buy, and it
// still holds a 71-row product with 212536 nonzeros (kl02) to 4 of 24-32 workers. The caller tells
// the policy which path it is on (`full_team`); the drop-in SpMM passes it under libgomp only, so
// LLVM's runtime (the M5), whose private teams do pay per worker, keeps the 16-row ceiling. The
// fused Linear kernel does not pass it yet.
//
// It can only change products with fewer than 16 rows per pool thread (under 384 rows at pool 24)
// that clear the adoption's grain: every GCN and autoencoder layer in the workload harness has
// 16 or more rows per thread and resolves exactly as before (test_thread_policy_full_team.py).
//
// Measured 2026-10-05, float32, release builds of one source with the switch at 0 and 1, the
// production launch path (atparallel, pool 24), split by whether the resolver's count changes
// (base/candidate time, geometric mean; >1 means the candidate is faster):
//
//   AMD EPYC 9334, 2 processes per build, cells where any pass stalled on the node dropped (MKL's
//   time moving >2x between passes, or both libraries at 4-6 ms a call):
//     115 few-row matrices, k=1..32   back to back 1.075 (0 cells >10% slower, 59 faster)
//                                     in a pipeline 1.116, cold 1.041 (5 slower, 69 faster)
//                                     behind MKL: 137 -> 101 back to back, 32 -> 3 cold
//     held-out 128-256-row layers     1.042 / 1.053 / 1.144
//     cells the switch cannot touch   0.98-1.03 (the node's own drift between passes)
//   Intel Core i9-14900K: an earlier version of this comment reported 1.012 / 1.009 / 1.003 there.
//     That build chose its launch from the OpenMP header, which on that machine was intel-openmp's
//     while the process ran libgomp (see scorch_omp_is_libgomp), so `full_team` was never passed
//     and the switch could not fire: those numbers were an A/A of identical code. Measured again
//     once the runtime is asked, release builds with the switch at 0 and 1, 2 processes per build
//     per protocol, pinned, 1590 cells of which the switch changes the count in 381 (mostly 4, 8
//     or 16 workers -> 24):
//     changed cells                   1.193 back to back, 1.206 in a pipeline, 0.582 COLD
//                                     cold against MKL: 2.324 -> 1.484, behind MKL 9 -> 14
//     cells the switch cannot touch   0.999 / 1.002 / 1.000
//     The cold loss is the wake: after the eviction sweep the pool is asleep, and waking 24 workers
//     costs the i9-14900K about 200 us (a 4-worker call read 31-34 us cold, the same call on 24
//     workers 218-250 us, MKL 280-310 us). The EPYC 9334 does not pay it (cold 1.041 above): on
//     cold calls the two hosts disagree, and the switch is on here as it was before this was
//     measured.
#ifndef SCORCH_SPMM_FULL_TEAM_ROWS
#  define SCORCH_SPMM_FULL_TEAM_ROWS 1
#endif

// Calibration builds only; 0 ships, and then both uses fold away. 1 makes every drop-in SpMM call
// run on one worker; 2 makes every call from a caller with a pool adopt it as a product past the
// grain does (min(pool, row ceiling)). Two builds differing only in this constant time the same
// products on one worker and on the pool with every other decision -- chunk width, partition mode,
// the stealing grain -- left as production makes it, which changing SCORCH_GRAIN_SPMM would not.
#ifndef SCORCH_SPMM_FORCE_TEAM
#  define SCORCH_SPMM_FORCE_TEAM 0
#endif

// Minimum NONZEROS per worker, as an alternative statement of the same "enough work
// to be worth waking a worker" requirement that SCORCH_ROWS_PER_THREAD states in
// rows. 0 keeps the row proxy alone, which is what ships.
//
// The row proxy and the raise above between them still leave one class stranded, and
// it is the class the SuiteSparse residual is now made of. Meszaros/kl02 is 71 rows
// holding 212536 nonzeros: rows/16 gives FOUR workers, and the raise cannot lift it
// because the raise is bounded by nnz*k, which at k=2 is 425072 units -- one grain
// and a bit. So a 1.7 MB L3-resident product runs on four threads and reads 0.593 of
// MKL, while per thread we are faster than MKL. Stating the requirement in nonzeros
// instead of rows lifts the ceiling to min(nnz/N, rows), and the work term
// (nnz*max(k,16) / grain) still does the bounding, so a tiny product cannot be
// over-threaded by this.
//
// max() with the row proxy, never min(): this can only ever RAISE the ceiling, so
// nothing that is fast today can be reclassified by it.
#ifndef SCORCH_SPMM_NNZ_PER_THREAD
#  define SCORCH_SPMM_NNZ_PER_THREAD 0L
#endif
// Real arithmetic each worker must get before the COMPOSITION ADOPTION hands it one.
// 0 keeps the adoption ungraded, which is what ships.
//
// The adoption is currently all-or-nothing: clear nnz*max(k,16) >= the grain and the
// whole host team is taken, miss it and the count falls back to the policy's, which
// for anything under one grain is ONE. That cliff is why pricing the gate on real
// arithmetic instead is risky rather than obviously right: a Cora output layer is
// 13264 nonzeros at k=7, which is 92848 multiply-adds, and it would go from 24
// workers to 1 -- the same defect in the other direction as the 12625-unit product
// that takes the whole team today. Grading the adopted count by real arithmetic gives
// it 6 instead, and leaves anything above a handful of grains at the host count.
#ifndef SCORCH_SPMM_ADOPT_GRAIN
#  define SCORCH_SPMM_ADOPT_GRAIN 0L
#endif

// A ceiling on the FINAL resolved worker count, applied after both the policy count and
// the composition adoption. 0 is off; a positive value is that many workers; -1 means
// scorch_pcore_count(), the host's performance-core count; **-2 means the pool the caller
// advertises**, which is the value the measurements chose.
//
// -2 is the rule worth shipping and the other two are not. The SpMM currently ceilings at
// omp_get_num_procs() in three places -- the base bound inside scorch_nthreads, the row-proxy
// raise, and the adoption -- and that is 32 against torch's pool of 24 on an Intel Core
// i9-14900K and 18 against 6 on the M5. Capping at the pool instead reads, on the cells it moves:
//
//     x86 f32   1.2033 / 1.2395 / 1.2249 / 1.2349 / 1.2053 / 1.0787   at k = 1/2/4/8/16/64
//     ARM f32   1.2539 / 1.2729 / 1.2476 / 1.1686 / 1.0104            at k = 1/2/4/8/16
//
// positive at every width on both hosts, 6.3% whole-corpus on x86 float32 with TEN of 302
// matrices worse than 5% against the A/A arm's thirteen. No width gate and no chosen constant.
//
// The P-core count (-1) is a 32% LOSS on x86 -- 0.6841 at k=1 with z of -41.7, 186 of 302
// matrices worse than 5% -- and it only looked right on ARM because there the P-core count IS
// the pool. An earlier estimate synthesised from SCORCH_TUNE_THREADS arms said -1 was worth
// 1.1055 here; those arms force the BASE count, which the adoption then raises back to the
// pool, so the estimate was a reading of THIS rule mislabelled as that one.
//
// Every number below is SYNTHESISED from SCORCH_TUNE_THREADS arms, which force the base
// count that scorch_nthreads returns and not the final one -- the row-proxy raise and the
// composition adoption can both put it back, ceilinged at omp_get_num_procs(). So they
// size the effect and identify the value; they are not a measurement of this knob. This
// knob, applied after both raises, is the first instrument here whose value is the count
// the kernel actually launches on.
//
// This is a cap and not a force, and the distinction is most of the effect. Forcing a
// count also RAISES it on the cells that resolved below the value, and on the M5 that is
// ruinous -- over 676 cells, forcing six threads reads 0.726 against the resolved default
// because 216 of those cells resolve to a single thread and six is pure oversubscription
// there. A cap leaves every one of them untouched.
//
// Why the machine needs one at all: both hosts resolve above the pool the surrounding
// framework advertises. On the i9-14900K 48 of 231 cells land on 32, which is
// omp_get_num_procs(), inside a 24-thread torch pool; on the M5 128 of 676 land above 6,
// as high as 18, inside a pool of 6. Scored as a cap -- unchanged where it cannot fire,
// the ladder's tC arm where it can -- the P-core count reads, against A/A floors of
// 1.0021/0.9934 (x86 f32), 0.9957/1.0109 (x86 f64) and 1.0003/1.0004 (ARM f32):
//
//     x86 f32, cap 8   191/231 cells fire   1.0865 corpus   1.1055 firing    1 matrix -5%
//     x86 f64, cap 8   191/231 cells fire   1.0700 corpus   1.0852 firing    2 matrices -5%
//     ARM f32, cap 6   128/676 cells fire   1.0486 corpus   1.2850 firing    2 matrices -5%
//
// The P-core count beats the more obvious "never exceed the caller's pool" form: on the
// M5 they are the same number, but on the i9-14900K the pool is 24 and capping there is worth
// 1.0470 against 1.0865.
//
// ON as of the compiled-in three-builds on both hosts. Everything above was synthesised from
// force arms, which is not the same experiment -- lowering the count also changes what
// scorch_spmm_partition_mode derives from it, and cap 16 costing twelve x86 matrices more than
// 5% where 8 costs one and 24 costs none is a non-monotonicity parallelism alone does not
// explain. The promotion conditions were a compiled-in three-build reproducing it and a width
// sweep saying where it must stop firing. Both landed:
//
//   ARM, hookless, compiled in    +6.1% float32, +5.1% float64, positive at all six widths
//   x86, hookless, compiled in    float64 1.7% faster pooled (t -6.74); float32 0.55% (t -2.13)
//   the width sweep              all six widths positive on both dtypes on both hosts
//   correctness, compiled in      1099 passed on each host
//
// And where it stops firing is a TIME boundary, not a width: paired per cell against a same-code
// build, banded on the reference's own time, the cap is worth 2 to 13% above 20 microseconds and
// measurably nothing below it -- x86 float64 0.9805 / 0.9694 / 0.8739 across the 20-50us,
// 50-200us and >200us bands (t -3.70 / -5.01 / -3.41), x86 float32 0.9670 at 50-200us (t -3.66).
// ARM's matched buckets put the same boundary at 21 microseconds. Cells slower than the reference
// fall 134 -> 127 (float32) and 140 -> 124 (float64) against a common reference reading.
//
// One declared cost, left in deliberately: x86 float32 under 20 microseconds is 0.34% slower at
// t +4.04 over 2316 observations. A threshold has been considered three times and refused three
// times for three different reasons; the current one is that the resolver has the work and the
// effect follows the time, so a work threshold cuts on the wrong axis and made float32 worse when
// synthesised.
//
// -2 is the caller's pool -- the override when the caller passed one, otherwise what the
// framework configured. Deliberately not omp_get_num_procs(), which is the defect being
// corrected: on the i9-14900K 48 of 231 cells resolved to 32 inside a 24-thread torch pool.
#ifndef SCORCH_SPMM_NT_CAP
#  define SCORCH_SPMM_NT_CAP (-2L)
#endif

// Which work measure bounds the BASE thread count. 0 is nnz*max(k,16), which is what ships; 1 is
// nnz*k, the real arithmetic.
//
// The floored measure is a time proxy: flooring the k term at a cache line is right for throttling
// a bandwidth-bound product and overstates a k=1 product SIXTEENFOLD. The raise gate and the
// adoption gate were both corrected to read the real arithmetic for exactly this reason; the base
// bound was not, and its comment has recorded "the same correction on the base bound has never
// been priced" since.
//
// Priced now, on 169 ARM matrices, float32, as firing-cell ratio against an
// environment-shape-matched control, with each arm's own inert-set floor in parentheses:
//
//     k=1  1.2377(0.998)   k=4  1.3105(1.003)   k=8  1.2546(1.008)   k>=16  inert
//
// against a cap at the P-core count reading 1.2570 / 1.2779 / 1.2498 / 1.1695 over the same
// cells. It recovers the cap's whole gain where the cap works, and both knobs together add
// nothing over either alone. float64 agrees: 1.2217 / 1.2682 / 1.1981.
//
// The reason to prefer this to a cap is that at k >= 16 max(k,16) IS k, so the two measures are
// the same number and this knob cannot change anything -- inert at wide k by construction rather
// than by measurement, which leaves every wide workload untouched. It also cannot conflict with
// the nonzero-expressed row ceiling, since it corrects the base bound and leaves the ceiling's
// raise to apply afterwards.
//
// It is also self-limiting on big work: at k=1 a matrix needs SCORCH_GRAIN_SPMM nonzeros per
// worker, so reddit-scale products still resolve to the whole machine and only small and medium
// ones lose workers.
//
// Still 0. This is one host. Two hosts have disagreed about thread counts before and the x86
// grid is queued; nothing here changes until it agrees.
#ifndef SCORCH_SPMM_BASE_WORK_TRUE
#  define SCORCH_SPMM_BASE_WORK_TRUE 0
#endif

// Which work measure bounds the RAISE below (the base bound's counterpart; see the block that reads
// this in scorch_spmm_nthreads). 0 keeps real arithmetic, `nnz*k`, which is what ships. 1 reads the
// time proxy `nnz*max(k,16)`, which raises the count on the few-row very-high-degree class the raise
// currently strands -- kl02 4 to 11 workers, nw14 4 to 24, bibd_17_8 8 to 18 on a pool of 24.
//
// A compiled-in constant and not only a hook, because the question it answers is a comparison
// against MKL and a hooks object cannot ask that one: 54 getenv lookups a call is 18.9 us on an AMD
// EPYC 9334, which manufactures a deficit on a 25 us kernel. Arm against arm inside one hooks
// object is safe and is how the numbers below were taken; against MKL it takes two release objects.
//
// STILL 0, and the reason is a measured regression rather than a missing measurement. On an Intel
// Core i9-14900K it is +25.9% (float32, z=3.86) and +32.8% (float64, z=3.36) per matrix on exactly
// the three matrices that are the deficit, across eleven cells with not one regression among them,
// inert on the other 265 and on every guarded workload. On the M5 it costs kl02 6% at k=1 and 20%
// at k=2 on float32, reproducibly over three rounds against a floor within 0.7% of 1.000. The M5
// has no MKL, so that is a trade of absolute ARM performance on two cells against x86 cells that
// are losing to a competitor -- which is a decision to be taken deliberately and not by a default.
#ifndef SCORCH_SPMM_RAISE_ON_FLOORED
#  define SCORCH_SPMM_RAISE_ON_FLOORED 0
#endif

// Whether the final cap declines to undo what the nonzero-expressed row ceiling deliberately
// asked for. 1 respects it, 0 lets the cap win.
//
// The two rules correct OPPOSITE errors on populations that do not overlap. The ceiling raises
// the count where the row proxy understated it -- kl02, 71 rows of degree 2993, from 4 workers
// to 22 -- and the cap lowers it where the floored work measure overstated it. On the x86 width
// board they between them cover the whole loser set: 71 of 75 cells for the cap and the
// remaining 4, which are kl02 at k=2,4,8 and nw14 at k=2, for the ceiling.
//
// The cap is applied last on purpose, so the composition adoption cannot raise the count back
// after it, and that placement means it would otherwise pull the ceiling's 22 down to 8. There is
// no measurement saying 8 is acceptable for kl02: the ceiling's 1.1109 (float32, z=3.38) and
// 1.1542 (float64, z=3.18) were both taken at its widened count. Hence the floor, and hence the
// knob -- the alternative composition has to be measurable, not assumed.
// The work (nnz*k, width NOT floored at 16) at or above which the thread cap declines to act
// when acting would disable the E-core recruit. 0 means the cap never declines.
//
// Ten million, as of the same promotion as SCORCH_SPMM_NT_CAP, and it is a hybrid-pool rule that
// is STRUCTURALLY INERT on a uniform one rather than a second policy. The recruit is only at
// stake when the resolved count reaches twice the caller's pool; on x86 the pool is 24, the gate
// is at 48 and the count is at most 32, so this condition provably cannot fire there and the cap
// stays unconditional -- which is the configuration every x86 number above was measured in. On
// the M5 the pool is 6, the gate is 12 and the count reaches 18, so it does fire, and the
// threshold is where the autoencoder grid crosses over: the team is worth 2.18x above eighty
// million units of work and costs 19% below ten million. See the block that reads it in
// scorch_spmm_nthreads for that grid.
#ifndef SCORCH_SPMM_RECRUIT_MIN_WORK
#define SCORCH_SPMM_RECRUIT_MIN_WORK 10000000L
#endif
#ifndef SCORCH_SPMM_NT_CAP_FLOOR_CEIL
#  define SCORCH_SPMM_NT_CAP_FLOOR_CEIL 1
#endif
// Conditions on the nonzero-expressed row ceiling above. 0 disables a condition, which
// reproduces the ungated rule that measures null. The measured region is rows <= 128 and
// mean degree >= 192 on an Intel Core i9-14900K; a plateau, not an edge -- rows in
// {96,128,192} crossed with degree in {192,256} all read 1.108-1.164 with z of 3.2-3.9.
#ifndef SCORCH_SPMM_CEIL_MAXROWS
#  define SCORCH_SPMM_CEIL_MAXROWS 128L
#endif
#ifndef SCORCH_SPMM_CEIL_MINDEG
#  define SCORCH_SPMM_CEIL_MINDEG 192L
#endif
// Whether the widened count is capped at the caller's thread pool instead of at
// omp_get_num_procs(). This was the candidate fix for the measured x86/ARM disagreement, and it
// is now the confirmed one -- see the measurement recorded just above the constant.
// Pool FLOOR on the row ceiling: the rule applies only where the caller's pool is at
// least this wide. 0 disables the floor, which is today's behaviour.
//
// This is the mirror of SCORCH_SPMM_PARTITION_GATE_MAXTHREADS. Compiled in, the ceiling
// reads 1.3066 (f32) / 1.4011 (f64) inside its gate on a 24-thread x86 host with the
// harmed tail below the A/A floor, and on a 6-thread ARM host no gain in gate (0.9887 /
// 0.9753) with about 2% off outside it on float64 (per-matrix z -2.15 over 260 matrices).
// The rule takes a few-row product from 4 workers to 22 on the first host and from 4 to 6
// on the second -- there are only six to have -- so the sign is set by how much machine
// the shape was failing to use, not by the shape and not by the ISA. A floor states that
// directly, and on a host below it the whole block is unreachable, so the ARM cost goes
// away as dead code rather than as a tuned constant.
// State the row condition as the MECHANISM instead of as a row count: the rule applies
// where the row proxy is below the width available, rows/SCORCH_ROWS_PER_THREAD < pool,
// which on a 24-thread host is rows < 384 against SCORCH_SPMM_CEIL_MAXROWS's 128.
//
// This form was built, measured and removed once as a null: over the 130 cells (NINE
// matrices) where the two forms differ it read 1.0053, and its pool-capped variant 1.0370,
// against a 1.0015 floor -- z of 0.15 and 1.27 aggregated per matrix. It is back because
// the production-path scoreboard says the three worst ratios in the whole corpus are
// exactly there: rn50's 256-row block at 0.638 gets 16 workers of 24, and kl02 and nw14 at
// 71 and 73 rows get 4 of 24. A 9-matrix null at low power is not evidence against a
// mechanism whose target has since been identified by a different measurement.
#ifndef SCORCH_SPMM_CEIL_ROWBIND
#  define SCORCH_SPMM_CEIL_ROWBIND 0
#endif

#ifndef SCORCH_SPMM_CEIL_MINTHREADS
#  define SCORCH_SPMM_CEIL_MINTHREADS 0L
#endif

// MEASURED on both hosts, 2026-08-28, so this is no longer "off until both hosts have run it".
// M5, 97 matrices stratified on rows x degree, kernel timer, two replicates per dtype, six arms
// each naming the same five knobs: inside the shipped gate the UNCAPPED rule reads 0.9272 and
// 0.9311 on float32 (z -6.4, -6.3) and 0.9822 / 0.9779 on float64, and the CAPPED rule reads
// 1.0025 / 1.0041 and 1.0000 / 1.0001 on the same matrices in the same runs. The cap is therefore
// the entire ARM cost of this rule, exactly by the mechanism this comment predicted: num_procs is
// 18 against a pool of 6 here, so uncapped the rule recruits twelve efficiency cores, and capped
// it widens four workers to six. On x86 the cap costs nothing (1.1059 / 1.1978 against
// 1.1125 / 1.1926).
//
// Default flipped to 1 on that evidence. It changes no emitted code today: `ceil_cap_pool` is
// read only inside `if (nnz_per_thread > 0 && ...)`, and SCORCH_SPMM_NNZ_PER_THREAD ships at 0,
// so the whole block folds away in a release build -- verified by compiling an x86_64 -O3 object
// before and after. What it changes is that a build which turns the ceiling on gets the form that
// is neutral on ARM, rather than the form that costs it 7%.
//
// The pool FLOOR below is what this makes unnecessary: an arm setting MINTHREADS=12 against a
// pool of 6 read the A/A floor as predicted, confirming the floor reads the caller's pool, but
// with the capped rule already neutral there is nothing left for a floor to protect.
// Also cap the SpMM worker count at the PHYSICAL CORES the process can run on.
//
// A sparse row loop is bound by memory, not by issue width, so a second thread on the same
// physical core adds contention and fork/join cost without adding bandwidth. Where the
// caller's pool is sized from LOGICAL CPUs -- which is what torch does by default; on an
// AMD EPYC allocation of 32 CPUs over 16 cores torch.get_num_threads() reports 32 with
// nothing set -- the policy runs both SMT siblings of every core.
//
// This feeds SCORCH_SPMM_NT_CAP rather than acting on its own, so it composes with that
// block's measured recruit decline instead of pre-empting it. The effective cap becomes the
// smaller of the caller's pool and the physical core count, which is inert on both existing
// hosts by construction: the Intel Core i9-14900K min(24, 24), the M5 min(6, 18).
//
// NOT the P-core cap an earlier measurement rejected: capping the i9-14900K at its EIGHT
// P-cores discarded sixteen real E-cores and cost 32%. Physical cores there are 24, so its
// pool is untouched. The two counts are exported separately -- scorch_phys_cores_avail()
// and scorch_pcore_count() -- because they are easy to conflate and differ by exactly the
// factor that matters inside a cgroup.
//
// Off by default until measured on two hosts, per the convention for a new policy.
// Row-split partition (see scorch_spmm_row_imbalance). SPLIT_REFN is the fixed reference width the
// imbalance is stated against -- NOT the host's thread count, so the same matrix splits the same way
// everywhere and a result never depends on OMP_NUM_THREADS. SPLIT_MIN_IMBALANCE is how far past its
// fair share the widest row has to be: 2 against a reference of 64 means one row holding more than
// 3.1% of the nonzeros. SPLIT_MIN_NNZ keeps the O(refn log rows) probe off products too small for
// the split to matter. 0 in SPLIT_MIN_IMBALANCE disables the whole mechanism.
#ifndef SCORCH_SPMM_SPLIT_REFN
#  define SCORCH_SPMM_SPLIT_REFN 64L
#endif
#ifndef SCORCH_SPMM_SPLIT_MIN_IMBALANCE
#  define SCORCH_SPMM_SPLIT_MIN_IMBALANCE 0L
#endif
#ifndef SCORCH_SPMM_SPLIT_MIN_NNZ
#  define SCORCH_SPMM_SPLIT_MIN_NNZ 150000L
#endif
// SPLIT_MIN_DEGREE is a MEAN-DEGREE floor, and it is derived from what the wrapper costs rather
// than fitted to a corpus. The wrapper reduces by walking every output row once -- one memcpy for
// a row that was not split, a memcpy plus adds for one that was -- so it adds about rows*k*elem
// bytes of write traffic and as much read traffic, against nnz*k nonzeros of arithmetic. That
// ratio is rows/nnz, the reciprocal of the mean degree, and it is paid whether or not the split
// helps: on a matrix with three million rows and nine nonzeros each, one monster row buys a little
// balance and the extra pass costs a full extra output. So the floor's natural scale is the segment
// width itself -- at mean degree equal to one segment the split at most doubles the row count.
//
// Measured on an Intel Core i9-14900K, ours/MKL before against after (MKL timed inside each
// process, so this is immune to drift between the two builds):
//
//   mean degree >= 1000   nw14 12396, kl02 2993, connectus 2202     1.1843 (f32)  1.3259 (f64)
//   mean degree <  1000   lp_osa_14 136, case39 26, FullChip 9      0.4474        0.6057
//
// It is also checked BEFORE the imbalance probe, because it is two integer operations and the probe
// is sixty-four binary searches: on a corpus where the probe ran on everything above the nonzero
// floor, cells the gate declined still read 0.9730 against a 1.0021 floor on float32.
// The most wide rows the split will describe. One per equal-nonzero cut is the structural bound --
// a wider row swallows a cut rather than adding one -- so the reference width caps it, and this is a
// stack array rather than an allocation.
#ifndef SCORCH_SPMM_SPLIT_REFN_MAX
#  define SCORCH_SPMM_SPLIT_REFN_MAX 1024
#endif
#ifndef SCORCH_SPMM_SPLIT_MIN_DEGREE
#  define SCORCH_SPMM_SPLIT_MIN_DEGREE 256L
#endif

// Is the row-split machinery compiled at all? A release object with the mechanism off should not
// merely skip it at run time -- it should not contain it, because the redirection the split needs
// costs one instruction per ROW inside the claim loop when it is a runtime check rather than a
// template parameter, and per-row overhead is exactly what matters on the matrices with more rows
// than nonzeros. Measured on the M5 before this guard existed: the float64 claim loop grew by seven
// instructions, one of them a cbz on the redirection pointer at 2% into the function, which is
// inside the row loop and not hoisted out of it.
#if defined(SCORCH_TUNE_HOOKS) || SCORCH_SPMM_SPLIT_MIN_IMBALANCE > 0
#  define SCORCH_SPMM_SPLIT_ENABLED 1
#else
#  define SCORCH_SPMM_SPLIT_ENABLED 0
#endif
#ifndef SCORCH_SPMM_SEG_MIN
#  define SCORCH_SPMM_SEG_MIN 256L
#endif
// How much of B one unit should be able to keep resident. An L1-scale figure: the measured point is
// a 600000-row matrix of mean degree 9 at k=64, where a 256-nonzero unit -- 64 KB of B -- read 1.690
// of the unsplit kernel and an 11445-nonzero unit -- 2.9 MB -- read 1.057. Swept, not assumed.
#ifndef SCORCH_SPMM_SEG_BFOOT_KB
#  define SCORCH_SPMM_SEG_BFOOT_KB 64L
#endif
// How far under a fair share at the reference width the makespan excess is asked to be. The bound is
// nnz/N + seg, so seg = nnz/(refn*OVER) puts the excess at 1/(refn*OVER) of the matrix: at 64 and 8
// that is nnz/512, six percent over ideal on 32 workers. Raising it buys balance and costs per-unit
// overhead; the numbers that set it are in the comment on scorch_spmm_seg_width.
#ifndef SCORCH_SPMM_SEG_OVER
#  define SCORCH_SPMM_SEG_OVER 8L
#endif
#ifndef SCORCH_SPMM_NT_CAP_PHYS
#  define SCORCH_SPMM_NT_CAP_PHYS 0
#endif

#ifndef SCORCH_SPMM_CEIL_CAP_POOL
#  define SCORCH_SPMM_CEIL_CAP_POOL 1
#endif
// Output size, in multiples of the last-level cache, above which the SpMM's row
// partition is turned off. See the measured table at the gate itself in spmm.h: the
// partition's gain decays monotonically with output size and goes negative past a
// few times the LLC, because home ranges scatter the output store stream across as
// many DRAM regions as there are workers where the global counter keeps it
// near-sequential. 0 disables the gate.
//
// Swept on an Intel Core i9-14900K over a corpus of 56 matrices with a large A (204
// float32 / 183 float64 cells, same-code floor 0.996/0.998). The geomean is flat across
// every threshold to within 0.3%; what the threshold buys is the TAIL. Fraction of cells
// more than 10% slower than what ships: 0.0%/0.5% at 1x LLC, 0.0%/0.5% at 2x, 1.5%/1.6%
// at 4x, 2.5%/3.8% at 8x, 2.9%/4.9% ungated. Broken out by output megabytes the partition
// gains 1.13-1.14x below 16 MB and 1.04-1.07x from 16-64 MB, then flattens; the harm is
// confined to 144-256 MB, where 8x reads 0.921/0.954 and ungated 0.915/0.950 while 1x and
// 2x hold 1.00.
// 2x rather than 1x because 1x also switches the partition off through the 16-64 MB band
// that still pays (1.0573 against 1.0730 on float32, 1.0252 against 1.0407 on float64).
// Whether the row partition is switched off when the policy resolved a single worker.
// With one worker there is no second core to keep A resident for and nothing to steal, so
// the partition can only cost the per-row difference between walking a home range and
// claiming from the counter. Provably inert at two workers or more, and off by default
// anyway -- not because the argument is weak but because flipping it would change what the
// `p3` arm means on the tiny cells partway through a study whose other arms are already
// measured. Priced as its own arm first, then flipped.
#ifndef SCORCH_SPMM_PARTITION_SOLO_OFF
#  define SCORCH_SPMM_PARTITION_SOLO_OFF 0
#endif
#ifndef SCORCH_SPMM_PARTITION_MAXOUT_LLC
#  define SCORCH_SPMM_PARTITION_MAXOUT_LLC 2L
#endif
// Which row-handout the SpMM uses by default. 0 = one global atomic counter, which is
// what ships today and what costs A its inter-call L2 residency; 3 = contiguous home
// ranges with stealing from the back of a victim's range. Compile-time so that
// "shipped" is a build flag: the two-build comparison is then a flag flip on one
// source tree rather than two trees that have to be kept in step.
#ifndef SCORCH_SPMM_PARTITION_DEFAULT
#  define SCORCH_SPMM_PARTITION_DEFAULT 3
#endif
// Independent nonzero streams in the exact-width narrow-k kernel, or 0 to leave those
// widths on the register-block kernel and its whole-row lane mask.
#ifndef SCORCH_NARROWK_EXACT_UNROLL
#  define SCORCH_NARROWK_EXACT_UNROLL 4
#endif
// Whether the exact-width kernel reduces its unroll on rows shorter than it. Off until
// both hosts have measured it; the harm it addresses is ARM-side and measured.
// Whether the exact-width kernel's unroll is chosen once per call from the mean row
// length instead of once per ROW from that row's length. The per-row clamp
// (SCORCH_NARROWK_EXACT_SHORT) costs 1.0% pooled on x86 float32 -- 1.0257 -> 1.0157 over
// 2880 padded cells -- and the reason is not the compare: the switch the clamp feeds stops
// being predictable once neighbouring rows take different unrolls. A per-call decision from
// nnz/rows has no per-row branch at all and still gives a degree-1.6 graph an unroll of 1,
// which is the shape the ARM tail is made of. 0 leaves the configured unroll alone.
// Minimum mean degree (nonzeros per row) for the exact-width narrow-k kernel. 0 disables
// the floor. At 1 the kernel is refused on any matrix holding fewer nonzeros than rows,
// where its per-row setup has nothing to amortise -- see the measurement in spmm.h.
#ifndef SCORCH_NARROWK_EXACT_MINDEG
#  define SCORCH_NARROWK_EXACT_MINDEG 0L
#endif

// Width 1 in the exact-width narrow-k band, and the mean degree it is admitted at.
//
// The band {2,3} replaces a register-block tile kernel whose mask wastes 6 lanes of 8 under
// AVX2 and 2 of 4 under NEON. Width 1 replaces something else -- a loop carrying a single
// accumulator, which no mask width describes -- so it is a different trade and gets its own
// admission rather than inheriting the band's floor. On ARM float32, lowering the band floor
// to 1 is worth 1.0243, 1.0460 and 1.1174 at mean degree 8-64, 64-256 and >=256, and costs
// 6.8% below degree 8 (z-3.1 over 32 matrices), so the win is conditional on degree.
//
// The conditioning cannot be expressed with SCORCH_NARROWK_EXACT_MINDEG, which gates the whole
// band: widths 2 and 3 measure 0.90-0.93 under every floor value tried, in every degree band,
// on two independent runs. Hence a second constant rather than a reused one.
//
// 0 disables width 1 entirely, which is what ships.
// Multi-row register blocking: how many consecutive output rows one kernel call takes, and the
// nonzero count below which it declines.
//
// The kernel exists (spmm.h, AVX2+FMA) but its dispatch has only ever been inside
// SCORCH_TUNE_HOOKS, so a release binary does not contain it. Measured on an Intel Core i9-14900K,
// 302 matrices, 1208 cells per dtype, kernel timer, against an A/A floor of 0.995-1.009:
//
//   ROWS=2         float32                    float64
//   nnz 200k-1M    1.1043 (k=4) 1.1171 (k=8)  1.1365 (k=4) 1.0932 (k=8)
//   nnz >1M        1.1332 (k=4) 1.1434 (k=8)  1.1232 (k=4) 1.0862 (k=8)
//   degree 8-32    1.1253 (k=4) 1.1256 (k=8)  1.1243 (k=4) 1.0890 (k=8)
//   degree <8      0.9882 (k=4, z-0.4)        0.9922 (k=4, z-0.5)
//
// Every negative band for ROWS=2 has |z| < 1, i.e. inside the same-code floor, so on this corpus
// ROWS=2 is neutral-or-better everywhere and wins 9-14% where B rows get re-read: mid-to-large
// nonzero counts at moderate degree, which is what amortising the B loads across two output rows
// is for. The cells behind MKL fall 96 -> 59 at float32 k=4, 17 -> 6 at k=8, 38 -> 31 and 11 -> 6
// on float64 -- the largest reduction any single lever has produced.
//
// ROWS=4 is NOT the same answer: it loses at k=4 (0.9730 float32, z-2.0) and only beats ROWS=2 at
// float32 k=16 (1.1604 against 1.0983). So the row count is not "more is better" and 4 is not the
// default even where it is instantiated.
//
// 0 disables the kernel, which is what ships until a compiled-in three-build on both hosts agrees
// with the hooked grid above. MINNNZ 0 means no nonzero gate; it exists because the wins concentrate
// above about 200k nonzeros, so if the three-build finds a small deficit on tiny matrices the fix
// is a gate that already exists rather than a new mechanism.
//
// The row count is per dtype, on the same grounds as SCORCH_SPMM_HALFVEC_F32/_F64 below: the
// compiled-in gate on both hosts found the mechanism worth having on float32 and worth nothing on
// float64. Read by cell count against MKL -- which is the goal as set, and not the same as a
// geomean -- ROWS=2 on float32 cleared 7 cells at k=8 on an AMD EPYC 9334 and broke none, against
// a same-code floor that moved +0/-1, and took an Intel Core i9-14900K's float32 deficit from 43
// cells to 34. On float64 both hosts read null: the EPYC's A/A arm alone moved 6 cells (float64
// cells sit closer to the MKL line), ROWS=2 moved +7/-6 and ROWS=4 +7/-5, and the i9-14900K read
// it as a wash with a regression at deg<8 k=16. So float64 is 0 and not "0 for now": the grid that
// would justify a non-zero value is the one that measured it null.
//
// A single -DSCORCH_SPMM_MULTIROW_ROWS=N still sets both, so every harness written before the split
// keeps meaning what it meant.
//
// RE-MEASURED once the single-row loops became functions of their own (spmm.h, the outlined row
// loops before spmm_csr_v2_core), and float32 stays 0 on that evidence. Every gain above was taken
// against the general row loop, where the register-block kernel took 25-33% longer on SuiteSparse
// (5-15% on DLMC) at float32 k=8-32 than the same kernel compiled on its own. Against the outlined
// loop, on an AMD EPYC 9334, float32, the 200-matrix screening sample, both run orders, ROWS=2 --
// itself outlined the same way, so the two kernels compiled on equal terms -- read (outlined
// single-row time / two-row time):
//   back to back  SuiteSparse k=8 0.967/0.975, k=16 0.974, k=32 0.923/0.900 (63 of 200 cells more
//                 than 10% slower, 5 of 400 in the A/A); DLMC k=8 1.017/1.032, k=16 1.012/1.016,
//                 k=32 0.997/1.006
//   cold          1.006-1.044 on both collections, inside the A/A's drift
// So the two-row kernel's measured advantage was over a badly compiled loop, not over the kernel,
// and what is left of it is a 1-3% DLMC gain at k=8-16 against a 3-10% SuiteSparse loss.
#ifndef SCORCH_SPMM_MULTIROW_ROWS
#  define SCORCH_SPMM_MULTIROW_ROWS 0
#endif
#ifndef SCORCH_SPMM_MULTIROW_ROWS_F32
#  define SCORCH_SPMM_MULTIROW_ROWS_F32 SCORCH_SPMM_MULTIROW_ROWS
#endif
#ifndef SCORCH_SPMM_MULTIROW_ROWS_F64
#  define SCORCH_SPMM_MULTIROW_ROWS_F64 SCORCH_SPMM_MULTIROW_ROWS
#endif
// Whether ANY instantiation wants the kernel, which is what decides whether the mechanism is
// compiled at all. The per-dtype value then folds the branch away inside the instantiations that
// do not want it, exactly as the half-vector flag does.
#define SCORCH_SPMM_MULTIROW_ANY \
  (SCORCH_SPMM_MULTIROW_ROWS_F32 > 1 || SCORCH_SPMM_MULTIROW_ROWS_F64 > 1)
// Let multi-row take the width that is exactly the half vector -- four floats, two doubles -- using
// 128-bit registers, instead of leaving it to the single-row 128-bit kernel.
//
// These are two different fixes for the same cost, and until now the code could apply only one of
// them at that width. `multirow_ok` excludes it deliberately, so that an arm could never swap two
// kernels in one step; this constant is how that exclusion gets lifted on purpose.
//
// Why the width is worth a second mechanism. The dense width sweep on an AMD EPYC 9334 (23 widths,
// both dtypes, 50 matrices) puts the below-MKL count on ONE curve once it is plotted against the B
// row's footprint in BYTES rather than its element count: 43 and 30 cells at 8 bytes, 15 and 10 at
// 32, 3 and 3 at 64, zero by 80. Both dtypes lose at the same byte width, not the same element
// count, so the cause is at cache-line granularity: a gathered B row pulls a 64-byte line and uses
// N*sizeof(T) of it.
//
// Multi-row does NOT fix that by reuse, and it is worth being exact about this because the obvious
// story is wrong. The kernel loads ROWS *different* B rows per iteration -- one per output row's
// stream, at A1_crd[p[r] + t] -- so there is no line to share unless the grouped rows happen to
// name the same column, which is a property of the matrix and not of the width. What it adds is
// memory-level parallelism: ROWS independent streams, ROWS loads outstanding, ROWS independent FMA
// chains. That predicts a gain roughly flat in width, and that is what is measured -- 9.2%, 8.2%,
// 7.7%, 12.4% at 20, 24, 28 and 32 bytes, correlating with the waste factor at -0.45, the wrong
// sign for a reuse story.
//
// So the two mechanisms at this width are independent: the single-row 128-bit kernel drops the mask
// (11.5 emitted instructions per nonzero against the masked path's 13.5), and multi-row adds
// streams. Being unable to have both is the gap this constant closes.
//
// Ships at 0: the mechanism is new and unmeasured, and the exclusion it lifts was measured.
#ifndef SCORCH_SPMM_MULTIROW_HALFVEC
#  define SCORCH_SPMM_MULTIROW_HALFVEC 0
#endif

// The narrow-k register block's B-row prefetch. Ships at 1, which is what it has always done; the
// constant exists because its COST was never measured and is larger than it looks.
//
// The run-ahead is one loop iteration -- two nonzeros, about four cycles -- and the prefetch-depth
// hook's own comment argues that four cycles cannot cover the ~40-cycle L3 hit the narrow-k deficit
// lives in. So the value was already doubted. The cost, on the emitted AVX2 loop at float32 k=4:
// the prefetch and its bounds test are 9 of 23 instructions per two nonzeros, and removing them
// takes 11.50 instructions per nonzero to 7.00. The guard is most of that -- a compare, a branch, a
// second index load, a second multiply and a jump back, because the compiler emits it as a side
// block rather than folding it into the body.
//
// Whether that converts into time is a separate question and depends on whether these kernels are
// issue-bound or latency-bound at the widths that lose, which is exactly what the arm measures.
#ifndef SCORCH_SPMM_ROW_PREFETCH
#  define SCORCH_SPMM_ROW_PREFETCH 1
#endif

// How far ahead that prefetch reaches, in NONZEROS. Ships at 2 -- one loop iteration -- which is
// what the literal in the loop has always been, and which nothing ever chose: the depth-swept
// kernel (scorch_spmm_row_regblock_pf) is a different function, it exists only in the instrumented
// build, and at float32 width 4 it is unreachable because the half-vector kernel claims the row
// before that dispatch is reached. So the one width where five of the eight cells behind MKL on
// both hosts live has never been measured at any run-ahead but 2.
//
// The two predictions are opposite and both are supported by something already measured, which is
// why this is worth an arm rather than an edit:
//
//   * LATENCY-BOUND. Two nonzeros is about four cycles, and the gathers on the fat-row cells walk a
//     B of 6.32 MB (connectus at width 4), which is an L2 miss and an L3 hit -- roughly 40 cycles.
//     A run-ahead that covers four of forty covers nothing. This predicts DEEPER wins, and it fits
//     the shape of the deficit: our cost per nonzero falls more slowly with dense width than MKL's,
//     which is what a latency bound looks like when wider k gives more work per gather to hide it
//     behind.
//   * ISSUE-BOUND. On the emitted AVX2 loop at float32 width 4 the prefetch and its bounds test are
//     9 of 23 instructions per two nonzeros; removing them takes 11.50 instructions per nonzero to
//     7.00. This predicts ZERO wins.
//
// A depth of 0 disables the prefetch, which is the same object SCORCH_SPMM_ROW_PREFETCH=0 builds --
// two spellings of one arm, kept because the sweep wants 0 in the same axis as 8/16/32.
#ifndef SCORCH_SPMM_REGBLOCK_PFD
#  define SCORCH_SPMM_REGBLOCK_PFD 2
#endif

// The minimum row length, in nonzeros, at which the register block runs four nonzero streams
// instead of two (NVEC 1 and 2 only: float32 k <= 16, float64 k <= 8). 0 compiles the loop out.
//
// Mechanism (spmm.h, at the loop): two streams give each vector accumulator one FMA per two
// nonzeros, so a row cannot run faster than one FMA latency per two nonzeros; at NVEC 1 and 2 the
// ports could do better. Consecutive rows overlap in the out-of-order window, so only a row longer
// than the reorder buffer can reach past is bound by its own chains. 64 nonzeros is about 400
// uops of the loop, the scale of that buffer on current x86 cores.
//
// Measured 2026-10-05 on one core of an Intel Core i9-14900K, a standalone copy of the loop, 27
// matrices chosen one per (mean degree band x B footprint band) from the SuiteSparse and DLMC dims,
// B from 1 KB to 3 MB at k=4; four streams on rows of >= 64 nonzeros against two, time ratio:
//   mean degree >= 100   k=4: 1.08-1.62 P-core, 1.09-1.84 E-core;  k=8: 1.00-1.49 / 0.97-1.42
//                        (k=8 gains only where B fits in L1; elsewhere 0.97-1.05)
//   mean degree 56-98    k=4: 0.99-1.20 / 0.99-1.17
//   mean degree < 56     rows mostly below the length test; the standalone copy compiled its
//                        two-stream loop differently from the kernel's own (-funroll-loops gave it a
//                        trip-count prologue), so its 0.71-1.03 there is a statement about that copy
// On the same matrices MKL's one-core time was 1.30-1.44x ours at k=4 before this change.
//
// Where the length is tested. Per row, inside the kernel, it cost 4-9% on matrices with no row this
// long (i9-14900K, in one process: lns_511, scrs8-2c, uni_chimera_i3, extr1b, rows of 3-56
// nonzeros, a short row being about 20 cycles), against an A/A of the same cells inside 1%. So the
// outlined row loop asks once per stolen chunk, from the row bounds it is about to read, and a
// chunk without such a row runs the loop exactly as before; only the general loop and the fused
// Linear never take it.
#ifndef SCORCH_SPMM_REGBLOCK_LONGROW
#  define SCORCH_SPMM_REGBLOCK_LONGROW 64
#endif

// Whether that run-ahead walks the NONZERO STREAM or stops at the row boundary. Ships at 0, which is
// the row-clipped form the loop has always had.
//
// Two separate defects, and one edit fixes both, which is why this is a constant and not a gate.
//
//   THE COST is a loop-invariant bound evaluated once per iteration. `pA + PFD < pA_end` cannot
//   change inside a row, yet it costs a compare, a branch, a redundant index load, a redundant
//   multiply and a jump back on every iteration, because the compiler lays the guarded prefetch out
//   as a side block. Measured over 4584 SuiteSparse matrices, removing the prefetch and its guard
//   outright is worth 1.6% to 9.8% wherever B fits comfortably in cache -- which is 90% of all
//   cells, because there is no miss there for a prefetch to cover.
//
//   THE BENEFIT is crippled by the clip. A row of two nonzeros gets NO prefetch at all and a row of
//   three gets exactly one, so the population that most needs coverage -- many short rows with a B
//   footprint outside the cache -- is the population the current code least serves. At width 32,
//   115 of those 4584 matrices are more than 10% SLOWER without the prefetch (usroads 3.43x,
//   sx-superuser 2.85x, hvdc2 1.93x, the whole FlowIPM22 uni_chimera family), all of them with a
//   large row count and a low-to-moderate mean degree.
//
// The row boundary is not a boundary the memory system has: A1_crd is contiguous across rows, and a
// worker walks a contiguous range of it. So the fix is to clamp the run-ahead to the end of the
// nonzero array rather than to the end of the row, which is branch-free (a compare and a cmov
// against a loop-invariant bound) and strictly less control flow than what ships. Any index it
// reads is a valid column index, so the address it prefetches is always inside B.
//
// PRE-REGISTERED PREDICTION, and it can fail: this must be at least as fast as the no-prefetch build
// wherever B is under a quarter of the cache (the guard is gone) AND at least as fast as the shipped
// build on those 115 (the coverage is extended rather than removed). One object beating both arms
// everywhere. If it does not do both, the prefetch has no defensible form and deleting it is what is
// left -- which is a result, not a reason to reach for a width rule.
#ifndef SCORCH_SPMM_REGBLOCK_PFSTREAM
#  define SCORCH_SPMM_REGBLOCK_PFSTREAM 0
#endif
#ifndef SCORCH_SPMM_MULTIROW_MINNNZ
#  define SCORCH_SPMM_MULTIROW_MINNNZ 0L
#endif

// The multi-row kernel's raggedness refusal: the largest ratio of a group's nonzeros to its
// common-prefix nonzeros that the group may have and still be taken. 0 disables the test, which
// is what ships today, so a release object is byte-unchanged until a measurement moves it.
//
// WHY THIS AND NOT A DEGREE THRESHOLD. The kernel's win is memory-level parallelism -- ROWS
// independent B loads in flight where the per-row kernel has one row's worth -- and it only has
// that over the COMMON PREFIX, min(len) iterations with every stream live. Past the prefix each
// row's tail runs serially through one stream, so a group of unequal rows pays the register
// pressure of ROWS accumulators and collects the parallelism of one. The kernel's own comment
// says so: "on a power-law matrix [the tails] are not [nearly empty], and the kernel degrades
// toward the per-row one; that is a property to measure per family, not to hide."
//
// The measurement that made this necessary. EXACT_HI_F32=1 with MULTIROW_ROWS_F32=2 wins 11-20%
// at float32 width 2 and 10-35% at width 8 on uniform-degree matrices, on both x86 hosts, and
// loses on exactly the irregular ones: connectus 0.602 (Intel Core i9-14900K) and 0.817 (AMD EPYC
// 9334) against same-code floors of 1.080 and 0.983, the lhr family 0.820-0.845, cari 0.850,
// lp_osa_14 0.852, com-Amazon 0.885, as-caida 0.934. The loss is flat per NONZERO, 0.01-0.04 ns,
// not per row -- connectus has 512 rows and loses 49 microseconds, which no per-row cost can pay
// for. A per-nonzero loss on ragged rows is the serial-tail mechanism and nothing else.
//
// Mean degree separates the two populations in the data (0 losers of 46 between degree 8 and 16,
// 7 of 12 above 128) but it is not the mechanism, and a first attempt to justify a degree bound
// from row-amortisation arithmetic was refuted by its own fit: it put the per-row saving at
// -0.00 ns and predicted 0.982 where 1.068 was measured. Raggedness is per-GROUP, is what the
// kernel actually depends on, and costs one extra A1_pos load inside a test that already loads
// its neighbours.
#ifndef SCORCH_SPMM_MULTIROW_RAGGED
#  define SCORCH_SPMM_MULTIROW_RAGGED 0
#endif

// The multi-row kernel's mean-degree window: admitted only when nnz/rows is at least MINDEG and
// below MAXDEG. 0 disables each end independently, which is what ships, so a release object is
// byte-unchanged until a measurement moves it.
//
// TWO BOUNDS, TWO MECHANISMS, AND THEY FIRE ON DIFFERENT HOSTS. The kernel wins by having ROWS
// independent B loads in flight where the per-row kernel has one row's worth. That fails at both
// ends of the degree range and the two x86 hosts lose on disjoint sets of matrices:
//
//   MINDEG -- below about four nonzeros a row a two-row group holds eight nonzeros in total and
//   frequently contains an empty row, so the common prefix cannot cover the kernel's own prologue:
//   2*NVEC accumulators zeroed, the minimum-length scan, two tail loops. The AMD EPYC 9334's
//   width-2 losers are exactly this population and none of them is ragged -- com-Amazon at mean
//   degree 0.2 (0.885), as-caida_G_084 at 3.1 (0.934), _G_083 at 3.1 (0.935), _G_073 at 3.0
//   (0.945), _G_038 at 2.8 (0.945), relat8 at 3.9 (0.905, and it admits 1.000 of its nonzeros at
//   every raggedness setting). A floor at 4 takes the EPYC's width-2 loser count from 7 to 1 and
//   costs nothing anywhere: at width 3 the effective geomean is 1.1196 against 1.1198 for admitting
//   everything.
//
//   MAXDEG -- a long row issues enough independent loads by itself, so the extra streams add
//   nothing while their register pressure is paid per nonzero. The Intel Core i9-14900K's losers
//   are this population: connectus at mean degree 2202 (0.602), cari at 382 (0.850), body_decoder
//   at 323 (0.858), lp_osa_14 at 136 (0.852), bottleneck at 133 (0.895), the lhr family at 21
//   (0.82-0.85).
//
// The two bounds are NOT symmetric in how well they are established, and the difference matters:
//
//   The floor is supported by a mechanism, by six matrices on one host, and by being free on the
//   other -- nothing between degree 0 and 4 wins at any width on either host.
//
//   The ceiling is HOST-CONDITIONAL and therefore stays 0. A cost model in mean degree -- per-row
//   cost P/deg plus per-nonzero cost W, fitted to ns-per-nonzero against 1/deg, weighted by
//   nonzeros because the variance of ns-per-nonzero is far larger on a short kernel -- says
//   multi-row costs the i9-14900K +0.0049 ns a nonzero and saves it 0.08 ns a row, which crosses at
//   mean degree 16.7. That estimate is stable on that host: 18.1, 18.1, 16.7 and 18.7 as the
//   residual trim goes 1.0, 0.9, 0.8, 0.7, and a 200-sample bootstrap over matrices implies a
//   crossover in 173 of them with median 17.6 (p10 13.5, p90 47.9). It also lands on the gap in the
//   measured data, where the winners stop at 18.6 and the losers start at 21.3.
//
//   On the EPYC 9334 the same fit implies NO crossing under any weighting or trim -- multi-row is
//   0.0086 ns a nonzero CHEAPER there -- and the bootstrap implies one in 12 of 200 resamples. That
//   is not a weaker version of the i9-14900K's answer, it is the opposite answer, and it matches
//   the measured populations: the EPYC's losers are all at the low-degree end and it has 12 winners
//   above degree 20 at width 3 that a ceiling would give away.
//
//   So a compiled-in ceiling would be right on one x86 host and a pure give-away on the other. This
//   is the same conclusion SCORCH_NARROWK_EXACT_MINDEG reached about its own value a few hundred
//   lines above -- "host-conditional, so a value chosen on one host must not be compiled in for
//   both" -- and it gets the same answer: the constant stays 0 and exists so a compiled-in A/B can
//   measure it. Without weighting by nonzeros the same fit swings between no crossing and 7.6, so
//   the estimate is weighting-dependent and the weighting is justified as inverse-variance rather
//   than by the answer it gives.
//
//   The earlier withdrawal of this model was wrong, and specifically it was wrong about the
//   estimator rather than the model. That fit was unweighted and it was fitted across TWO kernel
//   swaps at once -- the band replaces the exact-width kernel with the general path, and multi-row
//   then replaces that -- with a model that has terms for one. It returned a per-row saving of
//   -0.00 ns and no implied crossing. Weighted, the same two-swap difference is the one that
//   predicts the boundary, because at width 2 both swaps are what actually happens.
#ifndef SCORCH_SPMM_MULTIROW_MINDEG
#  define SCORCH_SPMM_MULTIROW_MINDEG 0
#endif

// Unswitch the multi-row admission out of the row loop: instantiate the worker body twice, once
// with the multi-row dispatch compiled in and once without, and pick per call. 0 keeps the single
// instantiation that ships today, so a release object is byte-unchanged until a measurement moves
// it.
//
// THE DEFECT THIS ADDRESSES. Enabling the multi-row kernel costs the widths where it PROVABLY
// CANNOT RUN, and the cost scales as 1/degree -- the signature of a per-row tax, not of a kernel:
//
//   i9-14900K, width 1 (exact kernel owns it, multi-row refused)  0.9635 / 0.9652 / 0.9882 / 1.0036
//   i9-14900K, width 4 (half-vector width, multi-row refused)     0.9566 / 0.9756 / 1.0145 / 1.0032
//   EPYC 9334, width 4                                            0.9696 / 0.9751 / 1.0101 / 1.0153
//   EPYC 9334, width 2 with the band at 2, so exact owns it       0.9119 / 0.9754 / 1.0057 / 1.0224
//
// reading across mean-degree bands 0-4 / 8-20 / 20-128 / 128+, against same-code floors inside 1%
// except where noted. The band-only arm, which carries no multi-row, reads 0.9985 / 0.9989 /
// 1.0038 / 1.0152 on the i9-14900K at width 1 -- flat. So the tax belongs to the multi-row
// constant and not to the band, at a width where the kernel it enables cannot execute.
//
// WHY IT IS NOT SIMPLY A BRANCH. `multirow_ok` is already hoisted out of the row loop, and a
// perfectly-predicted not-taken branch does not cost 8.8%. What costs is that the discarded block
// STORES to C_values and reads A1_pos, so the compiler must assume the two alias and reload per
// row throughout the loop -- the same hazard the split plan's scalars carry a comment about a few
// hundred lines above: "a store to C_values may alias them -- and per-row loads are what decide a
// matrix of mean degree 9". A comment at the multirow_ok hoist site already records that -O3 does
// not hoist loop invariants out of this lambda on its own. `if constexpr` removes the block from
// the instantiation rather than asking the optimizer to prove it dead.
//
// THE COST, which is why this is a constant and not just a fix: the worker body is instantiated
// twice, so the object grows, and code size is itself one of the candidate mechanisms for the
// deficit above. Whether unswitching wins net has to be measured, per width and per degree band,
// on both x86 hosts.
// Read each row's own nonzero bounds ONCE, before the multi-row guarded block, instead of after
// it. Default 0.
//
// The mechanism, measured rather than supposed. The guarded block stores to C_values, and the
// compiler cannot prove that store does not alias A1_pos, so on the widths where the multi-row
// kernel DECLINES it reloaded A1_pos[i] and A1_pos[i+1] after the branch -- a cost per ROW, in
// inverse proportion to row length. On an AMD EPYC 9334 it measured 2%: unswitching the block out
// of the loop entirely made 22 of 26 and 25 of 26 low-degree matrices faster at widths 1 and 4
// (median 1.019 and 1.021, float32).
//
// But unswitching pays for it by instantiating the whole worker body twice, and that cost 1-2.3%
// at mean degree >= 20 at every width on both dtypes -- faster on only 1 to 5 of 16 matrices per
// cell -- so it was rejected as a net regression. This constant is the other half of that result:
// keeping the two bounds in registers removes the reload without duplicating any code, so it
// should take the low-degree gain and leave no high-degree cost.
//
// PREDICTIONS, each falsifiable in a named direction. At widths 1 and 4 below mean degree 20 it
// reproduces the unswitch gain, ~2% on float32, on a similar majority of matrices. At mean degree
// >= 20 it is NEUTRAL at every width, where the unswitch read 0.977 to 0.987 -- if it is not, the
// high-degree cost was never the duplicated instantiation and that explanation is wrong. And at
// widths 2, 3 and 8 it equals the ungated arm, because the bounds it caches are the ones the
// single-row path was going to read anyway.
#ifndef SCORCH_SPMM_MULTIROW_HOIST
#  define SCORCH_SPMM_MULTIROW_HOIST 0
#endif
#ifndef SCORCH_SPMM_MULTIROW_UNSWITCH
#  define SCORCH_SPMM_MULTIROW_UNSWITCH 0
#endif
// Take the multi-row admission test out of the ROW loop without duplicating the whole worker.
//
// Why a third arm on the same question. Direct attribution (two hosts, three stages) says the two
// hosts pay for different things, and UNSWITCH does one good thing and one bad thing at once:
//
//   Intel Core i9-14900K -- the cost is the PER-ROW ADMISSION BRANCH. Placement is flat (identical
//     source at a build path one character longer read 0.9951/0.9995 at widths 1 and 4, past-floor
//     1 and 0), code presence is nearly flat (0.9920/0.9972), and only the candidate moves, 0.9711
//     at width 1 with 29 of 60 cells past their own floor. UNSWITCH removes that branch, so it
//     gains here.
//   AMD EPYC 9334 -- the cost is the code being PRESENT. At width 4 the arm with the branch folded
//     away at compile time reads 0.9772, WORSE than the candidate's 0.9822 (15 cells past floor
//     against 8). UNSWITCH instantiates the worker body twice, so it loses here.
//
// So the gain is branch removal and the cost is the second instantiation, and they are separately
// priced. This splits at the ROW LOOP instead: `multirow_ok` is decided once per call, before the
// parallel region, so the loop can be entered through a compile-time tag and the test disappears
// from the loop while the worker's setup, its work-stealing claim loop and its zero-slice drain
// stay single-bodied. That is strictly less duplication than UNSWITCH for the same branch removal.
//
// Two things this deliberately does NOT assume. The duplication that remains is the row loop, and
// the row loop is where every kernel lives -- so this is less code than UNSWITCH but not a little
// code, and whether that is enough is a measurement, not a deduction. And a later reading changed
// what "code presence" means on Zen4: shortening an unrelated kernel there costs 1-5% on five
// widths that never execute it while lengthening it costs nothing, which is alignment rather than
// volume. Under that reading a duplicating arm need not be charged at all. Both readings predict
// something, they disagree, and this arm is how they get separated.
//
// 0 leaves the row loop exactly as it shipped: no lambda wraps it, and `MR_PRETESTED` is a plain
// `false` so `(false || multirow_ok)` folds back to `multirow_ok`. The wrapper matters -- UNSWITCH
// measured a forwarding lambda at 14 instructions of 164596 with its own constant off, which is
// why the `#if` here surrounds only the lambda's opening and closing lines and the loop body is
// shared text rather than duplicated source.
#ifndef SCORCH_SPMM_MULTIROW_LOOPSPLIT
#  define SCORCH_SPMM_MULTIROW_LOOPSPLIT 0
#endif
#ifndef SCORCH_SPMM_MULTIROW_MAXDEG
#  define SCORCH_SPMM_MULTIROW_MAXDEG 0
#endif

// The deep register-block kernel: the vector counts it serves, its depth, and its prefetch.
//
// It exists (spmm.h, guarded on AVX2+FMA). The dispatch now sits OUTSIDE the SCORCH_TUNE_HOOKS
// guard so a release object can contain the mechanism and a compiled-in A/B can measure it without
// the hooks per-call tax -- but with the depth below at 0 the guard is a `const int` zero, the `if`
// folds, and none of the deep instantiations are emitted. That folding is what the per-symbol
// emission check verifies; it is not assumed. Measured on 302 matrices with the kernel timer,
// against the shipped register block:
//
//   nvec   float32 (8 lanes)      float64 (4 lanes)
//   1      0.8034 (k=4), 0.8124 (k=8)   0.8392 (k=4)
//   2      **1.0396 (k=16)**            **1.0448 (k=8)**
//   4      unmeasured                   1.0154 (k=16)
//
// The two dtypes win at widths a factor of two apart and at the SAME vector count, which is why
// the range below is stated in nvec and not in k -- a rule in k would have been right on one
// dtype and wrong on the other by exactly the lane ratio. At nvec=1 the kernel displaces a
// specialised narrow path (exact-width, or the half-vector block at k=4) and loses 16-20%; at
// nvec=2 it displaces the generic register block and wins.
//
// Decomposed, the gain is the prefetch's ABSENCE: at k=16 float32, depth alone reads 0.9633 and
// turning the deep kernel's prefetch off is worth 1.0792 on top of that.
//
// Both signs were then re-measured in RELEASE-shaped objects, on 89 matrices over 10 passes, after
// correcting two handicaps that were not depth (the kernel hardcoded the full-width vector, and its
// remainder ran one accumulator chain where the kernel it replaces runs two).
//
//   nvec=1, depth 4   0.9528 on the target group at k=4, 0.8701 at k=8, 0.7674 on the control at k=8
//   nvec=1, depth 8   0.8323 and 0.8503 on the target group; 0.7193 and 0.7491 on the control
//   nvec=2, depth 4   1.0516 pooled at k=16, and 1.0339/1.0609/1.0551/1.0482/1.0828 by degree band
//
// Depth 8 is worse than depth 4 on every group at every firing width, four comparisons out of four,
// so the nvec=1 loss is an ordering and not a layout accident. The mechanism that fits both signs:
// the three loads per nonzero (the B-row gather, A_val, A1_crd) are paid once per nonzero whatever
// the width, while the FMAs scale with the vector count. At nvec=1 the loads dominate and extra
// accumulators are dead weight carrying a prologue, a remainder loop and register pressure. At
// nvec>=2 each nonzero feeds 2, 3 or 4 FMAs against the same three loads, the dependency chain
// becomes the limiter, and depth pays. NOTHING has yet measured nvec 3 or 4 at depth 4, which is
// the same mechanism's untested prediction -- so the range stays off.
//
// One caution for whoever measures this next: an object built with UNROLL=4 reads about 2.3% fast
// at k=4 against an object built with UNROLL=0, at every window setting, INCLUDING windows that
// exclude nvec=1 so the half-vector deep dispatch cannot fire. No instruction on that path changes;
// the folded-away block moves the inliner's cost model. Do not price a layout control at k=4.
//
// 2026-10-04/05, asked again with each kernel compiled on its own. Every reading above ran the deep
// kernel inside the general row loop, which was measured to compile the same kernel 25-33% slower
// or faster depending on what surrounds it, so the deep kernel was given an outlined row loop of
// its own (as the two-stream kernel has) and measured against the shipped build:
//
//   - Every row on the deep kernel: mean degree under 4 was the one band that lost (0.958-0.972
//     back to back on an AMD EPYC 9334), because a row shorter than the depth never enters the main
//     loop and still folds four accumulators. Rows shorter than the depth were then sent to the
//     two-stream kernel, which removed that band's loss.
//   - With a prefetch of the next group's B rows: 5-13% SLOWER on SuiteSparse (up to 72 of 200
//     cells by more than 10%), the same prefetch cost an earlier measurement found for the
//     two-stream kernel.
//   - At two vectors a row: DLMC gained, SuiteSparse rows of mean degree 4-16 lost up to 8% in one
//     of two jobs. Two vectors already give four accumulator chains, the FMA latency.
//   - At one vector a row, the form with a mechanism behind it (two chains against a four-cycle
//     FMA): an AMD EPYC 9334 (Zen 4, AVX-512 encodings) gained in two jobs, float32 k=4 and k=8 by
//     3-9% and float64 k=4 by 2-3.4%. An Intel Core i9-14900K (AVX2), on 300 held-out matrices:
//     12-20% SLOWER, float32 k=8 0.806 SuiteSparse / 0.874 DLMC and float64 k=4 0.804 / 0.881, with
//     72-84 of 150 cells more than 10% slower, while the widths it does not touch read 0.98-1.00.
//
// The two x86 hosts disagree in sign and nothing measured explains why, so a gate on the host
// would be fitted to two machines. The outlined loop is not in the tree: it was scorch_spmm_rows_
// regblock (spmm.h) with its kernel call replaced by scorch_spmm_row_regblock_deep<T, 1, FULL, 4,
// false, V> for rows of at least four nonzeros, entered from the same two call sites.
//
// SCORCH_NARROWK_DEEP_UNROLL 0 disables the kernel, which is what ships. NVEC_HI 0 means "no
// vector-count restriction", so a hooks arm that sets only the depth behaves exactly as it did
// before this range existed.
#ifndef SCORCH_NARROWK_DEEP_UNROLL
#  define SCORCH_NARROWK_DEEP_UNROLL 0
#endif
#ifndef SCORCH_NARROWK_DEEP_PF
#  define SCORCH_NARROWK_DEEP_PF 1
#endif
#ifndef SCORCH_NARROWK_DEEP_NVEC_LO
#  define SCORCH_NARROWK_DEEP_NVEC_LO 0
#endif
#ifndef SCORCH_NARROWK_DEEP_NVEC_HI
#  define SCORCH_NARROWK_DEEP_NVEC_HI 0
#endif
// Minimum row length, in nonzeros, for the deep kernel to take a row. 0 means no minimum, which
// is how the deep arm behaved before this existed, so an arm written against the older build
// fires exactly where it used to.
//
// 0 IS THE ONLY VALUE THE EVIDENCE CURRENTLY SUPPORTS. The mechanism below is sound and verified;
// the THRESHOLD has no measured value yet, because the sweep that produced "24 to 32" measured a
// different kernel pair. See "WHY THE PROBE'S CROSSING DOES NOT TRANSFER" below. Setting this to
// a nonzero value is an experiment, not a policy.
//
// WHAT THE GATE DOES. A row shorter than the minimum takes no branch of its own: `took_d` stays
// false and control falls through to the `scorch_spmm_row_regblock` call already below the deep
// dispatch, which is the kernel that ships. So every row runs either the incumbent or the deep
// kernel, never a third thing, and the quantity gated on is a row length.
//
// WHAT THE DEEP KERNEL ACTUALLY COSTS ON A SHORT ROW, corrected. An earlier version of this
// comment said a short row would otherwise run "the deep kernel's one-chain remainder". That is
// false and `scorch_spmm_row_regblock_deep` says so twice: `static_assert(UNROLL >= 2, "the
// remainder below runs two streams, so UNROLL cannot be 1")`, and the remainder itself steps
// `pA += 2` over `acc[0]` and `acc[1]`, which is structurally the incumbent's own main loop.
// The comment above that remainder loop is the record of that CORRECTION, not a prediction of
// the defect -- an older comment predicted
// a short-row loss from a single-chain tail, and the tail was then fixed. Citing the prediction
// without the fix is citing a kernel version that no longer exists.
//
// The tail is bounded, and that bound is what makes the gate cheap to reason about. Below the
// two-stream remainder sits a single `if (pA < pA_end)` doing ONE straight-line FMA into acc[0],
// not a loop -- so at most 3 nonzeros of any row fall outside a full body, and no row ever runs a
// multi-nonzero single-accumulator chain. The probe's remainder IS a loop and can run up to seven
// nonzeros that way.
//
// So on a row shorter than UNROLL the deep kernel runs the incumbent's exact arithmetic, and the
// only difference left is the FOLD: the deep kernel reduces UNROLL accumulators with UNROLL-1
// dependent adds (`r = acc[0]; for u: r = V::add(r, acc[u])`, a left fold, depth 3 at UNROLL=4)
// where the incumbent reduces two with one add at depth 1. Two extra dependent vector-add
// latencies per output vector, per row. That is the real cost this gate avoids. It is smaller
// than the one the earlier comment claimed, and it is still a cost.
//
// WHY THE PROBE'S CROSSING IS A LOWER BOUND AND A GUARD NEEDS AN UPPER ONE. A degree sweep ran
// the probe's four-chain arm against its two-chain arm over a ladder of row lengths. The probe's
// arms step 2 (two chains) and 4 (four chains) in source, so at a ladder point that is a
// multiple of eight -- a multiple of every arm's step -- NO arm has a leftover
// nonzero and the remainder is out of the comparison entirely. Ratios of four chains over two,
// with each point's distance from its own A/A floor:
//
//      degree      P-core            E-core
//           8   1.1347 (187x)   0.9817 ( 33x)
//          16   1.0790 (188x)   0.9482 (162x)
//          24   1.0042 (  8x)   0.9304 ( 82x)
//          32   0.9083 (183x)   0.8842 (386x)
//          64   0.7523 ( 99x)   0.7646 (812x)
//         128   0.7036 (117x)   0.6241 (800x)
//
// So the short-row penalty is real, resolvable, and P-CORE ONLY: the P-core pays 13.5% at eight
// nonzeros and 7.9% at sixteen, each nearly 190 times its floor, while the E-core is already
// ahead at every one of these degrees. The crossing on the P-core is bracketed by [24, 32] and
// the ladder has no point between.
//
// TWO axes still differ on those clean points, and both push the same way, which is what makes
// the comparison usable at all:
//
//   fold depth   The probe folds four accumulators as a TREE, depth 2. This kernel LEFT-folds
//                them, UNROLL-1 = 3 adds, depth 3. The incumbent folds two in one add, depth 1.
//                So the probe pays one extra dependent vector-add level per output vector per
//                row and this kernel pays two -- twice the per-row cost, against the same
//                per-nonzero gain.
//   body width   MEASURED rather than assumed, because this loop carries no unroll pragma and
//                the probe's does. On an Intel Core i9-14900K (g++ 11, -O3 -march=native
//                -funroll-loops) this kernel's machine body equals its SOURCE step in all nine
//                out-of-line instantiations -- 4.0 nonzeros per body at UNROLL=4, 8.0 at
//                UNROLL=8. So -funroll-loops left it alone, where in the probe it quadrupled
//                the two-chain arm and doubled the four-chain one to eight. A body of 4 against
//                8 means this kernel crosses a loop boundary twice as often per nonzero.
//
// Both raise this kernel's per-row cost relative to the probe's, so its crossing is AT OR ABOVE
// the probe's bracket, not below it. Neither can pull it down, which is the only reason a bound
// measured on one kernel says anything about the other.
//
// A row-length minimum is safe only when it is AT OR ABOVE the crossing: rows between the
// threshold and the true crossing take the deep kernel and lose. The probe supplies a lower bound
// on the crossing where the guard needs an upper one. **32 is therefore the smallest value that
// could be correct rather than a value known to be safe**, and that is why this ships at 0. The
// earlier short-row figure of 25.0% at degree 6 is withdrawn. The criterion is the four-chain
// arm's SOURCE step of 4 and not its machine body of 8: degree 6 is the only ladder point that is
// not a multiple of 4, so it is the only point where that arm ran its scalar remainder -- a
// SINGLE-chain loop, on two of the row's six nonzeros, which this kernel does not have. (Against
// the body instead, the rule would wrongly implicate 4 and 12 as well, and would miss that the
// EIGHT-chain arm, stepping 8, is contaminated at 4, 6 and 12. Only the clean points above are
// free of both.) Degree 6 was also the one short-row point whose own A/A floor was large, 5.3%.
// The clean points replace it and say the same thing more defensibly.
//
// MEASURED, AND THE DEEP ARM LOSES. The production pair has now been run against MKL on a sample
// of 60 DLMC matrices, three objects on an Intel Core i9-14900K, float32, pool 24. deep/base on
// our own kernel, with NVEC = ceil(k/8) as defined above this file's register-block kernel:
//
//     k   NVEC   deep/base   spilled vmovs in the innermost loop
//     2     1      1.0177    -- does not fire (negative control)
//     4     1      1.1002    not measured
//     8     1      1.1859    not measured
//    16     2      1.0494    not measured
//    32     4      1.0808    23
//
// It is slower at every width that fires and it turns k=4 and k=8 from leading MKL (0.9420,
// 0.8835) into trailing it (1.0293, 1.0362). k=2 is a negative control carried inside the effect
// arm rather than asserted: the deep kernel provably does not fire there, the two builds' outputs
// being bit-identical at k=1, 2, 3 and 33 and differing at 4, 8, 16 and 32.
//
// NO MECHANISM IS ESTABLISHED FOR THIS, and an earlier version of this comment claimed one. What
// is measured is that the deep kernel at NVEC=4 spills 23 times in its innermost loop where the
// shipped kernel spills zero at every NVEC, running 21.75 instructions per nonzero against 10.50.
// That is true and it does not explain the measured slowdown: NVEC=4 is k=32 alone, which is the
// THIRD worst of the four widths that fire, behind two widths at NVEC=1 that spill nothing. The
// largest regression, k=8 at +18.6%, is at NVEC=1 with four accumulators in a sixteen-register
// file. A mechanism that predicts the worst outcome at the widest register block predicts the
// opposite of what was measured.
//
// The reading was also taken where it could not see the effect. Only the NVEC=3 and NVEC=4 deep
// instantiations survive as out-of-line symbols; NVEC=1 and NVEC=2 are inlined and carry no
// symbol, so there is no disassembly for them. NVEC=3 is k=17..24 and is not a measured width at
// all. So both the spill count and the doubled prefetch volume (1.00 per nonzero against the
// shipped kernel's 0.50) are measured only at the two vector counts the measurement either never
// ran or ran at one width, and extrapolating them to NVEC=1 is exactly the move that fails when a
// mechanism is characterised where its effect is smallest.
//
// What the register budget is worth stating for: it is ALREADY enforced, weakly, by the switch
// that instantiates these kernels -- UNROLL=8 exists only at NVEC 1 and 2, while NVEC 3 and 4 are
// instantiated at UNROLL=4 only, under a comment saying NVEC*UNROLL accumulators must stay
// resident. The 16-accumulator case at NVEC=4, UNROLL=4 is the one that rule lets through, and
// the 23 spills are what that costs. Tightening it is defensible on the disassembly alone. It is
// not an explanation of the measured slowdown.
//
// A row-length minimum does not address any of this. Every candidate still standing is paid per
// nonzero or per row, not per row-length band, and the one cost that is measured -- the spill --
// is paid per body and so is paid on long rows too, which is where the chain lever was supposed
// to pay best. A measurement over all 3820 DLMC matrices is what settles it.
//
// WHAT THE THRESHOLD WOULD ACT ON, for when it has a value. Measured over all 3846 DLMC matrices
// from their CSR row pointers, and checked against an independent copy of the collection: 28.2%
// of rows are shorter than 32 and they hold 2.60% of the collection's
// nonzeros.
//
// Read the ROW distribution and not a per-matrix mean degree, and NAME THE ROW POPULATION,
// because which quantile exposes the substitution depends on it:
//
//                            p25   median      per-matrix mean degree
//   non-empty rows (3255080)  32      103       p25 25.60, median 102.40
//   all rows       (3402920)  26       97
//
// Non-empty is the right population -- empty rows never reach either kernel. On it the mean
// degree is wrong by a quarter at p25 (25.60 against 32) and invisible at the median (102.40
// against 103, 0.6%). Over all rows the contrast REVERSES: the median exposes it (97 against
// 102.40) and p25 hides it (26 against 25.60). So a reader who recomputed on the other
// population would find the p25 contrast gone and a median contrast nobody claimed. Both
// statements survive only if the population is stated, which is why it is stated here.
//
// AND NEITHER MEDIAN IS THE RIGHT CENTRE for this threshold. A row-length minimum is a question
// about ARITHMETIC, not about row counts, and the collection's nonzeros sit much further out
// than its rows: the NONZERO-WEIGHTED median row length is 240, with weighted p25 155 and p75
// 356. Half of DLMC's arithmetic is in rows of 240 nonzeros or more -- 2.3x the unweighted
// median and 7.5x the 32 under discussion -- which is why a minimum in the low tens forgoes so
// little work (2.60% at 32) while the deep kernel still serves the bulk of it.
// Structurally empty rows never reach either kernel -- the `pA_begin == pA_end` branch above the
// row-kernel call short-circuits them before the dispatch -- so the gate is never ASKED about
// 147840 of the 3402920 rows. Of the
// 3255080 that do reach it, 810906 are below 32, so the gate's FIRING RATE at 32 is 24.91%.
// Neither 28.2% (the predicate's truth rate over all rows) nor 23.83% (short rows over all rows)
// is that rate; both divide by a population including rows the gate never sees.
//
// A SAFETY THAT IS PARAMETERISED BY ANOTHER DEFINE. Under row redirection, the `REDIRECT &&`
// clamp above the row-kernel call sets `pA_end` to `pA_begin + sp_seg` for any row longer than
// `sp_wide_deg`, so for wide rows this
// gate reads a SEGMENT length rather than a row length. That is harmless only because
// `scorch_spmm_seg_width` floors at SCORCH_SPMM_SEG_MIN = 256, which clears any threshold anyone
// would plausibly set here. Both are overridable in the same hooks build, and an arm that lowers
// SEG_MIN below this minimum would send every wide-row segment to the incumbent -- the inverse of
// the intent, on exactly the rows where the deep kernel measured best. Any arm that moves SEG_MIN
// must check it against this value.
#ifndef SCORCH_NARROWK_DEEP_MINDEG
#  define SCORCH_NARROWK_DEEP_MINDEG 0
#endif

// Serve width 1 from the exact-width kernel instead of whatever owns it by default. On x86 float32
// that displaces the nonzero-axis gather (one vgatherdps covering eight nonzeros); everywhere else it
// displaces a register-block tile using one lane of four or eight.
//
// It pays above a degree threshold and costs below it, and the threshold differs by what is being
// displaced. The exact-width kernel's prologue is UNROLL*K zero stores and its epilogue
// (UNROLL-1)*K adds, both paid per row whatever the row holds, so its cost per nonzero FALLS as rows
// lengthen, while the gather's is roughly flat. Two curves like that cross once.
//
// Measured on both hosts, served-over-withheld within each degree band, the arms' degree thresholds
// chosen to be band edges so no arm is ever partial inside a band (on x86, two probes x two seeds x
// two dtypes, 302 matrices; on ARM, a sweep of degree thresholds, two seeds):
//
//   x86 float32:  deg<1 0.978-0.983 | 2-4 0.987-0.992 | 4-8 0.984-0.994 | 8-64 1.002-1.010
//                 | 64-256 1.100-1.117 | >=256 1.097-1.146
//   x86 float64:  deg<1 1.008-1.012 | 2-4 1.124-1.134 | 4-8 0.841-0.861 | 8-64 1.046-1.049
//                 | 64-256 1.112-1.133 | >=256 1.239-1.248
//   ARM float32:  pays in six of seven bands, deg<1 1.064 | 2-4 1.104 | 4-8 1.109 | 8-64 1.034
//                 | 64-256 1.046 | >=256 1.080; deg1-2 is unresolvable (1.021 z+1.5 in one run,
//                 0.968 z-1.4 in another, and 1.067/0.941 in two earlier runs of the same grid)
//
// Hence the values below. Eight on x86 keeps every win and drops every loss on float32, and on
// float64 keeps +4.8%, +12.9% and +24.0% in the three bands above it while dropping the 15.7% loss at
// degree 4-8. Zero on ARM, where serving pays in every band that resolves.
//
// Two costs stated rather than hidden. On x86 float64 a floor at eight also gives up a 12.4% win at
// degree 2-4 on 35 of 302 matrices: that band is a win, the band above it is a loss, and the band
// above that is a win, so the shape wants TWO bounds and one bound cannot express it. And on ARM,
// SCORCH_NARROWK_EXACT_DEGUNROLL -- which ships with this and is what turns ARM float32's weakest
// band from 0.968 to 1.004 -- costs about 1.8% at k=2 below degree 1 (z -2.9 on float32, z -4.6 on
// float64) while gaining 1-2% at degrees 1-4.
//
// Correctness: the two compiled objects differ, the kernel fires at k=1 in every degree band and
// at no other width (verified by output diff, since two summation orders cannot agree bitwise), 60
// matrices agree with a dense reference at atol=rtol=1e-3, and the full suite passes against the
// hookless candidate.
#ifndef SCORCH_NARROWK_EXACT_K1
#  define SCORCH_NARROWK_EXACT_K1 1
#endif

// Minimum mean degree (nonzeros per row) for width 1, when the above is enabled. 0 admits it at any
// degree. The value is ISA-conditional because what the kernel displaces is: see the grids above.
#ifndef SCORCH_NARROWK_EXACT_K1_MINDEG
#  if defined(__AVX2__) && defined(__FMA__)
#    define SCORCH_NARROWK_EXACT_K1_MINDEG 8L
#  else
#    define SCORCH_NARROWK_EXACT_K1_MINDEG 0L
#  endif
#endif

// Halve the exact-width kernel's unroll while the mean row is shorter than it, so a degree-1 matrix
// does not pay a four-accumulator prologue and a three-add epilogue to perform one multiply-add.
// Ships with SCORCH_NARROWK_EXACT_K1 because it is what makes width 1 viable in the low bands on ARM
// (float32 deg1-2 goes 0.9682 -> 1.0037 with it), and because on x86 float32 it is separately worth
// +4.5% at k=2 -- the width the exact kernel already serves -- winning in four of six degree bands by
// 2-13% with no band negative beyond its floor. It is inert at k=2 on x86 float64 (every band inside
// its floor) and costs about 1.8% on ARM at k=2 below degree 1. It cannot act at k>=4: it is read
// inside `if (exact_width && ...)` and SCORCH_NARROWK_EXACT_HI is 3.
#ifndef SCORCH_NARROWK_EXACT_DEGUNROLL
#  define SCORCH_NARROWK_EXACT_DEGUNROLL 1
#endif
// How many unrolls' worth of work a mean row must hold before the kernel takes an unroll that
// deep. The rule above halves while `mean_deg < UNROLL * MULT`, so MULT=1 -- today's shipped
// behaviour, and byte-neutral by construction -- sets UNROLL to the largest power of two no
// greater than the mean row.
//
// MULT=1 puts the kernel's worst setup-to-work ratio exactly AT each threshold. Setup is
// 2*UNROLL-1 scalar operations per row (UNROLL zero stores, UNROLL-1 adds), so a mean row of 4
// at UNROLL=4 pays seven to do four useful multiply-adds, while a mean row of 7 pays seven to do
// seven. The ratio is sawtoothed in degree and peaks where the unroll has just doubled. That is
// the shape the x86 float64 width-1 ladder measured and that the ISA-conditional floor above
// currently steps around rather than fixes: +12.4% at degree 2-4, -15.7% at 4-8, then +4.8%,
// +12.9% and +24.0% in the three bands from 8 up. A non-monotone admission curve with a floor
// placed above the dip gives up the band below it -- 35 of 302 matrices on that corpus.
//
// MULT=2 caps the ratio at 7/8 instead of 7/4 and moves exactly two bands (degree 2-4 from
// unroll 2 to 1, and 4-8 from 4 to 2), leaving degree >= 8 and degree < 2 alone. Whether that
// is the right number, and whether it holds at k=2 and k=3 where this rule also acts and where
// DEGUNROLL is separately worth +4.5% on x86 float32, is a ladder and not an argument. Default
// 1 until that ladder runs.
#ifndef SCORCH_NARROWK_EXACT_DEGUNROLL_MULT
#  define SCORCH_NARROWK_EXACT_DEGUNROLL_MULT 1L
#endif
// Per dtype, because the multiplier's effect DISAGREES IN SIGN ACROSS HOSTS on float64 while it
// agrees on float32. Both default to the shared constant above, so a build that sets neither is
// byte-identical to one that has never heard of these -- the same construction as
// SCORCH_NARROWK_EXACT_HI_F32/_F64 and SCORCH_SPMM_HALFVEC_F32/_F64, and for the same reason.
//
// The measurement, target group, mean degree 8-16, MULT=8 against the shipped MULT=1, five builds
// over five passes on each host:
//
//              float32                      float64
//   i9-14900K  k=2 1.2186  k=3 1.2061       k=2 1.0712  k=3 1.0458
//   EPYC 9334  k=2 1.1708  k=3 1.0999       k=2 0.9603  k=3 0.8819
//
// float32 is a two-host gain of 10-22%. float64 is +5 to +7% on one host and -4 to -12% on the
// other, and it is not noise: the MULT=2 arm, which cannot reach that band because a matrix of
// mean degree 8-16 still gets unroll 4 at that multiplier, reads inside the floor in all four
// cells on both hosts. So the effect is carried by the threshold and the two x86 hosts genuinely
// disagree about it on float64. float64 also regressed GCN k=7 on BOTH hosts, at 0.9871 and
// 0.9891.
//
// A single constant cannot express that, which is what these two are for. The header's own note on
// the four neighbouring vector constants says it first: "Two of them also disagree across hosts,
// which no single expression in bytes can say."
//
// Why not gate on the HOST instead: nothing the compiler knows distinguishes these two machines --
// both x86-64 with AVX2, differing in microarchitecture, cache hierarchy and pool shape. A gate on
// something the compiler cannot see is not a gate, it is a build flag someone has to remember.
// Leaving float64 at 1 makes it bit-identical to what ships today, which is a stronger guarantee
// than any host predicate would give.
// float32's multiplier is 8 on x86 and the shared 1 everywhere else, and BOTH halves of that are
// measured. This is the halving loop's threshold, not its depth: at 8 a matrix of mean degree under
// 16 gets unroll 1, 16-32 gets 2, and 32 up keeps the shipped 4.
//
// x86, mean degree 8-16, target group, against the shipped multiplier. Five builds over five passes
// on each host, and the numbers survive one-vote-per-family weighting (9 families on the Intel Core
// i9-14900K, 3 on the AMD EPYC 9334), so they are not one generated family repeated:
//
//               per-matrix          per-family
//   i9-14900K   k=2 1.2186          1.2181        k=3 1.2061 -> 1.2496
//   EPYC 9334   k=2 1.1708          1.2004        k=3 1.0999 -> 1.1013
//
// Against MKL that moves the cell count, which is the goal it serves: on the EPYC's target group,
// width 2 goes from 18 of 18 below MKL to 2 of 18, and width 3 from 18 to 3. The two survivors,
// connectus and relat8, are far outside the band and the threshold cannot reach them.
//
// ARM is EXCLUDED because it was measured and it loses. Same 34 matrices, 27 in the band, on the
// M5: 0.8495 / 0.8152 / 0.8591 at widths 1 / 2 / 3 against a 1.0026 / 0.9997 / 0.9994 same-code
// floor -- a 15 to 18 percent regression. Widths 4 and 8 are inside the floor and degree >= 64 is
// inert against an exchangeability null, so the loss is exactly in-band and carried by the
// threshold. Mechanically that is not surprising: removing the unroll leaves one dependent FMA
// chain, and NEON's four float32 lanes and issue width need more independent chains to stay
// throughput-bound than AVX2's eight do. This is the same ISA split as
// SCORCH_NARROWK_EXACT_HI_F32, which is an x86 win that reads 0.7229 on ARM.
//
// The MULT=2 arm is what makes all of the above attributable rather than correlational. It cannot
// reach the 8-16 band -- at that multiplier a matrix of mean degree 8-16 still gets unroll 4 --
// and it reads inside the floor in the band on all three hosts and both dtypes.
//
// A gate the compiler can see, so nothing has to be remembered at build time. Only ONE host in
// this project is ARM, so the ARM half is a single-host reading; that is why it is used to EXCLUDE
// rather than to claim, which is the direction a single host can support.
//
// What the gate emits, checked rather than argued, because a define inside an #ifndef is exactly
// the kind of thing that silently does not fire:
//
//   x86 fires.  Three objects from this tree: the default, the same tree with _F32 forced to 8, and
//   forced to 1. The default and the forced-8 build are BYTE-IDENTICAL (1536048 bytes) and both
//   differ from forced-1. A presence count of the halving loop's own comparison immediates was
//   tried first and is worthless -- `cmp $0x1` occurs 615 times in the object for unrelated
//   reasons, so its presence proves nothing and its absence was never expected.
//
//   ARM is untouched.  Pre-gate against gated, same source otherwise: identical disassembly over
//   169165 instructions.
//
//   float64 is untouched ON x86 TOO, which is the strong form of the exclusion above. Holding the
//   tree fixed and moving only _F32 from 1 to 8, all 23 float64 SpMM symbols are identical. So
//   float64 needs no timing run to be called neutral here; nothing in its code changed.
//
// One assumption this falsified, and it is the reason the shipped configuration was timed on its
// own rather than inferred from the sweep arm: a runtime `long` comparison was expected to leave
// every kernel's code shape alone. It does not, at -O3. The constant feeds the inliner's budget,
// and moving it trades exactly one unroll-2 instantiation between inlined and out-of-line --
// <float,4,2> for <float,6,2>, 15 of the 18 width/unroll combinations out-of-line either way --
// which is a 67-instruction difference in spmm_csr_v2_core<float,false>. Semantically the same
// eighteen kernels; not the same object.
#ifndef SCORCH_NARROWK_EXACT_DEGUNROLL_MULT_F32
#  if defined(__AVX2__) && defined(__FMA__)
#    define SCORCH_NARROWK_EXACT_DEGUNROLL_MULT_F32 8L
#  else
#    define SCORCH_NARROWK_EXACT_DEGUNROLL_MULT_F32 SCORCH_NARROWK_EXACT_DEGUNROLL_MULT
#  endif
#endif
#ifndef SCORCH_NARROWK_EXACT_DEGUNROLL_MULT_F64
#  define SCORCH_NARROWK_EXACT_DEGUNROLL_MULT_F64 SCORCH_NARROWK_EXACT_DEGUNROLL_MULT
#endif

// The halving loop above trades per-row setup, which scales with the UNROLL, against useful work,
// which scales with the mean degree TIMES THE WIDTH: an exact-width row does `exact_width`
// multiply-adds per nonzero, not one. SCORCH_NARROWK_EXACT_DEGUNROLL_MULT_F32 = 8 ignores the
// width, and the measurement below priced that at the narrowest width.
//
// Intel Core i9-14900K, float32, the target group of a fixed corpus, one balanced 3-pass rotation,
// gate against the tree it ships on. Widths 2 and 3 -- what the constant was raised for -- read
// 1.1937 and 1.1998 against A/A floors of 0.9995 and 1.0005. Width 1 reads 0.9824 against a 1.0026
// floor, and the whole of it is one degree band:
//
//   k=1 by mean-degree band   A/A floor    gate      n
//     <4                        1.0019    1.0018     1
//     8-16                       0.9989    1.0402    22
//     16-32                      1.0085    0.8792    12   <-- every matrix slower
//     32-64                      1.0116    1.0177     1
//     >=128                      1.0044    1.0040     1
//
// Twelve of twelve slower, across TEN families, so it is not one shape: lhr71 0.8157, lhr71c
// 0.8158, TSOPF_FS_b39_c19 0.8193, shipsec8 0.8514, qa8fk 0.8816, filter3D_E 0.8850, barrier2-12
// 0.8947, barrier2-9 0.8981, barrier2-10 0.9080, qa8fm 0.9166, xenon2 0.9212, 2cubes_sphere 0.9562.
// Per-family geomean 0.8750. Mechanism is exact: MULT=8 makes the halving loop take unroll 2 rather
// than 4 for mean degree 16..31, and every one of those matrices sits at 16.2-28.8. At widths 2 and
// 3 that same halving is the win, because there are two or three multiply-adds per nonzero to hide
// the per-row setup behind; at width 1 there is one.
//
// REVERTED. There is no width-1 multiplier, and the measurements are why.
//
// A follow-up gave the shipped constant (1 at width 1, so unroll 4 from mean degree 4 upward) a
// proper grid: 37 target matrices, 8 position- and predecessor-balanced passes, both hosts, and for
// the first time an identical corpus on both. Against the pre-gate behaviour at width 1 it reads,
// on an Intel Core i9-14900K (AVX2 only):
//
//     mean degree 16-32, n=12    unroll 4 beats unroll 2 by 12.6%   [1.0980, 1.1567]
//     mean degree  8-16, n=22    unroll 1 beats unroll 4 by  5.2%   [0.9336, 0.9658]
//     whole target group         a wash: +0.7%, CI -2.0% to +3.7%
//
// So the constant wins the band measured above and loses the band next door, which holds nearly
// twice as many matrices. That is the sawtooth the comment on SCORCH_NARROWK_EXACT_DEGUNROLL_MULT
// describes -- setup is 2*UNROLL-1 scalar operations per row, so the setup-to-work ratio peaks just
// above each threshold -- and a multiplier of 1 lands 8-16 on the worst point of it.
//
// On an AMD EPYC 9334 (Zen 4) every one of those cells is flat: 1.0005 in 16-32 and 1.0018 in 8-16,
// both inside the floor. The hosts do not compile the same kernel. `-march=native` defines
// __AVX512F__ and __AVX512VL__ on Zen4 and nothing on Raptor Lake, whose AVX-512 is fused off, and
// the EPYC's object carries 2565 zmm instructions and 56 mask-register uses in the SpMM symbols.
// The unroll trade is scalar per-row setup against vector work, and AVX-512 masking removes the
// remainder structure the trade is made of. THE WIDTH-1 UNROLL QUESTION IS AVX2-ONLY, so anything
// that ever ships for it must be gated on !defined(__AVX512F__) and be provably inert on an AVX-512
// build.
//
// What IS confirmed on both hosts is the gate above at the widths it was raised for: reverting it
// costs 15.1-16.6% at width 2 and 11.1-22.1% at width 3. The gate stays. Only its width-1 side
// effect is open, and the halving loop cannot express the answer -- it halves from 4, so every
// multiplier it admits passes through unroll 2, while the measured cells want 1 below 16 and 4
// above. SCORCH_NARROWK_EXACT_UNROLL_W1_FORCE below is how that gets measured directly.
// A MEASUREMENT HOOK for the width-1 unroll, not a policy. The grid above put the halving loop's
// two reachable width-1 decisions against each other over 37 matrices and 8 balanced passes, and
// the trade is not monotonic in degree: at mean degree 16-32 unroll 4 beats unroll 2 by 12.6%,
// while at 8-16 unroll 1 beats unroll 4 by 5.2%. The 8-16 band holds 22 of the 37 target matrices,
// so the multiplier that fixes one band breaks the other, and over the whole group width 1 comes
// out a wash. That is the sawtooth the comment on SCORCH_NARROWK_EXACT_DEGUNROLL_MULT already
// describes -- setup is 2*UNROLL-1 scalar operations per row, so the ratio peaks just above each
// threshold -- but no multiplier the halving loop admits can express "1 below 16, 4 above": every
// one of them passes through unroll 2.
//
// Rather than guess a third constant, a build sets this to force one unroll at width 1 so each
// candidate can be read off per band directly. 0 is the shipped value and the #if in spmm.h means
// a release object cannot contain the branch at all, which a .text digest against the tree before
// this existed is what proves.
// At width 1, a mean degree at or above this takes the FULL unroll (SCORCH_NARROWK_EXACT_UNROLL)
// instead of whatever the halving loop above leaves behind. 0 disables it entirely.
//
// Measured by forcing the width-1 unroll to 1, 2 and 4 in four builds that differ only in one
// immediate operand, on 37 SuiteSparse matrices over 8 passes counterbalanced in both position and
// predecessor. On an Intel Core i9-14900K (AVX2 only), ratios against unroll 4:
//
//     mean degree  8-16, n=22   unroll 1  0.9594 [0.9423, 0.9777]   unroll 2  1.0336
//     mean degree 16-32, n=12   unroll 1  1.1925 [1.1143, 1.2860]   unroll 2  1.1265 [1.0958, 1.1591]
//
// So unroll 1 wins below 16 and unroll 4 wins at/above it, and **unroll 2 is never the best choice
// at either degree** -- it loses to 1 below 16 and to 4 above. That is exactly what the halving
// loop cannot express: it steps 4 -> 2 -> 1 and always lands on 2 on the way down. With
// ..._MULT_F32 = 8 the loop already gives unroll 1 below degree 16, which is right, so the only
// cell this constant changes is 16-32, worth 1.13x there on 12 of the 37 matrices.
//
// Both identical-source controls were flat at the +-1% margin (0.9989 and 1.0028), and the arms'
// spread at widths 2, 3, 4 and 8 -- where this constant is not consulted -- was at most 0.51%,
// which bounds the code-layout contribution to the numbers above.
//
// ZERO ON AVX-512 AND ON FLOAT64, deliberately. An AMD EPYC 9334 (Zen 4) reads every one of these
// cells flat, because `-march=native` gives it AVX-512 there and masking removes the remainder
// structure the per-row setup trade is made of; its 16-32 bin was additionally unreadable, its
// identical-source control sitting 2.12% off parity under a co-tenant job. float64 was never in
// this grid. An unmeasured regime gets the constant compiled out, not shipped on a guess.
//
// The threshold is the bin boundary, not a directly measured optimum: the 8-16 bin prefers unroll 1
// as a whole and the 16-32 bin prefers unroll 4 as a whole, and the members of the upper bin sit at
// 16.2-28.8, so the crossover lies somewhere in (8, 16.2] and 16 is the best-supported single value
// in it. Narrowing it needs its own threshold sweep.
#ifndef SCORCH_NARROWK_EXACT_UNROLL_W1_HI_MINDEG_F32
#  if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
#    define SCORCH_NARROWK_EXACT_UNROLL_W1_HI_MINDEG_F32 16L
#  else
#    define SCORCH_NARROWK_EXACT_UNROLL_W1_HI_MINDEG_F32 0L
#  endif
#endif
#ifndef SCORCH_NARROWK_EXACT_UNROLL_W1_HI_MINDEG_F64
#  define SCORCH_NARROWK_EXACT_UNROLL_W1_HI_MINDEG_F64 0L
#endif
// Whether ANY dtype enables it, so a build where it is off everywhere does not carry the branch at
// all and can be proven byte-unchanged rather than argued to be.
#define SCORCH_NARROWK_EXACT_UNROLL_W1_HI_MINDEG_ANY \
  (SCORCH_NARROWK_EXACT_UNROLL_W1_HI_MINDEG_F32 != 0 || \
   SCORCH_NARROWK_EXACT_UNROLL_W1_HI_MINDEG_F64 != 0)

#ifndef SCORCH_NARROWK_EXACT_UNROLL_W1_FORCE
#  define SCORCH_NARROWK_EXACT_UNROLL_W1_FORCE 0
#endif
#ifndef SCORCH_NARROWK_EXACT_SHORT
#  define SCORCH_NARROWK_EXACT_SHORT 0
#endif
// Live scalar accumulators the exact-width kernel is allowed to hold. It keeps
// UNROLL*K of them, so at K=6 with UNROLL=4 that is 24, more than the 16 general
// registers x86-64 has; float32 k=6 is the worst cell in the widened grid at 0.9132
// while k=2, which holds 8, reads 1.0666. Nonzero here halves the unroll until
// UNROLL*K fits. 0 leaves the unroll at whatever the width was asked for.
#ifndef SCORCH_NARROWK_EXACT_ACCUM
#  define SCORCH_NARROWK_EXACT_ACCUM 0
#endif
// Widest k the exact-width kernel serves. Measured per width: it wins 6-8% at k=2 and
// k=3 on both dtypes and loses at k=1, 5, 6 and 7, so 3 is where the sign changes. Only
// 1..7 (float) and 1..3 (double) are instantiated and the dispatch clamps to that.
// Serve a width that is exactly the half-vector -- four floats, two doubles -- with 128-bit
// registers instead of a masked 256-bit register. At k=4 float32 the register-block kernel
// runs a masked load per NONZERO over 4 lanes of 8; 128-bit needs no mask and wastes no FMA
// width. This is the width the per-width sweep skipped and where the k=4 float32 fit shows a
// per-nonzero deficit against MKL of 8-23% whichever shapes go into it.
// 0 = off (masked 256-bit, as before). 1 = the exact half-vector width only. 2 = also the
// widths below it that the exact-width scalar kernel does not already claim.
// Deliberately NOT given a combined default. A single SCORCH_SPMM_HALFVEC whose zero value fell
// through to the per-dtype defaults below would be a knob that cannot express "off", so the two
// per-dtype macros are the only compile-time control; -DSCORCH_SPMM_HALFVEC_F32=0 turns it off.
// The environment hook of the same name still overrides both at runtime, and it CAN say 0
// because that path tests whether the variable is set rather than whether it is nonzero.
//
// Per-dtype defaults, because the measurement splits by dtype and one number cannot carry both.
// 128-bit registers are the right shape for a four-lane float row and the wrong shape for a
// two-lane double row, where the halved register width costs more than the halved mask waste
// saves. Over 1510 cells per dtype on the 302-matrix corpus, at the width where the kernel
// fires:
//
//   float32, k=4:  1.1008 (z +14.6) against a 0.9945 same-value control; by group, 1.2143 on
//                  the L2-band family (z +40.6), 1.1463 on SuiteSparse, 1.1305 on short rows,
//                  1.0113 at worst. MKL kernel parity 1.2880 -> 1.4179 and cells below MKL
//                  125/302 -> 70. Taking the widths BELOW the exact one as well adds nothing
//                  (1.0997), so 1 and not 2.
//   float64, k=2:  0.9646 (z -10.7), negative in seven groups of eight, and it turns a column
//                  with 0 of 302 cells below MKL into 21. Stays off.
//
// The kernel is inside the AVX2 block, so both values are inert on ARM by construction.
#ifndef SCORCH_SPMM_HALFVEC_F32
#  define SCORCH_SPMM_HALFVEC_F32 1
#endif
#ifndef SCORCH_SPMM_HALFVEC_F64
#  define SCORCH_SPMM_HALFVEC_F64 0
#endif
#ifndef SCORCH_NARROWK_EXACT_HI
#  define SCORCH_NARROWK_EXACT_HI 3
#endif

// Route the exact-width narrow-k widths to the row-as-vector kernel instead of the
// scalar one. 0 = scalar, 1 = row-as-vector (what ships) where the row fits one
// vector register -- 128 bits (float k<=4, double k<=2) or 256 bits (double k=3, and float
// k=5..7 if the exact range is ever widened); a row wider than 256 bits keeps the scalar
// kernel inside the new kernel itself, so this is not a width range chosen by measurement.
//
// WHY THERE IS ANYTHING TO WIN. The scalar kernel's source says K loads and K FMAs
// per nonzero. The object says otherwise. GCC 13 vectorizes the nonzero loop, has
// no hardware gather for B_val[A1_crd[p]*K] -- the K values of a row are a
// contiguous group, not a stride-1 element -- and fakes one per lane. In the
// shipped object on an AMD EPYC 9334 (Zen 4),
// scorch_spmm_row_narrow_exact<float, 2, 4>'s main counted loop is 294
// instructions: 105 shuffles against 8 packed FMAs covering 16 nonzeros. That is
// 6.6 shuffle instructions per nonzero to avoid 2 FLOPs, and at Zen4's 2 shuffles
// per cycle it costs ~3.3 cycles per nonzero where four scalar loads at 3 loads per
// cycle cost ~1.33.
//
// MEASURED, kernel in isolation, three arms in ONE binary so no process boundary
// separates them (an AMD EPYC 9334, g++ 13, shipped flags, nnz fixed at 2^20, 7
// reps, arms interleaved ABBA). Arm "vec" is the shipped kernel, "sca" is the same
// source with -fno-tree-vectorize, "rowvec" is this kernel; a third copy of "vec"
// under another name gives the floor. rowvec/vec over 40 cells spanning k in
// {2,3,4}, UNROLL in {4,8}, mean degree in {8,32,64,256,1024} and a B that is
// L1-resident (1024 rows) or not (2^20 rows):
//
//   k=2: 1.289 .. 2.536      k=3: 1.352 .. 2.865      k=4: 1.769 .. 3.233
//
// Not one cell below 1.28, against an A/A floor of 0.963 .. 1.201 (one outlier at
// 1.20, the rest inside 0.96 .. 1.05) -- so the smallest effect clears the worst
// floor reading. Disabling the vectorizer alone gets 0.99 .. 2.13, i.e. most but
// not all of it, which is what identifies the vectorizer as the mechanism rather
// than merely something that correlates with it. Agreement with the shipped kernel
// is 6e-07 relative at worst, which is float32 reassociation and not a defect.
//
// WHAT THIS DOES NOT YET SHOW. Those are kernel-isolation numbers, single-threaded,
// on uniform-degree synthetic CSR. The end-to-end figure on the real dispatch path
// against MKL is a separate measurement and the only one that decides the default.
//
// THE END-TO-END FIGURE, which is what turned it on. On an AMD EPYC 9334, the fixed 200-matrix
// screening sample (100 SuiteSparse, 100 DLMC), today's code against this switch alone in two
// builds of one tree, both run orders, the production launch path, MKL timed in the same
// process:
//
//   float32       back to back     in a pipeline     cold        (base/rowvec time, gmean)
//     k=1          1.00 .. 1.04     0.97 .. 1.04     1.02 .. 1.07
//     k=2          1.10 .. 1.14     1.06 .. 1.13     1.03 .. 1.10
//     k=3          1.12 .. 1.21     1.08 .. 1.18     1.04 .. 1.11
//   float64
//     k=1          1.01 .. 1.12     1.01 .. 1.16     1.00 .. 1.06
//     k=2          1.07 .. 1.21     1.07 .. 1.22     1.01 .. 1.07
//
// with at most one cell in 100 more than 10% slower in any width and regime it changes, where
// today's code read against itself gives 0 to 5. The widths it cannot change (float k=4/8, double k=3/4: identical source)
// read 0.97 .. 1.04 back to back -- the code-placement term of a 90 KB .text change, in both
// directions. Cells behind MKL, of 100, back to back / cold:
//
//   float32 SuiteSparse k=2  18 -> 5 / 4 -> 2     k=3  14 -> 3 / 8 -> 1
//   float32 DLMC        k=2  68 -> 36 / 1 -> 0    k=3  46 -> 18 / 5 -> 0
//   float64 DLMC        k=1  47 -> 26 / 4 -> 0    k=2  39 -> 9 / 4 -> 0
//
// On the largest matrices the scalar kernel was slower at k=2 and k=3 than at k=4 -- af_shell7
// (17.6M nonzeros) took 1149/1419 us at k=2/3 and 787 at k=4 -- and the row-as-vector kernel
// takes 665/711, ahead of MKL's 756/932. Confirmed on one x86 host so far; an Intel Core
// i9-14900K (AVX2 only, a different microarchitecture for the k=3 masked load and store) is
// still to run it.
//
// The 256-bit form (double k=3, 24 bytes) came after, measured the same way against the
// 128-bit-only build: double k=3 back to back 1.125..1.134 SuiteSparse and 1.233..1.275 DLMC,
// in a pipeline 1.113..1.223, cold 1.004..1.045; DLMC cells behind MKL 16 -> 1 back to back,
// 20 -> 2 in a pipeline, 6 -> 0 cold. Identical-source widths (double k=2/4) moved 0.97..1.05,
// DLMC k=4 with 3-7 cells more than 10% slower in one run order and 2-5 in the other, against
// 0 in the A/A: code placement, and the one reading here that is not neutral.
//
// A NOTE ON SCORCH_SPMM_HALFVEC_F32=2, which looks like it already did this and did
// not. Its gate is `halfvec_under = (spmm_halfvec >= 2 && B1_size < LH &&
// B1_size >= 2 && !exact_width)`. With float LH=4 the only widths it can take are
// k=2 and k=3, and SCORCH_NARROWK_EXACT_HI=3 makes exact_width nonzero at exactly
// those two. So for float32 that gate cannot fire at any width, and the recorded
// "taking the widths BELOW the exact one as well adds nothing (1.0997)" compared
// two builds that route identically. That null is vacuous, not a refutation; it is
// also only vacuous at EXACT_HI=3, so it may have been live when it was taken.
#ifndef SCORCH_NARROWK_EXACT_ROWVEC
#  define SCORCH_NARROWK_EXACT_ROWVEC 1
#endif
// Per dtype, on the same grounds as SCORCH_SPMM_HALFVEC_F32/_F64 and
// SCORCH_SPMM_MULTIROW_ROWS_F32/_F64 above: the measurement splits by dtype and one number cannot
// carry both. Both default to the combined value, so a build that names neither emits what it
// emitted before, and every harness written against SCORCH_NARROWK_EXACT_HI keeps its meaning.
//
// The split is here because the pending measurement needs it. Re-reading a retired arm
// (EXACT_HI=1 with multi-row) over only the matrices where the KERNEL is most of the call -- nnz
// >= 1e6, a threshold taken from the floor measurement and not from this arm -- gives, as the
// geomean of base/arm over 18 matrices on an AMD EPYC 9334 and 37 on an Intel Core i9-14900K,
// with the same-code A/A ratio (base against a second build of the same code) beside it:
//
//              EPYC k=2  EPYC k=3  i9-14900K k=2  i9-14900K k=3  floors (EPYC / i9-14900K)
//   float32     1.1588    1.4657         1.0157         1.1581    1.015-1.026 / 1.001-1.009
//   float64     1.0850    1.2263         0.9566         1.0294    0.995-1.001 / 0.998-0.999
//
// improving 17/18 and 18/18 of the EPYC's and 28/37 and 36/37 of the i9-14900K's on float32; and on
// float64 11/18 and 14/18 on the EPYC against 9/37 and 27/37 on the i9-14900K. So width 3 wants the
// vector kernel on both hosts and both dtypes, and width 2 wants it on float32 on both hosts but
// NOT on float64 on the i9-14900K, where it is a 4.3% regression that improves only 9 of 37
// matrices. One combined number has to give up one of those; 1 for float32 and 2 for float64 gives
// up neither.
//
// Not yet shipped as that pair: the numbers above are a re-analysis of an arm that ran for a
// different purpose, and the arm that isolates EXACT_HI from multi-row is queued on both hosts with
// the nnz split pre-registered. This is the mechanism, defaulted to the current behaviour, so that
// the decision is a value and not a refactor.
// FOUR PLACES WHERE THE SAME QUANTITY IS DISCRETISED, and one place where it is not.
//
// SCORCH_SPMM_HALFVEC_F32/_F64, SCORCH_SPMM_MULTIROW_ROWS_F32/_F64, the pair below, and the
// ISA-conditional SCORCH_NARROWK_EXACT_K1_MINDEG all split by dtype, and they all split at the same
// underlying thing: how a B row of N elements sits in a vector register. A gathered B row pulls a
// 64-byte line and uses N*sizeof(T) of it, and the dense width sweep on an AMD EPYC 9334 put the
// below-MKL COUNT on one curve against that footprint in bytes -- 43 and 30 cells at 8 bytes, 15
// and 10 at 32, 3 and 3 at 64, zero by 80 -- for both dtypes at the same byte width and not the
// same element count. So the four pairs are neighbours: each is a boundary on one quantity,
// discretised where its own mechanism changes sign, and whoever moves one should look at the other
// three rather than treat them as unrelated knobs.
//
// They are NOT one expression, and should not be replaced by one. Four independently measured
// constants beat one unmeasured formula, and each measured a different sign change: the mask's
// waste (HALFVEC), the number of B-row streams in flight (MULTIROW_ROWS), scalar issue against a
// masked vector load (EXACT_HI), and the exact kernel's per-row setup against a row's length
// (K1_MINDEG). Two of them also disagree across hosts, which no single expression in bytes can say.
//
// And the byte curve is not the whole story it first looked like. It counted CELLS, and the cells
// are two populations: on matrices where a per-call floor dominates, our time is flat in k -- 22.4
// us at k=1 and 24.5 at k=16 on 26214 nonzeros -- and a cost that does not vary with the width
// cannot be a cache-line-utilisation cost. Only float32 widths 2 and 3 have a deficit that grows
// with nnz. The byte reading governs the constants here, which are all about the vector register;
// it does not govern the floor, which is a thread-policy question in another part of the code.
#ifndef SCORCH_NARROWK_EXACT_HI_F32
#  define SCORCH_NARROWK_EXACT_HI_F32 SCORCH_NARROWK_EXACT_HI
#endif
#ifndef SCORCH_NARROWK_EXACT_HI_F64
#  define SCORCH_NARROWK_EXACT_HI_F64 SCORCH_NARROWK_EXACT_HI
#endif
// Grains of work (nnz*max(k,16) over SCORCH_GRAIN_SPMM) the row partition needs before
// its bookkeeping is amortised. Its only measured regression is a short-kernel one: the
// cells where it falls more than 10% behind the shared counter sit at 19-30 microseconds
// where the cells it wins sit at 31-110, and nnz*max(k,16) separates the two better than
// any other feature in the grid, at about two grains on both dtypes. 0 leaves it out.
#ifndef SCORCH_SPMM_PARTITION_MINGRAINS
#  define SCORCH_SPMM_PARTITION_MINGRAINS 2L
#endif
// Size of the CALLER'S POOL at or below which that work gate is allowed to fire. It exists
// because the gate's sign depends on the pool, and this makes the dependence explicit
// instead of leaving it to a host-specific default.
//
// The pool, not the resolved worker count. The first version of this compared the resolved
// count, and the ARM grid falsified it: the gated and gated-with-a-ceiling-of-16 arms must
// read identically on a six-thread host, and they differed by 0.7% (1.0154 against 1.0087
// on float32). The resolved count is raised per shape and is bounded by
// omp_get_num_procs(), which is 18 there, so it straddles 16 and the ceiling blocked the
// gate on exactly the shapes whose count had been raised. The pool the surrounding
// pipeline runs is 6 there and 24 on an Intel Core i9-14900K -- a factor of four apart,
// shape-independent, and it is the quantity the contention argument is actually about.
//
// The partition buys A's inter-call L2 residency and pays a setup plus a claim per chunk;
// the shared counter buys perfect load balance and pays contention on one atomic line.
// Contention scales with the number of workers, so which cost binds is a question about
// the pool: on the i9-14900K's 24 the counter is the bottleneck and the partition wins
// even on tiny products (no-partition / partition = 0.785 pooled, 65% of cells more than
// 10% behind), while on the M5's 12 it is not, and on the 70 matrices where the partition
// regresses there -- 100 KB of A that was never leaving L2, so no residency to win -- the
// counter wins 1.0303 and every home-range variant loses (no stealing 0.9826,
// front-stealing 0.9682).
//
// A ceiling between the two pools makes the gate PROVABLY INERT on the larger host: it
// cannot fire at a pool of 24, so the x86 measurement stands unchanged by construction
// rather than by a second grid agreeing. 0 disables the ceiling, which lets the gate fire
// at any pool (that is the configuration x86 measured at 4-9% cost, and it is not what
// ships).
#ifndef SCORCH_SPMM_PARTITION_GATE_MAXTHREADS
#  define SCORCH_SPMM_PARTITION_GATE_MAXTHREADS 16
#endif
// Grains of REAL arithmetic each worker must get before the row-proxy thread count
// is raised. One grain is not enough: the grain is calibrated for "is more than one
// thread worth it at all", and going from 4 workers to 18 wakes more of them, so it
// has to clear a higher bar than going from 1 to 2.
//
// 2 is where the measurement puts it, over 582 raises on two hosts and both dtypes
// (an Intel Core i9-14900K and an Apple M5), scored on whether any admitted cell
// came out more than 10% slower than the un-raised arm on the kernel timer:
//     gate                        i9-14900K               M5
//     no gate            212 admitted, 30 harmed   370 admitted, 91 harmed
//     1 grain / worker   162 admitted, 18 harmed   320 admitted, 76 harmed
//     2 grains / worker   64 admitted,  0 harmed   156 admitted,  0 harmed
//     4 grains / worker   48 admitted,  0 harmed   116 admitted,  0 harmed
// 2 is the smallest value with no harm on either host, so it is the one that keeps
// the most of the win: +24% (i9-14900K) / +33% (M5) on the cells it admits. Zero
// harmed out of 64 is not luck -- same-code noise alone puts 4-7% of cells below
// 0.9 on this grid, so a merely neutral set of 64 would show three or four.
//
// It is deliberately conservative. It declines 80 i9-14900K cells that were better
// than 1.15x, because the alternative rules that keep those (bounding on the work
// the raise moves off the critical path) each harmed one to three cells, and the
// performance convention here does not trade a regression for an average.
#ifndef SCORCH_SPMM_RAISE_GRAINS
#  define SCORCH_SPMM_RAISE_GRAINS 2L
#endif
#ifndef SCORCH_CHUNKS_PER_THREAD
#  define SCORCH_CHUNKS_PER_THREAD 7L     // dynamic-schedule chunks per worker
#endif
#ifndef SCORCH_CHUNK_MIN
#  define SCORCH_CHUNK_MIN 4L
#endif
#ifndef SCORCH_CHUNK_MAX
#  define SCORCH_CHUNK_MAX 64L
#endif

// Dense-output parallel zero-fill threshold (scorch/csrc/kernel_support.h
// scorch_zero_dense, called by the JIT dense-output kernels): minimum OUTPUT BYTES at
// which the zero is parallelized across all cores. Below this a single memset is used —
// fork/join would exceed the saving. 256 KB keeps >= 2 pages per thread even at 32
// threads and has a clear no-regression margin above the serial/parallel crossover
// (~32-64 KB on an Intel Core i9-14900K); every meaningful win (large outputs) is
// >= 1 MB. This is a zero-fill span threshold, NOT a work grain, so it is bytes rather
// than flop/nnz.
#ifndef SCORCH_MEMSET_GRAIN_BYTES
#  define SCORCH_MEMSET_GRAIN_BYTES 262144L
#endif

// Work-aware OpenMP thread cap. work < 0 means "unknown" -> cap by rows only.
//
// `nfloor` (default 1 = no-op for the SuiteSparse SpMM / SpMSpM / codegen callers,
// which stay byte-identical) sets a minimum worker count applied BEFORE the hw
// cap. The fused GCN kernel passes nfloor = omp_get_max_threads() so it never
// drops below the platform's default parallelism -- torch's per-platform thread
// count, which on a hybrid P+E CPU is the P-core count. That keeps the
// small/narrow-K GCN shapes at full P-core width (the nnz*k throttle alone
// collapsed them to ~1 thread), while big work still escalates via by_work up to
// omp_get_num_procs() so M5's bandwidth-bound big graphs keep all cores. Because
// this only ever RAISES the count toward what the platform already offers, it
// cannot reintroduce an all-cores E-core cliff beyond torch's own default.
//
// The cap is scorch_thread_ceiling(): scorch_num_procs() unless the caller set a thread count,
// and then the smaller of that and torch's count. So the floor too stops at a caller's count.
inline int scorch_nthreads(long work, long rows, long grain_default = SCORCH_GRAIN_DEFAULT,
                           int nfloor = 1,
                           long rows_per_thread = SCORCH_ROWS_PER_THREAD) {
  int hw = scorch_thread_ceiling();
  if (rows_per_thread < 1) rows_per_thread = 1;
  long n = rows / rows_per_thread;            // row-axis parallel capacity
  if (work >= 0) {
    long by_work = work / grain_default;      // >= grain_default work per worker
    if (by_work < n) n = by_work;
  }
  if (n < (long)nfloor) n = (long)nfloor;     // platform floor (default 1)
  if (n < 1) n = 1;
  if (n > (long)hw) n = hw;
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_TUNE_THREADS");
    if (e && *e) { long f = std::atol(e); if (f > 0) n = (f > hw) ? hw : f; } }
#endif
  return (int)n;
}

// --- Teams of the block-sparse elementwise kernels (blocked_ops.cpp) ------------------------
// A team larger than the work needs pays for starting its threads; a smaller one leaves cores
// idle. Where that balance falls depends on the host. Starting a thread costs about 0.1 us on an
// Intel Core i9-14900K under libgomp, whose idle workers spin, and about 3 to 4 us on an Apple
// M5 under libomp with a block time of 0 (torch's setting on macOS), whose idle workers sleep;
// on a host whose cores run at two speeds, threads past the fast cores add less; and memory
// bandwidth stops the gains at some team. Forced teams from 1 to 32 threads on the i9-14900K
// (180 cells: n = 512 to 4096, 2 x 2 to 16 x 16 blocks, 1% to 20% stored, float32) put
// scorch_nthreads' rule (one thread per 150,000 values) at 1.4 to 4.2 times the best team's time
// as a geometric mean per operation, and at 1.03 to 1.21 times on the M5 (1 to 18 threads);
// tables fitted to the same cells reach 1.006 to 1.032 and 1.003 to 1.061.
//
// So each kernel estimates its work and reads its team from a table for its operation, measured
// per host. Work is counted in float32 values (a float64 value counts as 2), plus, for the
// kernels that visit blocks one at a time, a weight per block (SCORCH_BLOCKED_BLOCK_WORK):
//   map      S * c, S / c, -S: the values (one flat loop; no block term).
//   same     S + T or S * T of two operands that store the same blocks: one operand's values
//            (one flat loop; no block term).
//   sum      S + T of two patterns: both operands' values, plus the weight for each of their
//            blocks.
//   product  S * T of two patterns: twice the values in the blocks the two patterns are expected
//            to share (blocks_a * blocks_b / positions, for patterns drawn independently), plus
//            the weight for each block of either operand.
//   sample   S * D for a dense D: S's values, plus the weight for each of S's blocks.
// The block term is what a count of values misses: on one thread of the i9-14900K, S * D of
// about 3,000 float32 values took 4.6 us in 2 x 2 blocks (840 blocks) and 1.8 us in 16 x 16
// blocks (12 blocks). A table indexed by values alone fitted both with 2 or 3 threads at that
// size, which made S * row and S * col of 16 x 16 blocks 12% to 19% slower than one thread in
// their A/B (2 us calls). The weight is what a block costs in values on one thread, from a
// least-squares fit of the grid's one-thread times (tools/autotune_blocked_teams.py): on the
// i9-14900K 32 values in S * D, 33 in a two-pattern sum and 41 in a two-pattern product; on an
// Apple M5, 9 in S * D and 35 in a sum. So the weights are measured per host with the tables.
// Entry e of a table is the team for work in [2^(10 + e), 2^(11 + e)); the first entry also
// serves less work and the last more. A table never decreases. The team is then capped by the
// kernel's independent units (segments, or 64-value runs for the flat value loops) and by
// scorch_thread_ceiling().
//
// tools/autotune_blocked_teams.py times every team size on a grid of block matrices on this host,
// fits each operation's block weight from the one-thread times and its table on the work that
// weight counts, and, with --adopt, writes both to scorch_policy_tuned.h. The shipped tables and
// weights below come from that fit to a measurement on an Intel Core i9-14900K with 32 logical
// CPUs, 88 grid cells, 3 rounds, 2026-12-10 (its block counts rebuilt from the grid's seeds),
// and serve every host but Apple arm64. It times a cell by the mean of its calls, so a team that
// sometimes waits for a preempted thread pays for it: in earlier sweeps on the i9-14900K, teams
// of all 32 logical CPUs took 4.3 to 4.5 ms instead of 5 to 40 us in a few cells. Its tables
// still choose 32 threads for the largest work.
//
// Apple arm64 hosts ship no table: they keep that thread rule (SCORCH_BLOCKED_TEAMS_BY_RULE),
// scorch_nthreads with SCORCH_GRAIN_SPMM on the rule's own work and rows, which each kernel
// passes beside its table work. On an Apple M5 (6 + 12 cores, libomp block time 0) tables fitted
// by the tool lost to the rule twice (2026-12-12): 20 and 27 cells of 216 and 240 more than 10%
// slower, up to 2.4 times, all where the tables took 3 to 8 threads and the rule 1 or 2. The
// tool's measuring process ran for 15 minutes, and there teams of 4 and 6 threads took 0.40 to
// 0.67 of the time the same calls took in a process 40 seconds old; teams of 1 and 2 took the
// same time in both. Tables fitted in a long-running process therefore overrate those teams for
// programs that have just started. A tuned header with tables still replaces the rule.
#define SCORCH_BLOCKED_TEAM_LOG2_MIN 10
#define SCORCH_BLOCKED_TEAM_ENTRIES 22
enum ScorchBlockedOp : int {
  SCORCH_BLOCKED_MAP = 0,
  SCORCH_BLOCKED_SAME = 1,
  SCORCH_BLOCKED_SUM = 2,
  SCORCH_BLOCKED_PRODUCT = 3,
  SCORCH_BLOCKED_SAMPLE = 4,
};
// A tuned header defines the five tables and the block weights together, or none of them: a
// table was fitted on the work its weights count.
#if defined(SCORCH_BLOCKED_TEAMS_MAP) || defined(SCORCH_BLOCKED_TEAMS_SAME) || \
    defined(SCORCH_BLOCKED_TEAMS_SUM) || defined(SCORCH_BLOCKED_TEAMS_PRODUCT) || \
    defined(SCORCH_BLOCKED_TEAMS_SAMPLE) || defined(SCORCH_BLOCKED_BLOCK_WORK)
#  if !defined(SCORCH_BLOCKED_TEAMS_MAP) || !defined(SCORCH_BLOCKED_TEAMS_SAME) || \
      !defined(SCORCH_BLOCKED_TEAMS_SUM) || !defined(SCORCH_BLOCKED_TEAMS_PRODUCT) || \
      !defined(SCORCH_BLOCKED_TEAMS_SAMPLE) || !defined(SCORCH_BLOCKED_BLOCK_WORK)
#    error "a tuned header must define all five SCORCH_BLOCKED_TEAMS_* tables and SCORCH_BLOCKED_BLOCK_WORK, or none: run tools/autotune_blocked_teams.py --adopt again"
#  endif
#endif
// shipped blocked team tables (tools/autotune_blocked_teams.py reads this block)
#if defined(__APPLE__) && defined(__aarch64__)
#  ifndef SCORCH_BLOCKED_BLOCK_WORK
#    define SCORCH_BLOCKED_TEAMS_BY_RULE 1
#  endif
#else
#  ifndef SCORCH_BLOCKED_BLOCK_WORK
#    define SCORCH_BLOCKED_BLOCK_WORK 0, 0, 33, 41, 32
#    define SCORCH_BLOCKED_TEAMS_MAP 1, 1, 1, 1, 2, 3, 8, 8, 8, 8, 8, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32
#    define SCORCH_BLOCKED_TEAMS_SAME 1, 1, 1, 1, 2, 4, 8, 8, 8, 8, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32
#    define SCORCH_BLOCKED_TEAMS_SUM 1, 1, 1, 1, 2, 3, 4, 8, 8, 8, 24, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32
#    define SCORCH_BLOCKED_TEAMS_PRODUCT 1, 1, 1, 1, 1, 2, 3, 6, 6, 8, 8, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32
#    define SCORCH_BLOCKED_TEAMS_SAMPLE 1, 1, 1, 2, 6, 6, 8, 8, 8, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32
#  endif
#endif
// end of shipped blocked team tables
#ifdef SCORCH_BLOCKED_TEAMS_BY_RULE
// The rule reads no table or weight; these only keep the arrays below well formed.
#  define SCORCH_BLOCKED_BLOCK_WORK 0, 0, 0, 0, 0
#  define SCORCH_BLOCKED_TEAMS_MAP 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
#  define SCORCH_BLOCKED_TEAMS_SAME SCORCH_BLOCKED_TEAMS_MAP
#  define SCORCH_BLOCKED_TEAMS_SUM SCORCH_BLOCKED_TEAMS_MAP
#  define SCORCH_BLOCKED_TEAMS_PRODUCT SCORCH_BLOCKED_TEAMS_MAP
#  define SCORCH_BLOCKED_TEAMS_SAMPLE SCORCH_BLOCKED_TEAMS_MAP
#endif

#ifdef SCORCH_TUNE_HOOKS
// The operation, work, blocks and team of this thread's last scorch_blocked_team call, for
// tools/autotune_blocked_teams.py (scorch_blocked's last_team in an instrumented build).
struct ScorchBlockedTeamRecord {
  int op = -1;
  long work = 0;
  long blocks = 0;
  int team = 0;
};
inline ScorchBlockedTeamRecord& scorch_blocked_team_record() {
  thread_local ScorchBlockedTeamRecord record;
  return record;
}
#endif

// The weight per block of op's work (SCORCH_BLOCKED_BLOCK_WORK); 0 for an unknown op.
inline long scorch_blocked_block_work(int op) {
  static constexpr long kBlockWork[] = {SCORCH_BLOCKED_BLOCK_WORK};
  static_assert(sizeof(kBlockWork) == sizeof(long) * (SCORCH_BLOCKED_SAMPLE + 1),
                "SCORCH_BLOCKED_BLOCK_WORK has one weight per operation");
  return (op >= SCORCH_BLOCKED_MAP && op <= SCORCH_BLOCKED_SAMPLE) ? kBlockWork[op] : 0;
}

// The team for a block-sparse elementwise kernel (see above): op is a ScorchBlockedOp, work its
// values (float32 values; a float64 value counts as 2), blocks the blocks it visits one at a time
// (0 for the flat value loops), units the most threads the kernel can give work to; rule_work and
// rule_rows are what the thread rule reads (SCORCH_BLOCKED_TEAMS_BY_RULE): the work as
// scorch_nthreads counts it for this kernel, and the rows it may give one thread each.
inline int scorch_blocked_team(int op, long work, long blocks, long units, long rule_work,
                               long rule_rows) {
  static constexpr short kMap[] = {SCORCH_BLOCKED_TEAMS_MAP};
  static constexpr short kSame[] = {SCORCH_BLOCKED_TEAMS_SAME};
  static constexpr short kSum[] = {SCORCH_BLOCKED_TEAMS_SUM};
  static constexpr short kProduct[] = {SCORCH_BLOCKED_TEAMS_PRODUCT};
  static constexpr short kSample[] = {SCORCH_BLOCKED_TEAMS_SAMPLE};
  static_assert(sizeof(kMap) == sizeof(short) * SCORCH_BLOCKED_TEAM_ENTRIES &&
                    sizeof(kSame) == sizeof(kMap) && sizeof(kSum) == sizeof(kMap) &&
                    sizeof(kProduct) == sizeof(kMap) && sizeof(kSample) == sizeof(kMap),
                "each SCORCH_BLOCKED_TEAMS_* table has SCORCH_BLOCKED_TEAM_ENTRIES teams");
  static constexpr const short* kTables[] = {kMap, kSame, kSum, kProduct, kSample};
#ifdef SCORCH_BLOCKED_TEAMS_BY_RULE
  (void)kTables;
  (void)units;
  long n = scorch_nthreads(rule_work, rule_rows, SCORCH_GRAIN_SPMM, 1, SCORCH_SPMM_ROWS_PER_THREAD);
#else
  (void)rule_work;
  (void)rule_rows;
  const long table_work = work + scorch_blocked_block_work(op) * (blocks > 0 ? blocks : 0);
  int e = 0;
  if (table_work > 0)
    e = 63 - __builtin_clzll((unsigned long long)table_work) - SCORCH_BLOCKED_TEAM_LOG2_MIN;
  if (e < 0) e = 0;
  if (e >= SCORCH_BLOCKED_TEAM_ENTRIES) e = SCORCH_BLOCKED_TEAM_ENTRIES - 1;
  long n = (op >= SCORCH_BLOCKED_MAP && op <= SCORCH_BLOCKED_SAMPLE) ? kTables[op][e] : 1;
  if (n > units) n = units;
  if (n < 1) n = 1;
#endif
  const int hw = scorch_thread_ceiling();
  if (n > (long)hw) n = hw;
#ifdef SCORCH_TUNE_HOOKS
  { const char* s = std::getenv("SCORCH_TUNE_THREADS");
    if (s && *s) { long f = std::atol(s); if (f > 0) n = (f > hw) ? hw : f; } }
  scorch_blocked_team_record() = ScorchBlockedTeamRecord{op, work, blocks, (int)n};
#endif
  return (int)n;
}

// Effective last-level cache in bytes, queried from the OS -- no hardcoded
// constant. Same sources, same SCORCH_LLC_BYTES override and same per-platform
// fallback as tiling.query_llc on the Python side, so the two layers cannot
// disagree about the machine; a test pins that they return one number. Linux: the
// largest cache level in sysfs (L3 where there is one). macOS: the P-cluster L2,
// which is the binding cache for SpMM on Apple silicon (the SLC is not exposed).
// Cached on first call.
//
// The Python selector gates on this in production. No C++ kernel currently does:
// the one that did -- a non-temporal-store gate on the wide path -- was measured
// at 0.9972 against a 1.0315 null and removed (see scorch_spmm_row_regtile). This
// stays because the selector's number has to be inspectable from a harness without
// the harness restating how it is derived.
// The number of PERFORMANCE cores this host has, queried from the OS and cached on first call,
// the same shape as scorch_llc_bytes below and for the same reason: a harness that wants to know
// what the thread rule is working with has to be able to ask, rather than restate the derivation
// and drift from it.
//
// Nothing reads this yet. It exists because a measurement found the resolved thread count to be the
// largest single error in the comparison against MKL -- forcing eight threads took the cells behind
// MKL from 78/231 to 15/231 on float32 and 52/231 to 15/231 on float64, with the optimum flat at a
// median of 8 in every row band above 128 rows while the rule's median ran 9, 13, then 32 -- and
// eight is exactly the P-core count of the Intel Core i9-14900K it was measured on. That is a
// hypothesis about the mechanism, not a decided rule; the ARM host has previously wanted its
// E-cores RECRUITED for a bandwidth-bound kernel, so the two may disagree. Either way the count has
// to be available and inspectable before a rule can be written in terms of it.
//
// How it is derived, per platform:
//   Linux -- count physical cores whose thread_siblings_list names more than one CPU. On Intel
//     hybrid parts the P-cores carry SMT and the E-cores do not, so this separates them without
//     reading model numbers or frequencies. On a uniform SMT part every core qualifies and the
//     answer is the physical core count, which is the right answer there.
//   macOS -- hw.perflevel0.physicalcpu, which names the performance cluster directly.
// Both fall back to the physical core count, then to omp_get_num_procs(), so a host whose topology
// cannot be read gets today's bound rather than a wrong smaller one.
inline int scorch_pcore_count() {
  static const int cached = [] {
    if (const char* e = std::getenv("SCORCH_PCORES")) {
      if (*e) { long v = std::atol(e); if (v > 0) return (int)v; }
    }
    int best = 0;
#if defined(__APPLE__)
    // A plain array, not a braced list: a range-for over {...} needs <initializer_list>, and this
    // header deliberately includes almost nothing.
    static const char* const keys[] = {"hw.perflevel0.physicalcpu", "hw.physicalcpu"};
    for (const char* key : keys) {
      int32_t v = 0; size_t len = sizeof(v);
      if (sysctlbyname(key, &v, &len, nullptr, 0) == 0 && v > 0) { best = (int)v; break; }
    }
#elif defined(__linux__)
    // One entry per physical core, keyed by the lowest CPU id in its sibling list, so a core is
    // counted once however many siblings it has.
    int smt_cores = 0, all_cores = 0;
    for (int cpu = 0; cpu < 4096; cpu++) {
      char path[160];
      std::snprintf(path, sizeof(path),
                    "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
      FILE* f = std::fopen(path, "r");
      if (!f) { if (cpu > 0) break; else continue; }
      char buf[256] = {0};
      const bool got = std::fgets(buf, sizeof(buf), f) != nullptr;
      std::fclose(f);
      if (!got) continue;
      // The list is this CPU's siblings; count the core only from its first sibling.
      int first = -1, n = 0;
      for (char* q = buf; *q;) {
        while (*q == ',' || *q == ' ' || *q == '\n') q++;
        if (!*q) break;
        const int id = std::atoi(q);
        // A range "a-b" counts b-a+1 siblings.
        char* dash = q;
        while (*dash && *dash != ',' && *dash != '\n' && *dash != '-') dash++;
        if (*dash == '-') n += std::atoi(dash + 1) - id + 1;
        else n += 1;
        if (first < 0) first = id;
        while (*q && *q != ',' && *q != '\n') q++;
      }
      if (first != cpu) continue;          // not this core's first sibling
      all_cores++;
      if (n > 1) smt_cores++;
    }
    // Hybrid: only some cores carry SMT, and those are the performance ones. Uniform: all or none
    // do, and the physical core count is the answer.
    best = (smt_cores > 0 && smt_cores < all_cores) ? smt_cores : all_cores;
#endif
    // Bounded by what the process can actually run on. The OS topology above counts the
    // machine's cores and knows nothing about a cgroup limit or an affinity mask, so inside a
    // two-CPU container it would still answer 8. That is wrong in the safe direction for a cap --
    // a ceiling above the resolved count never binds -- but it is wrong, and this is a host
    // property other rules may come to read. On both project machines the bound is inactive:
    // 8 against 32 procs on an Intel Core i9-14900K, 6 against 18 on the M5.
    const int hw = scorch_num_procs();
    if (best > 0) return (hw > 0 && best > hw) ? hw : best;
    return hw > 0 ? hw : 1;
  }();
  return cached;
}

// The number of DISTINCT PHYSICAL CORES this process can actually run on.
//
// This is NOT scorch_pcore_count(). That one counts the MACHINE's cores and then clamps to
// omp_get_num_procs(), and its own comment records the gap: "knows nothing about a cgroup
// limit or an affinity mask, so inside a two-CPU container it would still answer 8". For a
// ceiling that gap is safe -- a bound above the resolved count never binds -- but the two
// numbers differ by exactly the factor that matters here. On a 32-CPU Slurm allocation that
// is 16 physical cores x 2 SMT siblings, scorch_pcore_count() answers 32 (the logical count,
// after clamping) while the process has 16 real cores.
//
// Why the distinction earns its keep: a sparse SpMM row loop is bound by memory, not by
// issue width, so a second thread on the same physical core adds contention and fork/join
// cost without adding bandwidth. Measured on an AMD EPYC 9334 (one socket, pool 32 over 16
// physical cores) one worker per physical core is 17-45% faster than one per logical CPU at
// every width from 1 to 64 wherever the count can be lowered at all.
//
// Derivation: intersect the affinity mask with the sysfs topology and count distinct
// (package, core) pairs. Falls back to omp_get_num_procs() when the topology cannot be read,
// so a host we cannot inspect keeps today's bound rather than a wrong smaller one -- the same
// fail-safe direction scorch_pcore_count uses.
//
// macOS has no per-process affinity API and no SMT on Apple silicon, so hw.physicalcpu is
// both the right answer and, on the project's ARM host, an inactive one: 18 physical against
// a pool of 6.
inline int scorch_phys_cores_avail() {
  static const int cached = [] {
    if (const char* e = std::getenv("SCORCH_PHYS_CORES")) {
      if (*e) { long v = std::atol(e); if (v > 0) return (int)v; }
    }
    int best = 0;
#if defined(__APPLE__)
    int32_t v = 0; size_t len = sizeof(v);
    if (sysctlbyname("hw.physicalcpu", &v, &len, nullptr, 0) == 0 && v > 0) best = (int)v;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
      // Distinct (package, core) pairs among the CPUs we may run on. Bounded lists rather
      // than a container: this header includes almost nothing on purpose.
      int pkgs[CPU_SETSIZE], cores[CPU_SETSIZE], n = 0;
      for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, &set)) continue;
        char path[160];
        int core_id = -1, pkg_id = -1;
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        if (FILE* f = std::fopen(path, "r")) {
          if (std::fscanf(f, "%d", &core_id) != 1) core_id = -1;
          std::fclose(f);
        }
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        if (FILE* f = std::fopen(path, "r")) {
          if (std::fscanf(f, "%d", &pkg_id) != 1) pkg_id = -1;
          std::fclose(f);
        }
        if (core_id < 0 || pkg_id < 0) { best = 0; n = 0; break; }  // unreadable -> fall back
        bool seen = false;
        for (int i = 0; i < n; i++)
          if (cores[i] == core_id && pkgs[i] == pkg_id) { seen = true; break; }
        if (!seen && n < CPU_SETSIZE) { cores[n] = core_id; pkgs[n] = pkg_id; n++; }
      }
      best = n;
    }
#endif
    const int hw = scorch_num_procs();
    if (best > 0) return (hw > 0 && best > hw) ? hw : best;
    return hw > 0 ? hw : 1;
  }();
  return cached;
}

inline long scorch_llc_bytes() {
  static const long cached = [] {
    if (const char* e = std::getenv("SCORCH_LLC_BYTES")) {
      if (*e) { long v = std::atol(e); if (v > 0) return v; }
    }
    long best = 0;
#if defined(__APPLE__)
    // A plain array, not a braced list, for the reason given in scorch_pcore_count: a
    // range-for over {...} needs <initializer_list>, which this header does not include
    // and only ever got transitively from whatever torch header preceded it.
    static const char* const keys[] = {"hw.perflevel0.l2cachesize", "hw.l2cachesize"};
    for (const char* key : keys) {
      int64_t v = 0; size_t len = sizeof(v);
      if (sysctlbyname(key, &v, &len, nullptr, 0) == 0 && v > 0) {
        best = (long)v; break;
      }
    }
#elif defined(__linux__)
    for (int idx = 0; idx < 10; idx++) {
      char path[128];
      std::snprintf(path, sizeof(path),
                    "/sys/devices/system/cpu/cpu0/cache/index%d/size", idx);
      FILE* f = std::fopen(path, "r");
      if (!f) continue;
      char buf[32] = {0};
      if (std::fgets(buf, sizeof(buf), f)) {
        long mult = 1;
        for (char* q = buf; *q; ++q) {
          if (*q == 'K') { mult = 1024; *q = 0; break; }
          if (*q == 'M') { mult = 1024 * 1024; *q = 0; break; }
          if (*q == '\n') { *q = 0; break; }
        }
        const long n = std::atol(buf) * mult;
        if (n > best) best = n;
      }
      std::fclose(f);
    }
#endif
    // Same fallback as tiling.query_llc, per platform. A different one here would
    // make the claim above false in exactly the case it matters -- the query
    // failing is when the two gates have nothing but the fallback to agree on.
#if defined(__APPLE__)
    return best > 0 ? best : (long)(16 << 20);
#else
    return best > 0 ? best : (long)(36 << 20);
#endif
  }();
  return cached;
}

// One pool read serving both of the row ceiling's pool-conditioned tests: the floor (the
// rule only applies on a wide enough pool) and the row-bind form (the rule applies where
// the row proxy is below the width available). Reading it once, and only when one of the
// two is enabled, is deliberate -- a pool read hoisted above the cheap tests is how an
// earlier version of this rule charged every call for a branch that could not fire.
//
// Deliberately the caller's POOL and not omp_get_num_procs(): num_procs is 18 on a
// 6-thread ARM host, which straddles any floor set between this project's two machines.
inline bool ceil_pool_ok(int nthreads_override, long minthreads, bool rowbind, long rows) {
  const long pool = nthreads_override > 0 ? (long)nthreads_override
                                          : (long)omp_get_max_threads();
  if (minthreads > 0 && pool < minthreads) return false;
  if (rowbind && rows / SCORCH_ROWS_PER_THREAD >= pool) return false;
  return true;
}

// The work the drop-in SpMM states to scorch_spmm_nthreads for one call, in the units
// SCORCH_GRAIN_SPMM is stated in. A nonzero is credited its output width, floored at 16: gathering
// its B row touches a whole 64-byte line however narrow the row is. An empty row whose zeros the
// workers store (`empty_rows`, 0 when they do not) is credited its output width.
//
// Rows themselves are not credited, and that was measured rather than overlooked (2026-10).
// Crediting each non-empty row one nonzero, or each empty row sixteen, put every k=1 matrix of
// short rows that trailed MKL on the pool -- and also moved products whose one worker was faster
// back to back (k=2 0.79-0.84, DLMC k=1-4 0.61-0.77 where it fired). The per-row cost is real: it
// is the term a model of one worker's time is missing without it. But the grain is a work floor,
// and the decision it stands for is a time break-even against the pool's own floor, which these
// credits do not state.
inline long scorch_spmm_work(long nnz, long empty_rows, long width, long out_width) {
  const long w = width < 16 ? 16L : width;
  return nnz * w + empty_rows * out_width;
}

// The thread count the drop-in SpMM actually runs on, given the caller's override.
//
// Extracted so there is ONE implementation. The SpMM used to compute this inline
// and a calibration harness recomputed it in Python from torch.get_num_threads(),
// which is not the same number: omp_get_num_procs() reports 32 on a 24-physical-
// core part, so the harness attributed the kernel's chunk to a thread count the
// kernel never used, and then classified cells as "the rule changed nothing" that
// it had in fact changed. A restated policy is a second thing that can be wrong,
// and it is wrong silently.
//
// override <= 0 means pure policy, which is what the standalone and panel paths
// want. Otherwise adopt the host count to avoid a pipeline team reshape, bounded
// two ways so a small product cannot regress: never past the row-parallelism
// ceiling (a 130-row product at wide k clears the work floor but cannot feed 16
// workers), and never below the policy count, so big graphs keep a higher one.
// work_true is nnz*k, the actual arithmetic. `work` is nnz*max(k,16): the floor is
// there because a row of one column still costs a whole cache line, which is the
// right measure for throttling threads on BANDWIDTH, and the wrong one for deciding
// how many threads to WAKE -- at k=1 it overstates the arithmetic sixteenfold. That
// mattered: raising the count off the row proxy on the strength of the floored
// measure made the 20-50 us cells 0.920 (float32, 40% of them more than 10% slower),
// because the extra team's ramp is a large fraction of a 30 us kernel. Callers that
// pass only one number get the old behaviour.
inline int scorch_spmm_nthreads(long work, long rows, int nthreads_override,
                                long work_true = -1, long nnz = -1, bool full_team = false) {
  if (work_true < 0) work_true = work;
  long rpt = SCORCH_SPMM_ROWS_PER_THREAD;
#ifdef SCORCH_TUNE_HOOKS
  // A/B hook: 16 reproduces the pre-change policy exactly (the raise below is then
  // unreachable), which is what the control arm needs. Compiled out of the shipped .so.
  { const char* e = std::getenv("SCORCH_SPMM_ROWS_PER_THREAD");
    if (e && *e) { long v = std::atol(e); if (v > 0) rpt = v; } }
#endif
  // The row-axis capacity. rows/SCORCH_ROWS_PER_THREAD is what ships; where a
  // minimum nonzero count per worker is configured, that requirement is stated in
  // nonzeros instead and the larger of the two wins, so this can only widen.
  long rows_axis = rows / SCORCH_ROWS_PER_THREAD;
  long nnz_per_thread = SCORCH_SPMM_NNZ_PER_THREAD;
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_SPMM_NNZ_PER_THREAD");
    if (e && *e) { long v = std::atol(e); if (v >= 0) nnz_per_thread = v; } }
#endif
  // Whether the nonzero statement is allowed to fire at all. Unconditionally it is a
  // null: over 2172 cells on an Intel Core i9-14900K it reads 1.2579 against
  // back-stealing's 1.2670 on float32 and 1.2362 against 1.2374 on float64. That null
  // is a gain and a loss cancelling. Scored against the same-code floor inside each
  // region, it is 1.1109 (float32, z=3.38) and 1.1542 (float64, z=3.18) on the 42 cells
  // with few rows and very high degree, and 0.9837 (float32, z=-2.63) on the 276 cells
  // with few rows and ordinary degree. So both conditions are load-bearing: the row cap
  // has to be leaving most of the machine idle AND each row has to still have thousands
  // of nonzeros to chew. kl02 (71 rows, degree 2993) is the shape it is for; a 64-row
  // pruned-ResNet layer at degree 288 with 18432 nonzeros in total is the shape it must
  // not catch.
  //
  // Both thresholds are read off one host and one corpus, so both are hooks and the
  // compiled-in defaults leave the rule OFF. Promote them only once the M5 and the
  // held-out large-A corpus agree.
  //
  // Re-measured with equal environment-variable counts across arms, which the first
  // measurement did not have: over 2660 cells on the i9-14900K the rule reads 1.1125
  // (float32, z=3.38) and 1.1926 (float64, z=5.31) inside this gate against floors of
  // 1.0180 and 0.9956, and the cells below MKL there fall 53 -> 47 and 48 -> 40. The
  // earlier null was the arm being charged for naming two extra knobs. Capping at the
  // caller's pool costs x86 nothing (1.1059 / 1.1978), so if that is what ARM needs it
  // is free here.
  //
  // What a HOOKED grid cannot decide is whether the rule is inert where it cannot fire.
  // Outside the gate all four variants read 0.9863-0.9962 with z from -6 to -19, ordered
  // by how many variables each arm sets that this function also looks up -- one extra
  // successful getenv and one atol per call. Padding the environment equalises the
  // number of NAMES, not the number of LOOKUPS, so the question needs a compiled-in
  // three-build (rw_stage16.sh / an_ceil3.py) and not another arm.
  long ceil_maxrows = SCORCH_SPMM_CEIL_MAXROWS;
  long ceil_mindeg = SCORCH_SPMM_CEIL_MINDEG;
  bool ceil_cap_pool = SCORCH_SPMM_CEIL_CAP_POOL != 0;
  long ceil_minthreads = SCORCH_SPMM_CEIL_MINTHREADS;
  bool ceil_rowbind = SCORCH_SPMM_CEIL_ROWBIND != 0;
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_SPMM_CEIL_MINTHREADS");
    if (e && *e) { long v = std::atol(e); if (v >= 0) ceil_minthreads = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_CEIL_ROWBIND");
    if (e && *e) ceil_rowbind = std::atol(e) != 0; }
  { const char* e = std::getenv("SCORCH_SPMM_CEIL_MAXROWS");
    if (e && *e) { long v = std::atol(e); if (v >= 0) ceil_maxrows = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_CEIL_MINDEG");
    if (e && *e) { long v = std::atol(e); if (v >= 0) ceil_mindeg = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_CEIL_CAP_POOL");
    if (e && *e) ceil_cap_pool = std::atol(e) != 0; }
#endif
  // The row condition stays a row count. Stating it as the mechanism instead -- the row
  // proxy is below the width available, rows/SCORCH_ROWS_PER_THREAD < pool, which is
  // rows < 384 on a 24-thread host against the constant's 128 -- was built and measured
  // and pays nothing: over the region where the two forms differ (129..383 rows at
  // degree >= 192, 130 cells but only NINE matrices) the row-bind form reads 1.0053 and
  // its pool-capped variant 1.0370 against a 1.0015 floor, z of 0.15 and 1.27 aggregated
  // per matrix. At cell level the second of those reads z=3.15, which is what five widths
  // of the same nine matrices look like when they are counted as independent.
  // The floor reads the caller's POOL, not the resolved count and not
  // omp_get_num_procs(): the resolved count is what this rule is about to change, and
  // num_procs is 18 on a 6-thread ARM host, which straddles any floor between the two
  // machines. That distinction already cost one grid -- see the work gate's ceiling.
  //
  // It is evaluated LAST and only when a floor is set, so that with the ceiling off --
  // which is the default -- this costs nothing and no omp call is made. A pool read
  // hoisted above the cheap tests is how an earlier version of this rule charged every
  // call for a branch that could not fire.
  // The row-bind form replaces the row-count test rather than adding to it, and the pool
  // test is evaluated last and only when something needs it, so with both off -- the
  // default -- this reads exactly as it did before and makes no omp call.
  const bool ceil_needs_pool = ceil_rowbind || ceil_minthreads > 0;
#if defined(SCORCH_TUNE_HOOKS) || SCORCH_SPMM_NT_CAP != 0
  long ceil_request = 0;   // see SCORCH_SPMM_NT_CAP_FLOOR_CEIL
#endif
  if (nnz_per_thread > 0 && nnz > 0 &&
      (ceil_rowbind || ceil_maxrows <= 0 || rows <= ceil_maxrows) &&
      (ceil_mindeg <= 0 || nnz >= ceil_mindeg * rows) &&
      (!ceil_needs_pool ||
       ceil_pool_ok(nthreads_override, ceil_minthreads, ceil_rowbind, rows))) {
    long by_nnz = nnz / nnz_per_thread;
    if (by_nnz > rows) by_nnz = rows;      // one worker per row is the hard ceiling
    // ... and optionally at the pool the CALLER manages rather than at the machine.
    // Inside the gate above the rule reads 1.1109/1.1542 on an Intel Core i9-14900K and
    // 0.934/0.948 on the M5, and the candidate mechanism for that disagreement is here:
    // the widened count is capped by omp_get_num_procs(), which is 32 against torch's
    // 24 on the i9-14900K but 18 against torch's 6 on the M5. So the same rule widens
    // kl02 from 4 workers to 22 inside a 24-thread pool on one host and to 18 -- three
    // times the pool, pulling in twelve efficiency cores -- on the other. Capping at
    // the override makes the ARM widening 4 -> 6 and leaves the x86 widening untouched,
    // which is the claim to test.
    if (ceil_cap_pool && nthreads_override > 0 && by_nnz > (long)nthreads_override)
      by_nnz = (long)nthreads_override;
    if (by_nnz > rows_axis) rows_axis = by_nnz;
#if defined(SCORCH_TUNE_HOOKS) || SCORCH_SPMM_NT_CAP != 0
    // Remembered so the final cap can decline to undo it. Tracked only where a cap can be
    // live, so a build with the cap off pays neither the store nor the stack slot.
    ceil_request = by_nnz;
#endif
  }
  // A/B hook: the grain the BASE path divides the work by. 150000 nonzero-units is
  // about sixty-five microseconds of single-thread work, which is a very conservative
  // bar for "is a second worker worth waking" when fork/join is two to five. It is
  // what holds the mostly-empty matrices to one thread: Pd_b is 8081 rows holding
  // 6323 nonzeros, so at k=1 its floored work is 101168 against the grain and it runs
  // single-threaded in 24 us where MKL takes 15.3. Lowering it is NOT obviously right
  // -- raising thread counts off this same floored measure by a different route made
  // the 20-50 us cells 0.920 -- so the point of the hook is to ask rather than assume.
  long grain = SCORCH_GRAIN_SPMM;
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_SPMM_GRAIN");
    if (e && *e) { long v = std::atol(e); if (v > 0) grain = v; } }
#endif
  // The proxy count, exactly as before when nnz_per_thread is 0 and the grain is the
  // default: rows_axis is then rows/SCORCH_ROWS_PER_THREAD and dividing it by 1
  // reproduces the old expression including its truncation.
  // WHICH work measure bounds the base count. `work` is nnz*max(k,16): a time proxy that
  // floors the k term at a cache line, which is right for throttling a bandwidth-bound product
  // and overstates a k=1 product SIXTEENFOLD. At k=1 the proxy therefore never binds, and
  // rows/SCORCH_ROWS_PER_THREAD alone sets the count -- a 256-row product with 294912 nonzeros
  // gets 16 workers for roughly 4 us of arithmetic, and measures 30.0 us of kernel time against
  // MKL's 22.6, which is 7.2 cycles a nonzero per thread against a bound under one. The raise
  // gate below already reads work_true for exactly this reason; the same correction on the base
  // bound has never been priced. Off by default, and `work` is what ships until a grid on both
  // hosts says otherwise.
  long base_work = SCORCH_SPMM_BASE_WORK_TRUE != 0 ? work_true : work;
#ifdef SCORCH_TUNE_HOOKS
  // Reads both ways, so an arm can force the floored measure back on in a build whose constant
  // has been promoted. Setting it to 0 is what it always was: the floored measure.
  { const char* e = std::getenv("SCORCH_SPMM_BASE_WORK_TRUE");
    if (e && *e) base_work = std::atol(e) != 0 ? work_true : work; }
#endif
  int nthreads = scorch_nthreads(base_work, rows_axis, grain, 1, 1);
  // Then raise it where the ROW proxy, not the work, is what bound it -- a 64-row
  // pruned-ResNet layer at k=512 is 62 grains of arithmetic held to 4 workers -- but
  // only as far as the real arithmetic supports: one grain per worker. Both bounds
  // are needed. rows/rpt alone wakes 31 threads for a k=1 product whose whole
  // kernel is 30 us; work_true/grain alone would ignore that a worker still needs
  // rows to work on.
  if (rpt < SCORCH_ROWS_PER_THREAD) {
    long cand = rows / rpt;
    // The bound is REAL arithmetic on purpose (see the constant's comment). The
    // hook prices the other reading: nnz*max(k,16) is a TIME proxy, and how many
    // workers a product can feed is a question about time, not about multiply-adds.
    // It is what strands the high-degree narrow-k class -- kl02 at k=2 has 425072
    // multiply-adds, one grain, and 3400576 units of the floored measure, eleven.
    long raise_work = SCORCH_SPMM_RAISE_ON_FLOORED != 0 ? work : work_true;
#ifdef SCORCH_TUNE_HOOKS
    // Reads both ways, so an arm can force real arithmetic back on in a build whose constant has
    // been promoted -- the same shape as the base bound's hook, and for the same reason.
    { const char* e = std::getenv("SCORCH_SPMM_RAISE_ON_FLOORED");
      if (e && *e) raise_work = std::atol(e) != 0 ? work : work_true; }
#endif
    const long by_true = raise_work / (SCORCH_SPMM_RAISE_GRAINS * SCORCH_GRAIN_SPMM);
    if (cand > by_true) cand = by_true;
    const long hw = (long)scorch_num_procs();
    if (cand > hw) cand = hw;
    if (cand > (long)nthreads) nthreads = (int)cand;
  }
  // Which work measure gates the composition adoption. `work` is nnz*max(k,16) --
  // the k term floored at a cache line, which is right for throttling a
  // bandwidth-bound product and overstates a k=1 product SIXTEENFOLD. Gating the
  // adoption on it means a product with 12625 nonzero-units of real arithmetic
  // reads 202000 against a 150000 grain and gets the whole host team.
  //
  // Measured on the M5 over the 40 matrices where the home-range partition was worst,
  // forcing ONE thread beat the adopted count on 31 of 40 cells at k=1, 28 of 40 at
  // k=2 and 29 of 40 at k=8, geomean 1.197 / 1.156 / 1.142 in favour of one thread;
  // at k=64, where the floor does not bite, the adopted count is right and wins
  // 1.68x. This is the same defect that has already been fixed twice elsewhere --
  // the raise gate above reads work_true for exactly this reason.
  long gate_work = work;
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_SPMM_OVERRIDE_GATE_TRUE");
    if (e && *e && std::atol(e) != 0) gate_work = work_true; }
#endif
  if (nthreads_override > 0 && (SCORCH_SPMM_FORCE_TEAM == 2 || gate_work >= grain)) {
    // Deliberately the 16-rows-per-worker ceiling, not rpt. This is the composition
    // path -- adopt the host team so a pipeline does not reshape at every op
    // boundary -- and widening it too would raise the count on the very k=1 cells
    // the gate above just declined to raise, by a different route.
    // Deliberately rows/SCORCH_ROWS_PER_THREAD and NOT the widened rows_axis. The
    // base path above pairs its ceiling with a work term, so widening it there cannot
    // over-thread a small product; this path has no work term at all, and sharing the
    // widened ceiling here is what made the nonzero-expressed ceiling fail on ARM --
    // 64-row pruned ResNet layers went from 4 workers to 6 on a 20-microsecond kernel
    // and ran 1.5-2x slower, 6.4% of cells more than 10% slower against a 1.4% floor.
    // The ceiling was not choosing 6 workers for those; this line was.
    // On the full-width team (SCORCH_SPMM_FULL_TEAM_ROWS) the ceiling is one worker per row.
    const long by_rows = (SCORCH_SPMM_FULL_TEAM_ROWS != 0 && full_team)
                             ? rows : rows / SCORCH_ROWS_PER_THREAD;
    long cand = (long)nthreads_override < by_rows ? (long)nthreads_override : by_rows;
    // Graded adoption: cap the adopted count so each worker gets a grain of REAL
    // arithmetic, rather than switching wholesale between the host count and the
    // policy's. Never below one, so this can only lower an adopted count and never
    // decline the adoption -- the pipeline still gets one shared team.
    long adopt_grain = SCORCH_SPMM_ADOPT_GRAIN;
#ifdef SCORCH_TUNE_HOOKS
    { const char* e = std::getenv("SCORCH_SPMM_ADOPT_GRAIN");
      if (e && *e) { long v = std::atol(e); if (v >= 0) adopt_grain = v; } }
#endif
    if (adopt_grain > 0) {
      long by_real = work_true / adopt_grain;
      if (by_real < 1) by_real = 1;
      if (cand > by_real) cand = by_real;
    }
    const long hw = (long)scorch_num_procs();    // never oversubscribe the box
    if (cand > hw) cand = hw;
    if (cand > (long)nthreads) nthreads = (int)cand;
  }
#ifdef SCORCH_TUNE_HOOKS
  // A/B hook: force the FINAL count, after both the policy and the composition
  // adoption. SCORCH_TUNE_THREADS cannot do this -- it sets the policy count and
  // the adoption path then raises it straight back -- and asking "is this shape
  // better on fewer threads" needs the answer to survive to the launch. Scorch
  // against itself, so it does not inherit the kernel-timer-vs-whole-call
  // asymmetry that the MKL comparison has. Compiled out of the shipped .so.
  { const char* e = std::getenv("SCORCH_SPMM_NT_FORCE");
    if (e && *e) { long v = std::atol(e);
      if (v > 0) { const long hw2 = (long)scorch_num_procs();
                   nthreads = (int)(v > hw2 ? hw2 : v); } } }
#endif
  // The final ceiling (see SCORCH_SPMM_NT_CAP). Deliberately last: the adoption branch
  // above is what raises the count to the pool or past it, so a ceiling applied before it
  // would be undone. Deliberately a cap: it can only lower the count, never raise one,
  // which is what makes it inert on the cells where forcing the same value is ruinous.
  //
  // The whole block is compiled out when the constant is 0 and the hooks are off. That is
  // not cosmetic -- leaving a dead branch and its locals in place once added ten x86
  // instructions and reshuffled every stack slot in this function, and marking them
  // constexpr did not help.
#if defined(SCORCH_TUNE_HOOKS) || SCORCH_SPMM_NT_CAP != 0
  {
    long nt_cap = SCORCH_SPMM_NT_CAP;
#ifdef SCORCH_TUNE_HOOKS
    { const char* e = std::getenv("SCORCH_SPMM_NT_CAP");
      if (e && *e) nt_cap = std::atol(e); }
#endif
    if (nt_cap == -2) {
      // The pool the caller manages, exactly as ceil_pool_ok reads it: the override when the
      // caller passed one, otherwise what the framework has configured. Deliberately not
      // omp_get_num_procs(), which is the whole defect being corrected.
      nt_cap = nthreads_override > 0 ? (long)nthreads_override : (long)omp_get_max_threads();
    } else if (nt_cap < 0) {
      nt_cap = (long)scorch_pcore_count();
    }
    // ALSO cap at the physical cores this process can run on, when asked to.
    //
    // MEASURED AND REJECTED. Kept behind the hook because re-pricing it later is then cheap, and
    // because the numbers below are worth having; do not turn it on without re-reading them.
    //
    // The case for it looked strong. On a 32-logical-CPU allocation over 16 physical cores, forcing
    // one worker per core is 1.24-1.35x on the native symbol at every width below two million
    // nonzeros, on both dtypes, and it flips cells from losing to beating MKL. Neither of the
    // project's other hosts is affected: an Intel Core i9-14900K's pool of 24 IS its 24 physical
    // cores and the M5's is 6 against 18, so min() leaves both untouched by construction.
    //
    // Two gates then failed, independently.
    //
    //   * HARM, with the count forced to the final value (an override cannot do it -- it sets the
    //     recruit-decline threshold to twice itself and stops binding on the largest matrices):
    //     above ten million nonzeros the cap costs 4.5% on float32 and 2.9% on float64, against
    //     floors of 0.9998 and 1.0039. Large products are DRAM-bound and the second sibling helps
    //     there by keeping more requests outstanding.
    //
    //   * THE CALLER PATH, through ops.matmul with the plan cache live, 129 matrices x 6 widths x 2
    //     passes: 0.8994 and 0.8994/0.8923 against A/A floors of 0.9980-0.9997, z from -9.3 to
    //     -11.7, and the cells below MKL rising 482 -> 535 (float32) and 332 -> 390 (float64). The
    //     kernel-level win does not survive on the path a caller takes. The resolved count is not
    //     only a worker count: scorch_spmm_chunk and scorch_spmm_partition_mode both consume it, so
    //     lowering it moves two other decisions, and on the caller path that is a net loss.
    //
    // scorch_phys_cores_avail() itself stays exported and is not dead: it is the only way to tell a
    // cgroup's physical cores from scorch_pcore_count()'s machine-wide answer, and conflating those
    // two is what made this look inert on the host where it binds.
    //
    // Placed here, inside the existing final cap, and NOT as a separate earlier cap. A
    // separate one was written first and was wrong: lowering the count before the block
    // below drops it under the `2 * pool` recruit gate, which does not merely lower a
    // thread count -- it routes the drop-in and fused SpMM kernels back onto the pool
    // permanently and gives up a measured 2.18x on the largest autoencoder bucket. Folding
    // the physical-core count into nt_cap instead means it inherits every safeguard that
    // block already carries, including the decline.
    //
    // A second min(), so the effective cap is the SMALLER of the caller's pool and the
    // core count. That is what makes it inert on both of the project's existing hosts by
    // construction rather than by measurement: the i9-14900K caps at min(24, 24) and the M5 at
    // min(6, 18), both unchanged, while an allocation of 32 logical CPUs over 16 physical
    // cores caps at 16 instead of 32.
    // Compiled out entirely when the constant is 0 and the hooks are off, rather than left
    // as a dead branch with a live local. That is the pattern the surrounding block already
    // uses and its comment says why: a dead branch and its locals here once added ten x86
    // instructions and reshuffled every stack slot in this function, and constexpr did not
    // help.
#if defined(SCORCH_TUNE_HOOKS) || SCORCH_SPMM_NT_CAP_PHYS != 0
    {
      bool cap_phys = SCORCH_SPMM_NT_CAP_PHYS != 0;
#ifdef SCORCH_TUNE_HOOKS
      { const char* e = std::getenv("SCORCH_SPMM_NT_CAP_PHYS");
        if (e && *e) cap_phys = std::atol(e) != 0; }
#endif
      if (cap_phys) {
        const long phys = (long)scorch_phys_cores_avail();
        if (phys > 0 && phys < nt_cap) nt_cap = phys;
      }
    }
#endif
    bool floor_ceil = SCORCH_SPMM_NT_CAP_FLOOR_CEIL != 0;
#ifdef SCORCH_TUNE_HOOKS
    { const char* e = std::getenv("SCORCH_SPMM_NT_CAP_FLOOR_CEIL");
      if (e && *e) floor_ceil = std::atol(e) != 0; }
#endif
    // Never below what the row ceiling asked for, when it asked for more. This can only ever
    // RAISE the effective cap, and only on cells where the ceiling fired -- so with the ceiling
    // off, which is the default, ceil_request is 0 and this is exactly the plain cap.
    if (floor_ceil && ceil_request > nt_cap) nt_cap = ceil_request;
    // DECLINE the cap where it would disable a recruit worth having.
    //
    // Two SpMM kernels -- the drop-in spmm_csr_v2_core and the fused
    // spmm_csr_linear_fused_float -- launch their own omp team instead of using
    // at::parallel_for when the resolved count reaches twice the caller's pool, to reach
    // cores the pool excludes (on Apple silicon torch's pool is the 6 P-cores and the 12
    // E-cores sit idle). Capping the count at the pool makes `nthreads >= 2 * pool`
    // unsatisfiable, so it does not merely lower a thread count: it routes those kernels
    // back onto the pool permanently.
    //
    // That is worth having or not having depending on the WORK, which the count test cannot
    // see. On the autoencoder grid (84 layers, 7 configs, 3 sparsities, batch 256) the ratio
    // of pool-launch over team-launch by work is
    //
    //       nnz*k  <10M   10-20M   20-40M   40-80M   >80M
    //       ratio  1.192   0.962    0.770    0.632   0.458
    //
    // -- the team is worth 2.18x on the largest bucket and costs 19% on the smallest, and the
    // crossing is between ten and twenty million. So: cap freely when no recruit is at stake,
    // and when one is, cap only below the threshold.
    //
    // On an all-physical-cores pool no recruit is EVER at stake (x86: pool 24, gate at 48,
    // count at most 32), so this condition cannot fire there and the cap stays unconditional
    // -- which is what the x86 grid measured, +6% at every width. The threshold is therefore
    // a hybrid-pool rule that is structurally inert on a uniform one, not a second policy.
    long recruit_min_work = SCORCH_SPMM_RECRUIT_MIN_WORK;
#ifdef SCORCH_TUNE_HOOKS
    { const char* e = std::getenv("SCORCH_SPMM_RECRUIT_MIN_WORK");
      if (e && *e) recruit_min_work = std::atol(e); }
#endif
    if (recruit_min_work > 0 && work_true >= recruit_min_work) {
      // The pool the launch site reads is at::get_num_threads(), which is what the caller
      // passes as the override; and the recruit branch is reachable only when it did pass
      // one (use_atparallel requires nthreads_override > 0).
      const long pool = nthreads_override > 0 ? (long)nthreads_override
                                              : (long)omp_get_max_threads();
      if ((long)nthreads >= 2 * pool) nt_cap = 0;   // 0 means "no cap", below
    }
    if (nt_cap > 0 && (long)nthreads > nt_cap) nthreads = (int)nt_cap;
  }
#endif
  // The caller's thread setting bounds every branch above, the recruit decline included: the
  // decline may lift the pool cap, but not past a count the caller asked for (see
  // scorch_thread_ceiling). With no setting the ceiling is scorch_num_procs(), which every branch
  // above already stays within, so there this never lowers the count.
  {
    const int ceiling = scorch_thread_ceiling();
    if (nthreads > ceiling) nthreads = ceiling;
  }
#if SCORCH_SPMM_FORCE_TEAM == 1
  nthreads = 1;
#endif
  return nthreads;
}

// The worker count spmm_csr_v2_core resolves for a call: `nnz` nonzeros in `rows` rows at width
// `width` into rows of `out_width`, `empty_rows` of them empty rows whose zeros its workers store
// (0 when they do not). It is scorch_spmm_nthreads over the work scorch_spmm_work states for that.
// The core asks it, and so does SpmmCsrPlan::run_gathered, which has to know before the call
// whether the product will run on a team.
inline int scorch_spmm_v2_workers(long nnz, long empty_rows, long width, long out_width, long rows,
                                  int nthreads_override, bool full_team) {
  return scorch_spmm_nthreads(scorch_spmm_work(nnz, empty_rows, width, out_width), rows,
                              nthreads_override, nnz * width, nnz, full_team);
}


// ---------------------------------------------------------------------------------------------
// ROW-SPLIT PARTITION: the load-balance ceiling, and how to tell when it binds.
//
// Every partition mode below hands out WHOLE ROWS. So no schedule can finish before the largest
// single row is done, and nnz / LPT(N) -- the longest-processing-time-first makespan over the real
// degree sequence -- is an upper bound on the speedup the kernel can reach at N workers, whatever
// the inner loop does. Three matrices in the corpus hold a tenth of themselves in ONE row (nw14
// 90951 of 904910, connectus 120065 of 1127525, lp_osa_14 38336 of 317097), which caps them at
// 8.3-10.0 of 24 workers. The prediction that follows from that -- for those three, maxdeg already
// exceeds nnz/12, so C(12) = C(24) and doubling the workers must buy exactly nothing -- was made
// from indptr before any timing was read and then measured: those twelve cells read 0.9065 from 12
// -> 24 workers where the 1176 cells with a rising ceiling read 1.0298. They are three of the seven
// cells still below MKL after a perfect per-cell thread oracle.
//
// scorch_spmm_row_imbalance answers "does one row exceed its fair share, and by how much" in
// O(N log rows) and WITHOUT a pass over the degrees. The identity it uses: cut the nonzeros into N
// equal pieces and find the row containing each cut. A row of degree >= nnz/N spans at least one
// whole piece, so two consecutive cuts land in it; and conversely two cuts can only land in the
// same row if that row is at least a piece wide. So the longest run of cuts sharing a row is the
// factor by which the widest row exceeds nnz/N -- which is exactly the ratio the ceiling is about,
// measured on the partition that will actually run rather than on a summary statistic. An O(rows)
// max-degree scan was the first version and is not needed: on a matrix with as many rows as
// nonzeros it costs a second walk of indptr on every call, for an answer these 400-odd operations
// already give.
//
// N here is a FIXED reference width, not the host's thread count, and that is deliberate. Splitting
// a row changes the order its nonzeros are summed, so a decision that read the pool would make the
// result depend on OMP_NUM_THREADS. Today's kernel gives the same answer for any thread count and
// that is worth keeping, so the decision is stated against a constant and the same matrix splits
// the same way on every host. The cost is that a host with fewer workers than the reference may
// build a split it cannot use; the cost of that is the scratch traffic, which is bounded below.
template <typename Pos = int>
inline int scorch_spmm_row_imbalance(const Pos* A1_pos, long rows, long refn) {
  if (!A1_pos || rows <= 0 || refn <= 1) return 1;
  const long nnz = (long)A1_pos[rows];
  if (nnz <= 0) return 1;
  int worst = 1, run = 1;
  long prev = -1;
  for (long w = 1; w < refn; ++w) {
    const long target = nnz * w / refn;      // the nonzero index this cut falls on
    // Largest r with A1_pos[r] <= target: the row that owns that nonzero.
    long lo = 0, hi = rows - 1;
    while (lo < hi) {
      const long mid = lo + ((hi - lo + 1) >> 1);
      if ((long)A1_pos[mid] <= target) lo = mid; else hi = mid - 1;
    }
    if (lo == prev) { if (++run > worst) worst = run; } else run = 1;
    prev = lo;
  }
  return worst;
}

// The nonzero width of one segment. A function of the CALL only -- never of the worker count, for
// the reason above.
//
// THREE bounds meet here, each with a mechanism, and the middle one was found the hard way.
//
//   * from ABOVE, the makespan. Longest-processing-time-first over units of at most `seg` nonzeros
//     finishes no later than nnz/N + seg, so `seg` IS the excess over the ideal nnz/N; asking for
//     that excess to be 1/OVER of a fair share at the reference width gives seg = nnz/(refn*OVER).
//     At refn 64 and OVER 8 that is nnz/512, six percent over ideal on 32 workers.
//   * from ABOVE also, the B footprint. A unit reads one row of B per nonzero it holds, so it
//     touches up to seg * k * elem bytes of B, and a unit that does not keep that resident streams B
//     from memory instead of from cache. This is a real effect and it is why a fixed 256-nonzero
//     width beat the makespan-derived one on the wide-k cells: on a 600000-row matrix of mean degree
//     9 at k=64, seg 256 (64 KB of B) read 1.690 of the unsplit kernel and seg 11445 (2.9 MB) read
//     1.057. Same matrix, same balance, 1.6x apart on where B lives.
//   * from BELOW, a unit has to be worth claiming at all: SCORCH_SPMM_SEG_MIN nonzeros, which at
//     k=64 is sixteen thousand fused multiply-adds. The floor also means a matrix whose widest row
//     is under one segment splits into exactly its own rows and runs bit-identically to today.
//
// Two ways of getting this wrong were measured. A fixed 256 chopped a wide row of a 26.6-million-
// nonzero matrix into 9033 units, and the per-unit overhead was the whole residual cost on low-degree
// matrices at narrow k, where B is small and its footprint bound is slack. Ignoring the footprint
// bound cost 1.6x at k=64. Neither bound dominates; both apply.
// The rows the split cares about, found WITHOUT a pass over the degrees.
//
// A row whose nonzero interval is longer than the spacing between equal-nonzero cuts must contain at
// least one cut, because an interval longer than the spacing always contains a multiple of it. So
// locating the refn-1 cuts -- the same binary searches scorch_spmm_row_imbalance already does --
// yields a set that contains EVERY row of degree above nnz/refn. It may also contain narrower rows,
// which is harmless: the caller and the kernel both apply the same degree test, so a narrow row in
// the set contributes nothing.
//
// This exists because scanning every degree was measured to be the entire cost of the mechanism on
// matrices with many short rows. Even a parallel two-pass scan cost 42% of a 111-microsecond kernel
// on a 40216-row matrix, most of it two thread-pool launches for five blocks of trivial work.
// Returns the number of rows written, ascending, or -1 if they do not fit in cap.
template <typename Pos = int>
inline long scorch_spmm_wide_rows(const Pos* A1_pos, long rows, long refn, long min_deg,
                                 int* out, long cap) {
  if (!A1_pos || rows <= 0 || refn <= 1 || !out || cap <= 0) return 0;
  const long nnz = (long)A1_pos[rows];
  if (nnz <= 0) return 0;
  long n = 0, prev = -1;
  for (long w = 1; w < refn; ++w) {
    const long target = nnz * w / refn;
    long lo = 0, hi = rows - 1;
    while (lo < hi) {
      const long mid = lo + ((hi - lo + 1) >> 1);
      if ((long)A1_pos[mid] <= target) lo = mid; else hi = mid - 1;
    }
    if (lo == prev) continue;                 // the cuts are ascending, so equal means adjacent
    prev = lo;
    if ((long)A1_pos[lo + 1] - (long)A1_pos[lo] <= min_deg) continue;
    if (n >= cap) return -1;
    out[n++] = (int)lo;
  }
  return n;
}

inline long scorch_spmm_seg_width(long nnz, long k, long elem_size) {
  long floor_seg = SCORCH_SPMM_SEG_MIN;
  long refn = SCORCH_SPMM_SPLIT_REFN;
  long over = SCORCH_SPMM_SEG_OVER;
  long bfoot = (long)SCORCH_SPMM_SEG_BFOOT_KB * 1024L;
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_SPMM_SEG_MIN");
    if (e && *e) { long v = std::atol(e); if (v > 0) floor_seg = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_SPLIT_REFN");
    if (e && *e) { long v = std::atol(e); if (v > 1) refn = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_SEG_OVER");
    if (e && *e) { long v = std::atol(e); if (v > 0) over = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_SEG_BFOOT_KB");
    if (e && *e) { long v = std::atol(e); if (v > 0) bfoot = v * 1024L; } }
#endif
  long seg = (refn > 0 && over > 0) ? nnz / (refn * over) : floor_seg;      // makespan
  if (k > 0 && elem_size > 0 && bfoot > 0) {
    const long by_b = bfoot / (k * elem_size);                             // B footprint
    if (by_b < seg) seg = by_b;
  }
  return seg > floor_seg ? seg : floor_seg;                                // worth claiming
}

// What the row-split partition hands the kernel. Deliberately NOT an array over rows.
//
// The first design built one entry per row, and that was measured to be the whole cost of the
// mechanism on matrices with many short rows: a hooks arm that constructed the arrays and then ran
// the UNSPLIT kernel read 0.451 of the unsplit kernel on a 600000-row matrix of mean degree 9 at
// k=1, while the split itself read 1.021 of that arm. The construction was the loss, entirely.
//
// So there is no per-row array. Units [0, n_row_units) ARE the rows, and a row wider than one
// segment is truncated to its first segment -- which needs no lookup, because a row is split
// exactly when its degree exceeds `seg`, so its first unit is [A1_pos[i], A1_pos[i] + seg). Only
// the LATER segments need describing, and there are nnz/seg of them at most, never rows of them.
// There is no nnz_total field, and there was one. A caller that filled six of the seven fields left
// it holding whatever was on the stack, and nnz_total picks the worker count, the chunk width and
// the multirow threshold -- so the kernel did the RIGHT ARITHMETIC at a nonsense worker count. Every
// correctness check passed, including bit-identity against the unsplit kernel, and only the clock
// complained: the ablation arm built that way read 0.28 of the kernel it was the baseline for, and
// on one shape 0.157. Initializing the field would have made the bug deterministic rather than
// absent, so the field is gone instead. n_row_units IS the row count -- that is what it means -- so
// the kernel reads A1_pos[n_row_units] and there is nothing left to forget to pass.
struct ScorchSplitPlan {
  long n_row_units = 0;       // units below this index are rows; at or above, entries of the arrays below
  long seg = 0;               // segment width in nonzeros: how much of a wide row one unit covers
  long wide_deg = 0;          // a row is split exactly when its degree EXCEEDS this; see scorch_spmm_wide_rows
  long slot_base = 0;         // extra unit x writes output row slot_base + x, a scratch row past the output
  const int* x_pos = nullptr; // later segments: first nonzero
  const int* x_end = nullptr; //                 one past the last nonzero
};

// The whole gate in one function, so the kernel and any harness ask the same code rather than two
// copies of the same rule that can drift apart. Returns the segment width the row-split partition
// would use, or 0 for "leave the rows whole". A harness that restated these four screens instead of
// calling this reported a firing set that put two firing matrices in its inert group and reversed
// the sign of its own conclusion.
template <typename Pos = int>
inline long scorch_spmm_split_seg(const Pos* A1_pos, long rows, long k, long elem_size) {
  long min_imb = SCORCH_SPMM_SPLIT_MIN_IMBALANCE;
  long min_nnz = SCORCH_SPMM_SPLIT_MIN_NNZ;
  long refn    = SCORCH_SPMM_SPLIT_REFN;
  long min_deg = SCORCH_SPMM_SPLIT_MIN_DEGREE;
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_SPMM_SPLIT_MIN_IMBALANCE");
    if (e && *e) { long v = std::atol(e); if (v >= 0) min_imb = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_SPLIT_MIN_NNZ");
    if (e && *e) { long v = std::atol(e); if (v >= 0) min_nnz = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_SPLIT_REFN");
    if (e && *e) { long v = std::atol(e); if (v > 1) refn = v; } }
  { const char* e = std::getenv("SCORCH_SPMM_SPLIT_MIN_DEGREE");
    if (e && *e) { long v = std::atol(e); if (v >= 0) min_deg = v; } }
#endif
  if (min_imb <= 0 || rows <= 1 || !A1_pos) return 0;
  const long nnz = (long)A1_pos[rows];
  // Integer screens first, cheapest first: the mean-degree floor is a multiply and a compare, the
  // imbalance probe is refn binary searches.
  if (nnz < min_nnz) return 0;
  if (nnz < min_deg * rows) return 0;
  if ((long)scorch_spmm_row_imbalance(A1_pos, rows, refn) < min_imb) return 0;
  return scorch_spmm_seg_width(nnz, k, elem_size);
}

// The rows of A a whole-row partition cannot balance, which the drop-in SpMM computes in segments.
//
// Every partition mode hands out whole rows, so a row holding more of the nonzeros than a worker's
// fair share sets the call's time by itself: the worker that claims it is still on it after the
// rest of the team has finished. 47 SuiteSparse matrices of at least 150K nonzeros have a row
// holding more than 2/64 of them -- degme's widest row has 624079 of its 8.1M nonzeros, 7.7%,
// against a fair share of 4.2% on 24 workers. Three of them (ins2, rajat30, ASIC_100k) read
// 0.88-0.97 of MKL cold at widths 1-2 on an AMD EPYC 9334 with every row whole.
//
// A row is wide when its degree exceeds nnz/SCORCH_SPMM_SPLIT_REFN: a fixed reference width and
// not the pool, so which rows are segmented, and so how their sums associate, depends on the
// matrix alone and never on the thread count. scorch_spmm_wide_rows finds them with the cut
// search the imbalance probe does, without a pass over the rows; this runs it once per matrix,
// for whoever keeps the matrix across calls (SpmmCsrPlan). Per call it was the whole cost of the
// earlier, redirected split on the matrices it declined: 0.95 of the unsplit kernel back to back
// and 0.83-0.95 cold, on 20 matrices of 150K-1M nonzeros with no wide row.
struct ScorchWideRows {
  const int* rows = nullptr;       // ascending
  int n = 0;
  // The segments, cut for one free dimension and element size: segment s is nonzeros
  // [seg_pos[2s], seg_pos[2s+1]) of wide row seg_row[s], and wide row j owns segments
  // [seg_first[j], seg_first[j+1]).
  const int* seg_pos = nullptr;
  const int* seg_row = nullptr;
  const int* seg_first = nullptr;
  int nseg = 0;
  long width = 0;                  // the free dimension the segments were cut for
  long elem = 0;                   // and the element size
  long stride = 0;                 // elements between segment rows in the scratch: whole lines
  // 64-byte aligned, owned by the caller and used by one call at a time: a line holding the
  // segment counter, scorch_wide_left_bytes(n) of per-row counts of segments still to finish, then
  // nseg rows of `stride` elements.
  char* scratch = nullptr;
};

// A call whose values are another array's, permuted: before the product, A's values are filled
// with src[perm[q]] for every nonzero q, on the team that then computes it (spmm_csr_v2_core's
// GATHER instance). That is a CSR transpose's values, perm from csr_transpose, which autograd.py
// reads afresh on every call. The wide rows are the call's as usual; nseg 0 when it has none.
template <typename T>
struct ScorchGatherCall : ScorchWideRows {
  const T* src = nullptr;
  const int64_t* perm = nullptr;
};

// A call that writes its rows into the caller's buffer instead of a new output (spmm_csr_v2_core's
// INTO instance): one row panel of a product whose nonzeros exceed int32 offsets, each panel
// writing its own rows of the product's one output (native_abi.h, abi_csr_row_panels). Without
// it each panel made an output of its own that was then copied into place, which cost 1.10x on a
// 4M-row matrix of degree 25 at k=64 and 1.48x at degree 4 on the M5. No wide rows (nseg 0).
template <typename T>
struct ScorchPanelCall : ScorchWideRows {
  T* out = nullptr;
};

template <typename W>
struct scorch_is_gather_call : std::false_type {};
template <typename T>
struct scorch_is_gather_call<ScorchGatherCall<T>> : std::true_type {};
template <typename W>
struct scorch_is_panel_call : std::false_type {};
template <typename T>
struct scorch_is_panel_call<ScorchPanelCall<T>> : std::true_type {};

// A panel call's destination; nothing for any other call (never reached: see spmm_csr_v2_core).
template <typename T, typename W>
inline T* scorch_panel_out(const W* w) {
  if constexpr (scorch_is_panel_call<W>::value) return w->out;
  else return nullptr;
}

// Bytes of the per-wide-row counts, rounded up to whole lines so the segment rows start on one.
inline long scorch_wide_left_bytes(long n) { return ((n * (long)sizeof(int) + 63) / 64) * 64; }

// Before a call that computes wide rows in segments: the shared segment counter to zero and each
// wide row's count of segments still to finish to its total. Out of line, so the launching thread's
// frame -- which the team reads -- holds none of it.
__attribute__((noinline)) inline void scorch_spmm_wide_reset(const ScorchWideRows* w) {
  std::atomic<int>* claim = reinterpret_cast<std::atomic<int>*>(w->scratch);
  std::atomic<int>* left = reinterpret_cast<std::atomic<int>*>(w->scratch + 64);
  claim->store(0, std::memory_order_relaxed);
  for (int j = 0; j < w->n; ++j)
    left[j].store(w->seg_first[j + 1] - w->seg_first[j], std::memory_order_relaxed);
}

// The rows of A over nnz/SCORCH_SPMM_SPLIT_REFN, ascending; empty below SCORCH_SPMM_SPLIT_MIN_NNZ.
inline std::vector<int> scorch_spmm_find_wide_rows(const int* A1_pos, long rows) {
  std::vector<int> out;
  if (!A1_pos || rows <= 1) return out;
  const long nnz = (long)A1_pos[rows];
  if (nnz < SCORCH_SPMM_SPLIT_MIN_NNZ) return out;
  const long refn = SCORCH_SPMM_SPLIT_REFN;
  int found[SCORCH_SPMM_SPLIT_REFN_MAX];
  const long n = scorch_spmm_wide_rows(A1_pos, rows, refn, nnz / refn, found,
                                       (long)SCORCH_SPMM_SPLIT_REFN_MAX);
  if (n > 0) out.assign(found, found + n);
  return out;
}

// Cuts the wide rows into segments for one free dimension and element size, and sizes the
// scratch. scorch_spmm_seg_width picks the segment length from the matrix and the width alone, so
// the cut -- and with it the order each wide row is summed in -- never depends on the thread count.
struct ScorchWideLayout {
  std::vector<int> rows, seg_pos, seg_row, seg_first;
  long width = 0, elem = 0, stride = 0;
  // Never a pointer into this: the plan holding the layout is returned by value, and a copy
  // would keep pointing at the original's buffer. view() takes every address afresh.
  std::vector<char> buf;

  void build(const int* A1_pos, long nrows, long free_dim, long elem_size) {
    rows = scorch_spmm_find_wide_rows(A1_pos, nrows);
    seg_pos.clear(); seg_row.clear(); seg_first.clear(); buf.clear();
    width = free_dim; elem = elem_size;
    if (rows.empty() || free_dim <= 0 || elem_size <= 0) return;
    const long nnz = (long)A1_pos[nrows];
    const long seg = scorch_spmm_seg_width(nnz, free_dim, elem_size);
    for (size_t j = 0; j < rows.size(); ++j) {
      seg_first.push_back((int)seg_row.size());
      const long q1 = (long)A1_pos[rows[j] + 1];
      for (long q = (long)A1_pos[rows[j]]; q < q1; q += seg) {
        seg_pos.push_back((int)q);
        seg_pos.push_back((int)std::min(q + seg, q1));
        seg_row.push_back((int)j);
      }
    }
    seg_first.push_back((int)seg_row.size());
    // A segment row per line at least: two workers writing one line would share it.
    stride = ((free_dim * elem_size + 63) / 64) * 64 / elem_size;
    const long bytes = 64 + scorch_wide_left_bytes((long)rows.size()) +
                       (long)seg_row.size() * stride * elem_size;
    buf.assign((size_t)bytes + 64, 0);
  }

  // False when there is nothing to segment.
  bool view(ScorchWideRows* out) {
    if (seg_row.empty() || buf.empty()) return false;
    out->rows = rows.data(); out->n = (int)rows.size();
    out->seg_pos = seg_pos.data(); out->seg_row = seg_row.data(); out->seg_first = seg_first.data();
    out->nseg = (int)seg_row.size();
    out->width = width; out->elem = elem; out->stride = stride;
    out->scratch = reinterpret_cast<char*>(((uintptr_t)buf.data() + 63) & ~(uintptr_t)63);
    return true;
  }
};

// The row-handout mode the SpMM will actually run in, for one call's shape.
//
// This is the whole rule, in one place, because the alternative is a harness that
// restates it: the offline threshold sweep for the work gate below scored a 3.7% gain
// on the ARM tail corpus against the 1.35% the machine measured, and the gap was
// entirely cells the solo gate had already put in mode 0 -- where every arm runs the
// same code and the sweep was fitting the difference between two noise draws. A rule
// that can only be read by running the kernel is a rule whose firing set gets guessed.
//
// Exported to Python from the instrumented build (see ops.cpp) so a harness asks for
// the decision instead of reproducing it.
//
// nthreads is the resolved worker count (scorch_spmm_nthreads); nthreads_override is
// what the caller passed, which is what the pool ceiling reads. elem_size is
// sizeof(scalar_t).
inline int scorch_spmm_partition_mode(long rows, long nnz, long k, long out_cols,
                                     long elem_size, int nthreads,
                                     int nthreads_override) {
  int partition_mode = SCORCH_SPMM_PARTITION_DEFAULT;
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_SPMM_PARTITION");
    if (e && *e) { long v = std::atol(e);
      if (v >= 0 && v <= 3) partition_mode = (int)v; } }
#endif
  // OUTPUT-SIZE GATE. The partition buys A's inter-call L2 residency and pays for it
  // in the output store stream: with one global counter the workers all drain from a
  // moving frontier, so at any instant their writes are close together in physical
  // address space; with home ranges they write to as many regions as there are
  // workers, tens of megabytes apart, and the memory controller sees that many open
  // DRAM rows instead of a near-sequential stream.
  //
  // Measured over 2376 cells of the main and large-A corpora, back-stealing against
  // the shipped counter, by output bytes -- and the thread count is identical on
  // every one of the harmed cells, so this is not the policy:
  //
  //   output       float32            float64
  //   < 1 MB       1.239             1.220
  //   1-4 MB       1.433             1.305
  //   4-16 MB      1.258             1.217
  //   16-64 MB     1.109             1.030
  //   64-256 MB    1.029             1.022
  //   >= 256 MB    0.988             0.944   (26.9% of float64 cells below 0.95)
  //
  // Monotone decay, negative at the top. The A-bytes-per-output-byte ratio shows no
  // trend at all across the same cells (1.13 to 1.33 in every band), so the scale
  // that matters is absolute output size, not the balance between the two streams.
  //
  // Expressed as a multiple of the last-level cache rather than as a byte count: the
  // decay begins where the output stops being cache-resident, and a fixed byte
  // threshold would mean something different on every machine. Four times the LLC is
  // 144 MB on a 36 MB L3, which is where the measured sign change is.
  if (partition_mode != 0) {          // nothing to gate when the partition is off
    // A single worker cannot benefit from any of this: there is no second core to keep
    // A resident for and nothing to steal from. What it can still pay is the difference
    // between walking a home range and claiming chunks from the counter, once per row --
    // which is why the matrices that show it are the ones with the most rows per nonzero.
    // On the M5, twenty of the forty-four cells where back-stealing is more than 10%
    // slower than the counter are as-735, 7716 rows of mean degree 1, whose work
    // (7716 * 16 = 123456) is under SCORCH_GRAIN_SPMM and so resolves to exactly one
    // worker. Provably inert for two workers or more.
    bool partition_solo_off = SCORCH_SPMM_PARTITION_SOLO_OFF != 0;
#ifdef SCORCH_TUNE_HOOKS
    { const char* e = std::getenv("SCORCH_SPMM_PARTITION_SOLO_OFF");
      if (e && *e) partition_solo_off = std::atol(e) != 0; }
#endif
    if (partition_solo_off && nthreads <= 1) partition_mode = 0;
  }
  if (partition_mode != 0) {
    // Below a couple of grains of work the partition's bookkeeping is not amortised, and
    // this is where its only measured regression lives. The ARM ladder is what says so.
    // Over 1650 cells the cells where the partition is more than 10% behind the shared
    // counter have a kernel-time distribution of 19 / 27 / 28 / 30 microseconds at min /
    // q1 / median / q3, against 16 / 31 / 62 / 110 for the cells where it wins -- the
    // regression is a SHORT-KERNEL phenomenon, not a shape.
    //
    // A's size was the first candidate and the ladder refuted it: even at a divisor that
    // only fires below about 260 KB of A, a gate on A's bytes gave back 5% of the wins,
    // because home ranges help small matrices too (contiguous ranges narrow each worker's
    // B column band, and workers stop contending on one counter line). Searching every
    // feature the grid carries, in both directions, the cleanest single separator is
    // nnz*max(k,16) -- the same work proxy the thread policy already uses -- at 3.15e5 on
    // float32 and 3.43e5 on float64, which catches 74% and 77% of the regressed cells
    // against 14.5% and 13.7% of the winning ones. Both thresholds are about two
    // SCORCH_GRAIN_SPMM, so that is how this is spelled: in grains, not in a constant.
    long mingrains = SCORCH_SPMM_PARTITION_MINGRAINS;
    long gate_maxthreads = SCORCH_SPMM_PARTITION_GATE_MAXTHREADS;
#ifdef SCORCH_TUNE_HOOKS
    { const char* e = std::getenv("SCORCH_SPMM_PARTITION_MINGRAINS");
      if (e && *e) { long v = std::atol(e); if (v >= 0) mingrains = v; } }
    { const char* e = std::getenv("SCORCH_SPMM_PARTITION_GATE_MAXTHREADS");
      if (e && *e) { long v = std::atol(e); if (v >= 0) gate_maxthreads = v; } }
#endif
    // The gate only applies where the pool is small enough that the shared counter's
    // contention is not what binds -- see the constant's comment. Above the ceiling this
    // whole block is unreachable, which is how the x86 reading is preserved. Deliberately
    // the caller's POOL and not the resolved worker count: the resolved count is raised per
    // shape and capped by omp_get_num_procs(), so on an 18-processor host it straddles a
    // ceiling of 16 and the gate then fires on some shapes and not others -- which is what
    // the ARM grid caught.
    if (gate_maxthreads > 0) {
      const long pool = nthreads_override > 0 ? (long)nthreads_override
                                              : (long)omp_get_max_threads();
      if (pool > gate_maxthreads) mingrains = 0;
    }
    if (mingrains > 0) {
      const long work_proxy = nnz * (long)(k > 16 ? k : 16);
      if (work_proxy < mingrains * SCORCH_GRAIN_SPMM) partition_mode = 0;
    }
  }
  if (partition_mode != 0) {
    long partition_maxout = SCORCH_SPMM_PARTITION_MAXOUT_LLC * scorch_llc_bytes();
#ifdef SCORCH_TUNE_HOOKS
    { const char* e = std::getenv("SCORCH_SPMM_PARTITION_MAXOUT_MB");
      if (e && *e) { long v = std::atol(e);
        partition_maxout = v > 0 ? v * 1024L * 1024L : 0L; } }   // 0 = no gate
#endif
    if (partition_maxout > 0 &&
        (long)rows * (long)out_cols * elem_size >= partition_maxout)
      partition_mode = 0;
  }
  return partition_mode;
}


// Adaptive schedule chunk: ~SCORCH_CHUNKS_PER_THREAD dynamic chunks per worker.
inline int scorch_chunk(long rows, long work, long grain_default = SCORCH_GRAIN_DEFAULT) {
  int nt = scorch_nthreads(work, rows, grain_default);
#ifdef SCORCH_TUNE_HOOKS
  { const char* e = std::getenv("SCORCH_TUNE_CHUNK");
    if (e && *e) { long fc = std::atol(e); if (fc > 0) return (int)fc; } }
#endif
  long c = rows / (nt * SCORCH_CHUNKS_PER_THREAD);
  if (c < SCORCH_CHUNK_MIN) c = SCORCH_CHUNK_MIN;
  if (c > SCORCH_CHUNK_MAX) c = SCORCH_CHUNK_MAX;
  return (int)c;
}


// ---------------------------------------------------------------------------------------------
// Escape-hatch flags: read ONCE PER PROCESS in a release build, per call in a hooks build.
//
// std::getenv is a linear scan of `environ` comparing names, so its cost is a property of the
// CALLER's environment rather than of this library. Measured on the M5 (2026-08-29, 2M reps):
// 50 ns at 77 variables, 138 ns at 117, 258 ns at 177, 480 ns at 277 -- about 1.75 ns per
// variable, and the same whether the variable is present or absent, since an absent name costs
// the full scan and that is what every real user pays. The shipped SpMM read one such variable
// on EVERY call, which is 0.3-3% of a 15 microsecond call depending on whose shell launched it.
//
// The second reason is worse than the first. An A/B arm that SETS more environment variables
// lengthens the scan for every arm in the process, which is why an extra variable measured ~1.1%
// on x86 on sub-30-microsecond kernels -- an effect large enough to have overturned three
// verdicts, currently worked around by padding every arm's environment to the same length. That
// padding treats the symptom; caching the read removes the cause.
//
// A HOOKS build keeps reading per call, deliberately. Hooks harnesses interleave arms inside one
// process and flip these variables between them, and a cached read would quietly make two arms
// the same configuration -- a comparison that cannot fail, which is the single most expensive
// mistake available here. Release-build harnesses that need the same thing must say so out loud
// through the setters below, which is an improvement on writing to the environment and hoping:
// a setter that is missing from the .so is an AttributeError, while an environment write that is
// no longer read is silent.
//
// Only the two flags that survive into a release object are here. `strings` on the shipped .so
// finds SCORCH_SPMM_ATPARALLEL and SCORCH_NEON_REGTILE and does NOT find SCORCH_TILEIJK_SCALAR,
// SCORCH_TUNE_CHUNK or any SCORCH_NARROWK_* name: those are inside the hooks guard, their reads
// are already compiled out of what ships, and caching them would be dead code that also broke
// the hooks harnesses that flip them between interleaved arms.
//
// The overrides live in one library, so that a setter and every reader see one value:
// scorch_kernels, where the SpMM reads them. scorch_ops reads and sets them through the
// library's table (kernel_library.cpp in scorch_ops).
#if defined(SCORCH_ABI_WATCH_OWNER)
namespace scorch_flags {
int atparallel();
int neon_regtile();
// -1 clears the override; 0 and 1 set it.
void set_atparallel(int value);
void set_neon_regtile(int value);
}  // namespace scorch_flags
#else
namespace scorch_flags {

// -1 = nothing has asked for an override.
inline int& atparallel_slot()     { static int v = -1; return v; }
inline int& neon_regtile_slot()   { static int v = -1; return v; }

// -1 when the variable is unset or empty, so a caller can tell "not asked" from "asked for 0".
inline int env_tristate(const char* name) {
  const char* e = std::getenv(name);
  if (!e || !*e) return -1;
  return std::atol(e) != 0 ? 1 : 0;
}

#ifdef SCORCH_TUNE_HOOKS
#  define SCORCH_FLAG_BODY(NAME, SLOT)                     \
     (void)SLOT();                                         \
     return env_tristate(NAME);
#else
#  define SCORCH_FLAG_BODY(NAME, SLOT)                     \
     { const int ovr = SLOT(); if (ovr >= 0) return ovr; }  \
     static const int cached = env_tristate(NAME);          \
     return cached;
#endif

inline int atparallel()     { SCORCH_FLAG_BODY("SCORCH_SPMM_ATPARALLEL",  atparallel_slot) }
inline int neon_regtile()   { SCORCH_FLAG_BODY("SCORCH_NEON_REGTILE",     neon_regtile_slot) }

#undef SCORCH_FLAG_BODY

}  // namespace scorch_flags
#endif  // SCORCH_ABI_WATCH_OWNER

// --- How a drop-in op launches its workers ---------------------------------------------------
//
// The two decisions spmm_csr_v2_core launches by, stated once so that every kernel running in the
// same pipeline as the drop-in SpMM -- the SDDMM of its gradient (sparse_grad.h) is the other --
// launches by the same rule. A second kernel launching its own way is not merely slower in
// isolation: under libgomp a parallel region of a different width than torch's pool releases or
// re-creates pool threads, 300 us per alternation on an AMD EPYC 9334 (see the launch in
// spmm_csr_v2_core for the measurements behind both rules).

// Whether a multi-worker call will run on torch's full-width team (scorch_spmm_nthreads'
// `full_team`): under libgomp, exactly when the caller asked for it or the process-wide flag
// forces it. The runtime is the one the process loaded (scorch_omp_is_libgomp).
inline bool scorch_spmm_full_team(bool atparallel) {
#if SCORCH_SPMM_FULL_TEAM_ROWS != 0
  const int forced = scorch_flags::atparallel();
  return scorch_omp_is_libgomp() && (forced >= 0 ? forced != 0 : atparallel);
#else
  (void)atparallel;
  return false;
#endif
}

// Whether a call runs its `nthreads` workers on torch's intra-op pool (at::parallel_for) rather
// than a private OpenMP team. SCORCH_SPMM_ATPARALLEL forces the choice for A/B (1/0).
inline bool scorch_spmm_on_torch_pool(bool atparallel, int nthreads_override, int nthreads,
                                      long work_nnz, long rows) {
  bool on_pool = scorch_omp_is_libgomp()
      ? atparallel && nthreads_override > 0 && nthreads > 1
      : atparallel && nthreads_override > 0
            && work_nnz >= SCORCH_GRAIN_SPMM
            && rows >= (long)nthreads_override * SCORCH_ROWS_PER_THREAD;
  const int forced = scorch_flags::atparallel();     // cached per process
  if (forced >= 0) on_pool = (forced != 0);
  return on_pool;
}

// The fewest elements of streaming work -- a copy, a transpose, a gather -- for which waking
// torch's whole intra-op team to split it is sure to pay: the M5's wake (~19 us at six threads)
// at the fastest serial rate either host measured, 0.048 ns per element for a one-column copy.
// Work costlier per element than a copy repays the wake sooner. The sweep behind it is at its
// first user, scorch_transpose_2d_float.
constexpr int64_t SCORCH_POOL_SPLIT_MIN_ELEMS = 393216;

#endif  // SCORCH_POLICY_H
