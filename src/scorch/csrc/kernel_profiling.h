// kernel_profiling.h: the scope a kernel entry puts around its kernel function. It is the
// timing scope of kernel_timing.h and, while PyTorch's profiler records, an event named
// "scorch::<kernel>" in the profiler's trace (a RecordFunction of scope USER_SCOPE, as
// torch.profiler.record_function makes).
//
// Asking PyTorch whether a RecordFunction would be recorded (at::getStepCallbacksUnlessEmpty)
// reads libtorch's thread-local callback state, which costs about 240 instructions a call on
// glibc 2.31, most of them in glibc's lookup of another library's thread-local storage. So an
// entry asks only while `profiler_running` is set. scorch.timing's module keeps it equal to
// torch.autograd.profiler._is_profiler_enabled, the flag torch.profiler and
// torch.autograd.profiler set when they start and clear when they stop, and that PyTorch's own
// compiled code reads for the same purpose. With no profiler running, the event costs one
// relaxed load of that flag. It starts set, so code that loads scorch_ops without Scorch's
// Python package asks PyTorch at every call. A profiler started without that flag (from C++, or
// by a tool that registers RecordFunction callbacks itself) sees no Scorch events.
//
// The event opens before the timing scope reads its clock and closes after it, so the profiler's
// own callbacks are never part of a scorch.timing() record.
//
// This header includes PyTorch's; kernel_timing.h does not, so code built without PyTorch can
// still use the timing scope alone.
#pragma once

#include <ATen/record_function.h>
#include <c10/macros/Macros.h>

#include <atomic>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "kernel_timing.h"

namespace scorch_timing {

// Whether a PyTorch profiler may be recording in this process; see the top of this file.
inline std::atomic<bool> profiler_running{true};

class ProfilerEvent {
 public:
  ProfilerEvent(const char* name, const char* path) {
    if (C10_UNLIKELY(profiler_running.load(std::memory_order_relaxed))) begin(name, path);
  }
  // Gated by `running` instead: another extension module passes scorch_ops's flag
  // (kernel_timing_api.h), since its own copy of profiler_running is never set.
  ProfilerEvent(const std::atomic<bool>& running, const char* name, const char* path) {
    if (C10_UNLIKELY(running.load(std::memory_order_relaxed))) begin(name, path);
  }
  ProfilerEvent(const ProfilerEvent&) = delete;
  ProfilerEvent& operator=(const ProfilerEvent&) = delete;

 private:
  struct Active {
    explicit Active(at::StepCallbacks&& callbacks) : event(std::move(callbacks)) {}
    std::string label;      // declared first, destroyed last: the event refers to it
    at::RecordFunction event;
  };

  // "scorch::<name>"; a generated kernel's, whose function is always named evaluate, is
  // "scorch::<library stem>::<name>", the stem naming the kernel.
  C10_NOINLINE void begin(const char* name, const char* path) {
    auto callbacks = at::getStepCallbacksUnlessEmpty(at::RecordScope::USER_SCOPE);
    if (!callbacks.has_value()) return;
    Active& active = active_.emplace(std::move(*callbacks));
    active.label = "scorch::";
    if (path != nullptr && *path != '\0') {
      std::string_view file(path);
      const auto slash = file.find_last_of('/');
      if (slash != std::string_view::npos) file.remove_prefix(slash + 1);
      const auto dot = file.find('.');
      active.label.append(file.substr(0, dot));
      active.label.append("::");
    }
    active.label.append(name != nullptr ? name : "");
    active.event.before(std::string_view(active.label));
  }

  std::optional<Active> active_;  // engaged only while an event is open
};

class KernelScope {
 public:
  // `name` and `path` must outlive the scope, as for Scope.
  KernelScope(Kind kind, const char* name, const char* path = nullptr)
      : event_(name, path), timing_(kind, name, path) {}
  KernelScope(const KernelScope&) = delete;
  KernelScope& operator=(const KernelScope&) = delete;

  // As Scope::discard: no timing record. The profiler event, if any, still closes.
  void discard() noexcept { timing_.discard(); }

 private:
  ProfilerEvent event_;  // constructed first and destroyed last: it encloses the timed interval
  Scope timing_;
};

}  // namespace scorch_timing
