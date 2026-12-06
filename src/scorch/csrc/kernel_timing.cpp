// kernel_timing.cpp: the functions scorch.timing (src/scorch/_core/kernel_timing.py) opens
// and closes a timing context with, over the thread state of kernel_timing.h; the
// flag that lets kernel entries ask PyTorch for a profiler event (kernel_profiling.h); and
// the capsule that gives Scorch's other extension modules both (kernel_timing_api.h).
#include "kernel_timing.h"

#include <pybind11/pybind11.h>

#include "kernel_profiling.h"
#include "kernel_timing_api.h"

#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;

namespace {

void shared_scope_open(void* storage, int kind, const char* name, const char* path) noexcept {
  new (storage) scorch_timing::Scope(static_cast<scorch_timing::Kind>(kind), name, path);
}

void shared_scope_close(void* storage) noexcept {
  static_cast<scorch_timing::Scope*>(storage)->~Scope();
}

const scorch_timing::TimingApi shared_timing_api{
    scorch_timing::kTimingApiVersion,
    static_cast<uint32_t>(sizeof(scorch_timing::Scope)),
    static_cast<uint32_t>(alignof(scorch_timing::Scope)),
    &scorch_timing::open_contexts,
    &scorch_timing::profiler_running,
    &shared_scope_open,
    &shared_scope_close,
};

}  // namespace

namespace scorch {

void bind_kernel_timing(py::module_& m) {
  using scorch_timing::Kind;
  using scorch_timing::thread_state;

  m.def(
      "timing_enter",
      []() {
        scorch_timing::ThreadState& state = thread_state();
        ++state.open;
        scorch_timing::open_contexts.fetch_add(1, std::memory_order_relaxed);
        return state.records.size();
      },
      "Open a timing context on this thread; returns the index its records start at");
  m.def(
      "timing_exit",
      [](std::size_t start) {
        scorch_timing::ThreadState& state = thread_state();
        if (state.open == 0) {
          throw std::logic_error("timing_exit: no timing context is open on this thread");
        }
        // The context closes whether or not its records can be handed over.
        --state.open;
        scorch_timing::open_contexts.fetch_sub(1, std::memory_order_relaxed);
        auto release = [&state] {
          if (state.open == 0) {
            // The outermost context has its records: nothing is kept between contexts.
            std::vector<scorch_timing::Record>().swap(state.records);
            state.candidate = false;
          }
        };
        py::list records;
        try {
          for (std::size_t i = start; i < state.records.size(); ++i) {
            const scorch_timing::Record& r = state.records[i];
            records.append(py::make_tuple(static_cast<int>(r.kind), r.name,
                                          r.path.empty() ? py::object(py::none())
                                                         : py::object(py::str(r.path)),
                                          r.nanoseconds, r.candidate));
          }
        } catch (...) {
          release();
          throw;
        }
        release();
        return records;
      },
      "Close this thread's innermost timing context; returns its records as "
      "(kind, name, path, nanoseconds, candidate) tuples",
      py::arg("start"));
  m.def(
      "timing_record",
      [](int kind, std::string name, int64_t nanoseconds) {
        scorch_timing::ThreadState& state = thread_state();
        if (state.open == 0 || state.scopes != 0) return;
        if (kind != static_cast<int>(Kind::Torch)) {
          throw std::invalid_argument("timing_record: only torch's products are timed in Python");
        }
        scorch_timing::append(state, Kind::Torch, std::move(name), std::string(), nanoseconds);
      },
      "Record a product Scorch handed to PyTorch, timed in Python, when a context is open here",
      py::arg("kind"), py::arg("name"), py::arg("nanoseconds"));
  m.def(
      "timing_set_candidate",
      [](bool candidate) {
        scorch_timing::ThreadState& state = thread_state();
        const bool previous = state.candidate;
        state.candidate = candidate;
        return previous;
      },
      "Mark the records that follow as the tiling selector's candidate runs (or not); returns "
      "the previous mark",
      py::arg("candidate"));
  m.def(
      "timing_open", []() { return thread_state().open; },
      "The timing contexts open on this thread");
  m.def(
      "profiler_running_set",
      [](bool running) {
        return scorch_timing::profiler_running.exchange(running, std::memory_order_relaxed);
      },
      "Set whether a PyTorch profiler may be recording (kernel entries ask PyTorch for an event "
      "only while it is set); returns the previous value",
      py::arg("running"));
  m.def(
      "profiler_running",
      []() { return scorch_timing::profiler_running.load(std::memory_order_relaxed); },
      "Whether kernel entries ask PyTorch for a profiler event");
  m.attr("timing_api") = py::capsule(&shared_timing_api, scorch_timing::kTimingApiCapsule);
}

}  // namespace scorch
