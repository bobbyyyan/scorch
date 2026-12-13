#pragma once

// A buffer a thread keeps across calls for one temporary of a product.
//
// A product that needs a temporary as large as its operand -- blocked_ops.cpp's X @ A packs
// X^T before it multiplies -- used to take it from the C heap and free it before returning.
// Under glibc, the freed temporary and the result the caller frees next can merge at the top
// of the heap into more than glibc's trim threshold (twice the largest block it has mapped and
// freed: 32 MiB after a 16 MiB one), and glibc then returns that memory to the system, so the
// next call faults it all in again. An X @ A with a 512 x 4096 float64 X and a BSR matrix of
// 16 x 16 blocks, 1% stored, ran at 5.7 ms instead of 1.5 ms, with about 21,600 page faults a
// call instead of 600, in 6 of 16 processes, depending on what each had allocated before (Intel
// i9-14900K, glibc 2.35); with glibc's thresholds fixed (MALLOC_MMAP_THRESHOLD_ and
// MALLOC_TRIM_THRESHOLD_), no process did. With the temporary in a buffer the thread keeps, a
// call leaves only its result to the C heap.
//
// The buffer is mapped for it, outside the C heap, so it changes nothing about where the heap
// places other blocks. It grows to the largest size asked of it, up to kLargest, and is kept
// until the thread exits. A larger request gets null and the caller allocates as before:
// kLargest is 32 MiB, the largest block glibc's malloc serves from its heap once it has raised
// its mmap threshold (DEFAULT_MMAP_THRESHOLD_MAX on 64-bit hosts), so a larger temporary is
// mapped and unmapped on every call whoever allocates it, and keeping it would hold that much
// memory per thread for the rest of the process.
//
// Under AddressSanitizer, and on Windows, the buffer comes from operator new instead, as the
// records of record_memory.h do.

#if defined(__SANITIZE_ADDRESS__) || defined(_WIN32)
#define SCORCH_KEPT_BUFFER_FROM_NEW 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SCORCH_KEPT_BUFFER_FROM_NEW 1
#endif
#endif

#ifndef SCORCH_KEPT_BUFFER_FROM_NEW
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cstddef>
#include <new>

namespace scorch_native {

class KeptBuffer {
 public:
  static constexpr size_t kLargest = size_t(32) << 20;
  static constexpr size_t kAlignment = 64;

  KeptBuffer() = default;
  KeptBuffer(const KeptBuffer&) = delete;
  KeptBuffer& operator=(const KeptBuffer&) = delete;
  ~KeptBuffer() { release(); }

  // At least `bytes` bytes, aligned to kAlignment, for the caller to use until it next calls
  // get on this buffer; null when bytes is more than kLargest or the memory cannot be had.
  void* get(size_t bytes) {
    if (bytes > kLargest) return nullptr;
    if (data_ != nullptr && bytes <= capacity_) return data_;
    release();
    const size_t size = rounded(bytes == 0 ? 1 : bytes);
#ifdef SCORCH_KEPT_BUFFER_FROM_NEW
    data_ = ::operator new(size, std::align_val_t(kAlignment), std::nothrow);
#else
    void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    data_ = p == MAP_FAILED ? nullptr : p;
#endif
    capacity_ = data_ == nullptr ? 0 : size;
    return data_;
  }

  // The bytes this buffer holds now.
  size_t capacity() const { return capacity_; }

 private:
  static size_t rounded(size_t bytes) {
#ifdef SCORCH_KEPT_BUFFER_FROM_NEW
    const size_t unit = kAlignment;
#else
    const long page = sysconf(_SC_PAGESIZE);
    const size_t unit = page > 0 ? (size_t)page : size_t(4096);
#endif
    return (bytes + unit - 1) / unit * unit;
  }

  void release() {
    if (data_ == nullptr) return;
#ifdef SCORCH_KEPT_BUFFER_FROM_NEW
    ::operator delete(data_, std::align_val_t(kAlignment));
#else
    munmap(data_, capacity_);
#endif
    data_ = nullptr;
    capacity_ = 0;
  }

  void* data_ = nullptr;
  size_t capacity_ = 0;
};

}  // namespace scorch_native
