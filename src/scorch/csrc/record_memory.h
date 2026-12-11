#pragma once

// Memory for the records Scorch keeps about the operands it has been given.
//
// Three tables recognise an operand when it comes back: the registry of torch CSR structures
// (torch_structures.h), the write witnesses and the validation memo (native_abi.h). Each adds a
// few small records for every new operand -- a hash-table node, a vector, a shared object --
// and keeps them while the operand's arrays live. Allocated from the C heap, those records are
// placed among the caller's own tensors, and under glibc that stops the heap from reusing a
// freed tensor's memory.
//
// The reason is glibc's posix_memalign, which torch's CPU allocator calls for every tensor: it
// asks the heap for the size plus the alignment plus 32 bytes and trims the excess (glibc 2.35,
// _int_memalign). A freed tensor's block is therefore too small, by 96 bytes at torch's 64-byte
// alignment, for the next tensor of the same size. It is reused only when a free neighbour
// merges into it, and a record allocated against it is not free. In a loop that multiplies a new
// torch CSR operand on every call, as a sparse autoencoder's decode does, every 3 MiB output came
// from memory the process had never touched, and the kernel faulted it in at 768 page faults a
// call, while the heap grew by 3 MiB a call (Intel i9-14900K, glibc 2.35). F.embedding_bag, which
// keeps nothing past a call, settled within ten calls into reusing two blocks in turn.
//
// So the records come from memory of their own: blocks cut from regions this file maps for
// them, never from the C heap. Small blocks (up to kLargest bytes) are cut from kRegion-byte
// regions in multiples of kGrain bytes, and a freed one goes onto the free list of its size; a
// larger block (a large table's bucket array) is mapped on its own and unmapped when freed. The
// regions are kept for the life of the process, as the C heap keeps its small blocks.
//
// Records about torch's own objects need one more thing: a weak reference to a tensor's storage
// keeps torch's storage object allocated, in the C heap, until the reference is released. Each
// table therefore releases the records of an operand the caller has dropped when it next adds an
// entry (AbiRecentEntries, native_abi.h), not only when it next sweeps.
//
// Under AddressSanitizer the records come from operator new instead, so that the sanitizer sees
// every access to them; so they do on Windows, where this file maps nothing.

#if defined(__SANITIZE_ADDRESS__) || defined(_WIN32)
#define SCORCH_RECORD_MEMORY_FROM_NEW 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SCORCH_RECORD_MEMORY_FROM_NEW 1
#endif
#endif

#ifndef SCORCH_RECORD_MEMORY_FROM_NEW
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace scorch_native {

class RecordMemory {
 public:
  static constexpr size_t kGrain = 16;            // every block is a multiple of this, and aligned to it
  static constexpr size_t kLargest = 1024;         // larger blocks are mapped one by one
  static constexpr size_t kRegion = 256 * 1024;    // what small blocks are cut from, mapped at a time

  void* allocate(size_t bytes) {
    if (bytes == 0) bytes = 1;
#ifdef SCORCH_RECORD_MEMORY_FROM_NEW
    in_use_.fetch_add(bytes, std::memory_order_relaxed);
    return ::operator new(bytes);
#else
    if (bytes > kLargest) {
      void* p = map(round_to_page(bytes));
      in_use_.fetch_add(bytes, std::memory_order_relaxed);
      return p;
    }
    const size_t size_class = (bytes + kGrain - 1) / kGrain;
    const size_t size = size_class * kGrain;
    void* p;
    {
      Guard guard(lock_);
      if (FreeBlock* block = free_[size_class]) {
        free_[size_class] = block->next;
        p = block;
      } else {
        if (static_cast<size_t>(end_ - next_) < size) {
          next_ = static_cast<char*>(map(kRegion));  // throws std::bad_alloc, releasing the lock
          end_ = next_ + kRegion;
        }
        p = next_;
        next_ += size;
      }
    }
    in_use_.fetch_add(bytes, std::memory_order_relaxed);
    return p;
#endif
  }

  // `bytes` is what was asked of allocate for `p`.
  void deallocate(void* p, size_t bytes) noexcept {
    if (p == nullptr) return;
    if (bytes == 0) bytes = 1;
    in_use_.fetch_sub(bytes, std::memory_order_relaxed);
#ifdef SCORCH_RECORD_MEMORY_FROM_NEW
    ::operator delete(p);
#else
    if (bytes > kLargest) {
      ::munmap(p, round_to_page(bytes));
      return;
    }
    const size_t size_class = (bytes + kGrain - 1) / kGrain;
    FreeBlock* block = static_cast<FreeBlock*>(p);
    Guard guard(lock_);
    block->next = free_[size_class];
    free_[size_class] = block;
#endif
  }

  // Bytes allocated and not yet freed, as asked. For tests.
  size_t in_use() const { return in_use_.load(std::memory_order_relaxed); }

 private:
  struct FreeBlock {
    FreeBlock* next;
  };

  // A lock held for a few instructions: a pop or a push, or a region's mapping.
  struct Guard {
    std::atomic<bool>& held;
    explicit Guard(std::atomic<bool>& lock) : held(lock) {
      while (held.exchange(true, std::memory_order_acquire)) {
        while (held.load(std::memory_order_relaxed)) std::this_thread::yield();
      }
    }
    ~Guard() { held.store(false, std::memory_order_release); }
  };

#ifndef SCORCH_RECORD_MEMORY_FROM_NEW
  static size_t round_to_page(size_t bytes) {
    static const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    return (bytes + page - 1) / page * page;
  }

  static void* map(size_t bytes) {
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    return p;
  }
#endif

  std::atomic<bool> lock_{false};
  FreeBlock* free_[kLargest / kGrain + 1] = {};
  char* next_ = nullptr;
  char* end_ = nullptr;
  std::atomic<size_t> in_use_{0};
};

// Never destroyed: the tables release their records into it as the process exits.
inline RecordMemory& record_memory() {
  static RecordMemory* memory = new RecordMemory();
  return *memory;
}

// The allocator of every container that holds records (see the top).
template <typename T>
struct RecordAllocator {
  using value_type = T;

  RecordAllocator() noexcept = default;
  template <typename U>
  RecordAllocator(const RecordAllocator<U>&) noexcept {}

  T* allocate(size_t n) {
    static_assert(alignof(T) <= RecordMemory::kGrain, "record blocks are aligned to kGrain only");
    if (n > static_cast<size_t>(-1) / sizeof(T)) throw std::bad_array_new_length();
    return static_cast<T*>(record_memory().allocate(n * sizeof(T)));
  }
  void deallocate(T* p, size_t n) noexcept { record_memory().deallocate(p, n * sizeof(T)); }
};

template <typename T, typename U>
inline bool operator==(const RecordAllocator<T>&, const RecordAllocator<U>&) noexcept {
  return true;
}
template <typename T, typename U>
inline bool operator!=(const RecordAllocator<T>&, const RecordAllocator<U>&) noexcept {
  return false;
}

template <typename T>
using RecordVector = std::vector<T, RecordAllocator<T>>;

template <typename K, typename V, typename Hash = std::hash<K>, typename Eq = std::equal_to<K>>
using RecordMap = std::unordered_map<K, V, Hash, Eq, RecordAllocator<std::pair<const K, V>>>;

template <typename T, typename... Args>
inline std::shared_ptr<T> record_make_shared(Args&&... args) {
  return std::allocate_shared<T>(RecordAllocator<T>(), std::forward<Args>(args)...);
}

// For tests.
inline size_t record_memory_in_use() { return record_memory().in_use(); }

}  // namespace scorch_native
