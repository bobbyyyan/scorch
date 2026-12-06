// Include guard, not #pragma once: the preamble expands this file into each kernel's
// main.cpp, where #pragma once draws a warning.
#ifndef SCORCH_KERNEL_SUPPORT_H
#define SCORCH_KERNEL_SUPPORT_H

// The helpers a generated kernel uses, without torch: a kernel's translation unit holds this
// file (through kernel_runtime.h) and no torch header, and scorch_ops holds it through
// header.h. Every refusal here ends in scorch_native::refuse(message), which the includer
// defines: scorch_ops (native_abi.h) throws it with TORCH_CHECK, a kernel
// (kernel_runtime.h) throws scorch_kernel::failure, which scorch_ops rethrows with
// TORCH_CHECK. Either way Python sees a RuntimeError with the same message.

#include <omp.h>

#if !defined(__FLT16_MANT_DIG__) && defined(__F16C__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sstream>
#include <string>

#if defined(__GNUC__) || defined(__clang__)
#define SCORCH_FORCE_INLINE inline __attribute__((always_inline))
#define SCORCH_RESTRICT __restrict__
#else
#define SCORCH_FORCE_INLINE inline
#define SCORCH_RESTRICT
#endif

#if defined(__GNUC__) || defined(__clang__)
// As C10_UNLIKELY, which these helpers used when they lived in header.h.
#define SCORCH_SUPPORT_UNLIKELY(expr) (__builtin_expect(static_cast<bool>(expr), 0))
#else
#define SCORCH_SUPPORT_UNLIKELY(expr) (expr)
#endif

namespace scorch_native {

// A view of `size()` contiguous elements of type T that it does not own: the part of C++20's
// std::span<T> (dynamic extent) that kernels and these helpers use. This file is compiled as
// C++17: torch's extension builder compiles scorch_ops as C++17 through torch 2.11, and
// every kernel is compiled as C++17 (utils._KERNEL_COMPILE_FLAGS). C++17 has no std::span.
template <typename T>
class span {
 public:
  using element_type = T;
  using value_type = std::remove_cv_t<T>;
  using size_type = size_t;
  using pointer = T*;
  using reference = T&;
  using iterator = T*;

  constexpr span() noexcept = default;
  constexpr span(T* data, size_t size) noexcept : _data(data), _size(size) {}

  // From a contiguous container (std::vector, std::array) whose elements convert the way
  // std::span's container constructor allows: T may add const, never drop it or change type.
  template <typename Container,
            typename Element =
                std::remove_pointer_t<decltype(std::declval<Container&>().data())>,
            typename = std::enable_if_t<
                !std::is_same_v<std::remove_cv_t<std::remove_reference_t<Container>>,
                                span> &&
                std::is_convertible_v<Element (*)[], T (*)[]>>>
  constexpr span(Container&& container) noexcept
      : _data(container.data()), _size(static_cast<size_t>(container.size())) {}

  constexpr T* data() const noexcept { return _data; }
  constexpr size_t size() const noexcept { return _size; }
  constexpr bool empty() const noexcept { return _size == 0; }
  constexpr T& operator[](size_t i) const noexcept { return _data[i]; }
  constexpr T* begin() const noexcept { return _data; }
  constexpr T* end() const noexcept { return _data + _size; }

 private:
  T* _data = nullptr;
  size_t _size = 0;
};

// Messages are built as TORCH_CHECK builds them (c10::str: each part streamed into one
// std::ostringstream), so a refusal reads the same whichever side throws it.
template <typename... Parts>
inline std::string message(const Parts&... parts) {
  std::ostringstream stream;
  (stream << ... << parts);
  return stream.str();
}

// Throws `text`: defined by the includer (native_abi.h in scorch_ops, kernel_runtime.h in a
// generated kernel), before or after this file.
[[noreturn]] inline void refuse(const std::string& text);

inline std::string argument_name(const char* op, const char* argument) {
  return std::string(op) + ": " + argument;
}

// The 32-bit position bound.
//
// Every kernel declares a level's positions, its loop variables and its coordinates as `int`.
// What a tensor may hold is therefore bounded per storage level, by the positions that level
// stores, and not by the tensor's logical element count: a 64,000 x 64,000 CSR matrix stores
// 64,001 row offsets and its nonzeros, and no kernel forms rows x columns for it. The bound
// on a logical element count belongs to the kernels that address a dense array with `int`
// offsets, and to no others.
// A refusal under this bound ends with the first code below, and a kernel's refusal of operands
// that give one index two extents (a prebuilt kernel's entry check, or a generated kernel's
// validate_jit_index_extents) with the second. scorch.exceptions.raise_if_native_coded
// turns each into its error at every Python call site of a kernel: change both or neither.
#define SCORCH_INDEX_CAPACITY_CODE " [index_position_exceeds_int32]"
#define SCORCH_EXTENT_MISMATCH_CODE " [einsum_index_extent_mismatch]"
constexpr int64_t kMaxIndexPosition = std::numeric_limits<int>::max();

#if defined(__GNUC__) || defined(__clang__)
#define SCORCH_COLD_NOINLINE __attribute__((noinline, cold))
#define SCORCH_NOINLINE __attribute__((noinline))
#else
#define SCORCH_COLD_NOINLINE
#define SCORCH_NOINLINE
#endif

// The refusal a kernel's own growth raises (scorch_vector_set below): kept out of line and
// cold so that the append it guards carries one compare and no message.
[[noreturn]] SCORCH_COLD_NOINLINE inline void refuse_index_capacity(const char* what,
                                                                   int64_t count) {
  refuse(message(what, " would hold ", count, " entries; a 32-bit position addresses ",
                 "at most ", kMaxIndexPosition, SCORCH_INDEX_CAPACITY_CODE));
}

// The refusal of a result's dense block that would pass the bound where it opens
// (scorch_check_dense_block below): out of line and cold, as above.
[[noreturn]] SCORCH_COLD_NOINLINE inline void refuse_dense_block_positions(
    int64_t parent_position, int64_t block, bool compressed_below, int first_level,
    int last_level) {
  refuse(message("result dense levels ", first_level, " to ", last_level,
                 ": the block of ", block, " cells under position ", parent_position,
                 " of compressed level ", first_level - 1, " would end at position ",
                 (parent_position + 1) * block,
                 compressed_below ? ", and compressed level " : "",
                 compressed_below ? std::to_string(last_level + 1) : std::string(),
                 compressed_below ? " below it would have one position entry more" : "",
                 "; a 32-bit position addresses at most ", kMaxIndexPosition, " entries",
                 SCORCH_INDEX_CAPACITY_CODE));
}

// The refusal of a compressed level that the two-pass assembly counted past the bound
// (scorch_check_level_total below): out of line and cold, as above.
[[noreturn]] SCORCH_COLD_NOINLINE inline void refuse_level_total(int64_t total,
                                                                bool compressed_below,
                                                                int level) {
  refuse(message("result compressed level ", level, " would hold ", total, " entries",
                 compressed_below ? ", and compressed level " : "",
                 compressed_below ? std::to_string(level + 1) : std::string(),
                 compressed_below ? " below it one position entry more" : "",
                 "; a 32-bit position addresses at most ", kMaxIndexPosition, " entries",
                 SCORCH_INDEX_CAPACITY_CODE));
}

// The refusal of a sparse workspace drained into more entries than the kernel can address
// when it reads them back (scorch_check_drained_entries below): out of line and cold.
[[noreturn]] SCORCH_COLD_NOINLINE inline void refuse_drained_entries(int64_t entries) {
  refuse(message("a sparse workspace drained ", entries, " entries, which the kernel ",
                 "reads back with 32-bit positions; a 32-bit position addresses at most ",
                 kMaxIndexPosition, " entries", SCORCH_INDEX_CAPACITY_CODE));
}

// The element count of `shape`, refused when it overflows int64, or, when asked, when it
// passes the int32 allocation bound.
inline int64_t checked_product(const int64_t* shape, size_t rank, const char* op,
                               const char* argument,
                               bool require_legacy_int_capacity = false) {
  int64_t product = 1;
  for (size_t i = 0; i < rank; ++i) {
    const int64_t dim = shape[i];
    if (!(dim == 0 || product <= std::numeric_limits<int64_t>::max() / dim)) {
      refuse(message(argument_name(op, argument), " element count overflows int64 at mode ",
                     i));
    }
    product *= dim;
  }
  if (require_legacy_int_capacity && !(product <= std::numeric_limits<int>::max())) {
    refuse(message(argument_name(op, argument), " element count ", product,
                   " exceeds the current native int32 allocation bound",
                   SCORCH_INDEX_CAPACITY_CODE));
  }
  return product;
}

inline int64_t checked_product(const std::vector<int64_t>& shape, const char* op,
                               const char* argument,
                               bool require_legacy_int_capacity = false) {
  return checked_product(shape.data(), shape.size(), op, argument,
                         require_legacy_int_capacity);
}

}  // namespace scorch_native

// Assign into an existing slot or append exactly one new slot. Generated sparse
// builders are sequential unless they pre-size their vectors before an OpenMP
// region. Rejecting gaps turns the old cvector's silent out-of-range behavior
// into a deterministic failure while preserving its amortized append cost.
//
// An append is refused once the array holds INT32_MAX entries. The kernel that appends keeps
// its position in an `int` and increments it after the append, so one entry more would
// overflow that position (undefined behaviour; the negative-index failure above at best).
// The check is in the append branch only, one compare against a constant on a value already
// loaded, and the refusal itself is out of line.
template <typename T, typename Index, typename U>
SCORCH_FORCE_INLINE void scorch_vector_set(
    std::vector<T>& values, Index index, U&& value) {
  if (index < 0) {
    throw std::out_of_range("negative sparse output index");
  }
  const auto position = static_cast<typename std::vector<T>::size_type>(index);
  if (position == values.size()) {
    if (SCORCH_SUPPORT_UNLIKELY(position >= static_cast<typename std::vector<T>::size_type>(
                                     scorch_native::kMaxIndexPosition))) {
      scorch_native::refuse_index_capacity("a level array a kernel appends to",
                                           static_cast<int64_t>(position) + 1);
    }
    values.emplace_back(std::forward<U>(value));
    return;
  }
  values.at(position) = std::forward<U>(value);
}

// The 32-bit position bound for one block of a result's dense levels below a compressed level,
// checked where the block opens. The coordinate at `parent_position` of the compressed level
// above owns the cells parent_position * block to (parent_position + 1) * block - 1, and the
// kernel narrows each of their positions to `int` as it forms it, before anything is stored; a
// compressed level below the block (compressed_below) has one position entry more. The entry
// check has held every product of the block's extents to the bound (check_result_positions,
// DenseBoundedInKernel), and parent_position counts the blocks committed before this one, so
// the product is exact in int64. One compare per block opened; the refusal is out of line.
SCORCH_FORCE_INLINE void scorch_check_dense_block(int64_t parent_position, int64_t block,
                                                  bool compressed_below, int first_level,
                                                  int last_level) {
  const int64_t limit = scorch_native::kMaxIndexPosition - (compressed_below ? 1 : 0);
  if (SCORCH_SUPPORT_UNLIKELY((parent_position + 1) * block > limit)) {
    scorch_native::refuse_dense_block_positions(parent_position, block, compressed_below,
                                                first_level, last_level);
  }
}

// The 32-bit position bound for one compressed level of a result the two-pass assembly
// builds, checked between its two passes. The count pass sums each cell's entries of the
// level into an int64_t prefix sum, whose last entry `total` is the level's entry count; the
// fill pass then allocates the level's arrays and stores every entry of the prefix sum, and
// every position it fills, as `int`. So the count must fit before anything is allocated or
// stored, and a compressed level below (compressed_below) has one position entry more. The
// count is exact: each cell's count is held in a type its bound fits (the first compressed
// level's in `int`, at most that level's extent; a deeper level's in int64_t). One compare
// per level per call; the refusal is out of line.
SCORCH_FORCE_INLINE void scorch_check_level_total(int64_t total, bool compressed_below,
                                                  int level) {
  const int64_t limit = scorch_native::kMaxIndexPosition - (compressed_below ? 1 : 0);
  if (SCORCH_SUPPORT_UNLIKELY(total > limit)) {
    scorch_native::refuse_level_total(total, compressed_below, level);
  }
}

// The 32-bit position bound for a sparse workspace drained into a coordinate tensor that the
// kernel then reads back, checked after the drain: the reading loop narrows the drained
// count to `int` (`int pT0_end = T0_crd_tensor.size(0)`). The drain's appends are indexed by
// an int64_t counter, so `entries` is exact whether or not each append checks its index
// (scorch_vector_set does today); this check is the bound that holds either way. One compare
// per call; the refusal is out of line.
SCORCH_FORCE_INLINE void scorch_check_drained_entries(int64_t entries) {
  if (SCORCH_SUPPORT_UNLIKELY(entries > scorch_native::kMaxIndexPosition)) {
    scorch_native::refuse_drained_entries(entries);
  }
}
struct scorch_free_deleter {
  void operator()(void* pointer) const noexcept { std::free(pointer); }
};

template <typename T>
using scorch_unique_buffer = std::unique_ptr<T, scorch_free_deleter>;

inline size_t scorch_checked_size_product(size_t left, size_t right) {
  if (right != 0 && left > std::numeric_limits<size_t>::max() / right) {
    throw std::length_error("native allocation size overflow");
  }
  return left * right;
}

template <typename T>
inline scorch_unique_buffer<T> scorch_make_aligned_buffer(
    size_t count, size_t alignment = 64) {
  static_assert(std::is_trivial<T>::value,
                "aligned buffers require trivial element types");
  if (alignment < sizeof(void*) || (alignment & (alignment - 1)) != 0) {
    throw std::invalid_argument("alignment must be a power of two");
  }
  if (alignment < alignof(T)) {
    throw std::invalid_argument("alignment does not satisfy element alignment");
  }
  const size_t actual_count = std::max<size_t>(count, 1);
  if (actual_count > std::numeric_limits<size_t>::max() / sizeof(T)) {
    throw std::length_error("aligned buffer size overflow");
  }
  void* allocation = nullptr;
  if (posix_memalign(&allocation, alignment, actual_count * sizeof(T)) != 0) {
    throw std::bad_alloc();
  }
  T* elements = static_cast<T*>(allocation);
  for (size_t i = 0; i < actual_count; ++i) {
    ::new (static_cast<void*>(elements + i)) T;
  }
  return scorch_unique_buffer<T>(elements);
}

template <typename T>
inline scorch_unique_buffer<T> scorch_make_aligned_buffer_pool(
    size_t worker_count, size_t elements_per_worker,
    size_t alignment = 64) {
  static_assert(
      std::is_trivial<T>::value,
      "worker scratch elements must have trivial lifetime");
  return scorch_make_aligned_buffer<T>(
      scorch_checked_size_product(worker_count, elements_per_worker),
      alignment);
}

template <typename T>
inline std::unique_ptr<T[]> scorch_make_unique_array_pool(
    size_t worker_count, size_t elements_per_worker) {
  static_assert(
      std::is_trivially_default_constructible<T>::value,
      "worker array elements must be trivially default constructible");
  const size_t count =
      scorch_checked_size_product(worker_count, elements_per_worker);
  return std::unique_ptr<T[]>(new T[std::max<size_t>(count, 1)]);
}

// float16 and bfloat16 values as a kernel reads them (kernel_abi.h, SCORCH_KERNEL_FLOAT16 and
// SCORCH_KERNEL_BFLOAT16): the 16 bits torch stores, converted exactly to float wherever an
// expression uses one. A kernel computes and accumulates in float and never writes one of
// these: its result's values are float, and scorch_ops rounds them once, to the nearest
// float16 or bfloat16 value, after the call. The types therefore have no conversion from
// float and no compound assignment, so code that would round an intermediate value to 16
// bits, or accumulate in 16 bits, does not compile.
//
// float16 to float uses the compiler's _Float16 where it has one (clang, gcc 12 and later on
// x86, gcc on Arm), then F16C's vcvtph2ps, and otherwise the integer conversion below, which
// gives the same float for each of the 65536 encodings.
SCORCH_FORCE_INLINE float scorch_float16_bits_to_float_integer(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exponent = (bits >> 10) & 0x1Fu;
  const uint32_t mantissa = bits & 0x3FFu;
  uint32_t widened;
  if (exponent == 0x1Fu) {
    widened = sign | 0x7F800000u | (mantissa << 13);  // infinity, or NaN with its payload
  } else if (exponent != 0) {
    widened = sign | ((exponent + 112u) << 23) | (mantissa << 13);
  } else if (mantissa == 0) {
    widened = sign;
  } else {
    // A subnormal float16 is mantissa * 2^-24; with its highest set bit p (0..9) that is
    // 2^(p - 24) * (mantissa / 2^p), a normal float with exponent field p - 24 + 127.
    const uint32_t p = 31u - static_cast<uint32_t>(__builtin_clz(mantissa));
    widened = sign | ((p + 103u) << 23) | ((mantissa ^ (1u << p)) << (23u - p));
  }
  float value;
  std::memcpy(&value, &widened, sizeof value);
  return value;
}

SCORCH_FORCE_INLINE float scorch_float16_bits_to_float(uint16_t bits) {
#if defined(__FLT16_MANT_DIG__) && !defined(SCORCH_FLOAT16_INTEGER_CONVERSION)
  _Float16 value;
  std::memcpy(&value, &bits, sizeof value);
  return static_cast<float>(value);
#elif defined(__F16C__) && !defined(SCORCH_FLOAT16_INTEGER_CONVERSION)
  return _cvtsh_ss(bits);
#else
  return scorch_float16_bits_to_float_integer(bits);
#endif
}

struct scorch_float16 {
  uint16_t bits;
  SCORCH_FORCE_INLINE operator float() const { return scorch_float16_bits_to_float(bits); }
};

struct scorch_bfloat16 {
  uint16_t bits;
  SCORCH_FORCE_INLINE operator float() const {
    const uint32_t widened = static_cast<uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &widened, sizeof value);
    return value;
  }
};

static_assert(sizeof(scorch_float16) == 2 && alignof(scorch_float16) == 2,
              "scorch_float16 must have torch's float16 layout");
static_assert(sizeof(scorch_bfloat16) == 2 && alignof(scorch_bfloat16) == 2,
              "scorch_bfloat16 must have torch's bfloat16 layout");
// complex64 and complex128 values (kernel_abi.h, SCORCH_KERNEL_COMPLEX64 and
// SCORCH_KERNEL_COMPLEX128): the real and the imaginary part, in torch's layout. Not
// std::complex, whose default constructor zeroes the value (so it cannot be the element of
// the uninitialized worker arrays above), which compares only with a std::complex or its
// own component type (a kernel compares values with 0) and multiplies only by its own
// component type (a kernel's literals may be of another). This type is trivial, as float
// is, has c10::complex's alignment, converts from every real value type (arithmetic types
// and the 16-bit types above) and from the other complex type, and computes as torch's
// c10::complex does: (a + bi)(c + di) = (ac - bd) + (ad + bc)i.
template <typename T>
struct alignas(2 * sizeof(T)) scorch_complex {
  T re;
  T im;

  scorch_complex() = default;
  constexpr scorch_complex(T real, T imaginary) : re(real), im(imaginary) {}
  // A real value: an arithmetic type, scorch_float16 or scorch_bfloat16.
  template <typename U,
            typename = std::enable_if_t<std::is_convertible<U, T>::value>>
  constexpr scorch_complex(const U& real) : re(static_cast<T>(real)), im(T(0)) {}
  template <typename U>
  constexpr scorch_complex(const scorch_complex<U>& other)
      : re(static_cast<T>(other.re)), im(static_cast<T>(other.im)) {}

  SCORCH_FORCE_INLINE scorch_complex& operator+=(const scorch_complex& other) {
    re += other.re;
    im += other.im;
    return *this;
  }
  SCORCH_FORCE_INLINE scorch_complex& operator-=(const scorch_complex& other) {
    re -= other.re;
    im -= other.im;
    return *this;
  }
  SCORCH_FORCE_INLINE scorch_complex& operator*=(const scorch_complex& other) {
    const T real = re * other.re - im * other.im;
    im = re * other.im + im * other.re;
    re = real;
    return *this;
  }
  // Smith's method (R. L. Smith, Algorithm 116, CACM 1962), as c10::complex and NumPy divide:
  // scaling by the larger part of the divisor keeps c^2 + d^2 from overflowing or
  // underflowing. A zero divisor gives the infinities or NaNs of a real division by zero.
  SCORCH_FORCE_INLINE scorch_complex& operator/=(const scorch_complex& other) {
    const T a = re;
    const T b = im;
    const T abs_c = other.re < T(0) ? -other.re : other.re;
    const T abs_d = other.im < T(0) ? -other.im : other.im;
    if (abs_c >= abs_d) {
      if (abs_c == T(0) && abs_d == T(0)) {
        re = a / abs_c;
        im = b / abs_d;
      } else {
        const T ratio = other.im / other.re;
        const T scale = T(1) / (other.re + other.im * ratio);
        re = (a + b * ratio) * scale;
        im = (b - a * ratio) * scale;
      }
    } else {
      const T ratio = other.re / other.im;
      const T scale = T(1) / (other.im + other.re * ratio);
      re = (a * ratio + b) * scale;
      im = (b * ratio - a) * scale;
    }
    return *this;
  }
};

template <typename T>
struct scorch_is_complex : std::false_type {};
template <typename T>
struct scorch_is_complex<scorch_complex<T>> : std::true_type {};

// The real type a value computes in: its own for an arithmetic type, float for the 16-bit
// types (as torch's opmath type), the component type for a complex one. No member for
// any other type, so the operators below do not take it.
template <typename T, typename = void>
struct scorch_real_of {};
template <typename T>
struct scorch_real_of<T, std::enable_if_t<std::is_arithmetic<T>::value>> {
  using type = T;
};
template <>
struct scorch_real_of<scorch_float16> {
  using type = float;
};
template <>
struct scorch_real_of<scorch_bfloat16> {
  using type = float;
};
template <typename T>
struct scorch_real_of<scorch_complex<T>> {
  using type = T;
};

// The type an operation of X and Y computes in when either is complex: the complex type of
// the common type of their real types, which is torch's promotion of the two (complex64
// with float64 is complex128, with int64 or float16 complex64). The usual arithmetic
// conversions give the same for two real operands, so a kernel mixing dtypes computes as
// one of real values does.
template <typename X, typename Y>
using scorch_complex_result_t =
    std::enable_if_t<scorch_is_complex<X>::value || scorch_is_complex<Y>::value,
                     scorch_complex<std::common_type_t<typename scorch_real_of<X>::type,
                                                       typename scorch_real_of<Y>::type>>>;

template <typename X, typename Y>
SCORCH_FORCE_INLINE scorch_complex_result_t<X, Y> operator+(const X& a, const Y& b) {
  using R = scorch_complex_result_t<X, Y>;
  R result(a);
  return result += R(b);
}
template <typename X, typename Y>
SCORCH_FORCE_INLINE scorch_complex_result_t<X, Y> operator-(const X& a, const Y& b) {
  using R = scorch_complex_result_t<X, Y>;
  R result(a);
  return result -= R(b);
}
// A real factor scales both parts (no products of a zero imaginary part): 2 * z.
template <typename X, typename Y>
SCORCH_FORCE_INLINE scorch_complex_result_t<X, Y> operator*(const X& a, const Y& b) {
  using R = scorch_complex_result_t<X, Y>;
  using C = typename scorch_real_of<R>::type;
  if constexpr (!scorch_is_complex<X>::value) {
    const C scale = static_cast<C>(a);
    const R z(b);
    return R(scale * z.re, scale * z.im);
  } else if constexpr (!scorch_is_complex<Y>::value) {
    const C scale = static_cast<C>(b);
    const R z(a);
    return R(z.re * scale, z.im * scale);
  } else {
    R result(a);
    return result *= R(b);
  }
}
template <typename X, typename Y>
SCORCH_FORCE_INLINE scorch_complex_result_t<X, Y> operator/(const X& a, const Y& b) {
  using R = scorch_complex_result_t<X, Y>;
  using C = typename scorch_real_of<R>::type;
  if constexpr (!scorch_is_complex<Y>::value) {
    const C scale = static_cast<C>(b);
    const R z(a);
    return R(z.re / scale, z.im / scale);
  } else {
    R result(a);
    return result /= R(b);
  }
}
template <typename X, typename Y>
SCORCH_FORCE_INLINE std::enable_if_t<scorch_is_complex<X>::value || scorch_is_complex<Y>::value,
                                     bool>
operator==(const X& a, const Y& b) {
  using R = scorch_complex_result_t<X, Y>;
  const R x(a);
  const R y(b);
  return x.re == y.re && x.im == y.im;
}
template <typename X, typename Y>
SCORCH_FORCE_INLINE std::enable_if_t<scorch_is_complex<X>::value || scorch_is_complex<Y>::value,
                                     bool>
operator!=(const X& a, const Y& b) {
  return !(a == b);
}
template <typename T>
SCORCH_FORCE_INLINE scorch_complex<T> operator-(const scorch_complex<T>& a) {
  return scorch_complex<T>(-a.re, -a.im);
}
template <typename T>
SCORCH_FORCE_INLINE scorch_complex<T> operator+(const scorch_complex<T>& a) {
  return a;
}

using scorch_complex64 = scorch_complex<float>;
using scorch_complex128 = scorch_complex<double>;

static_assert(std::is_trivial<scorch_complex64>::value &&
                  std::is_trivial<scorch_complex128>::value,
              "complex values must be trivial, as float is");
static_assert(sizeof(scorch_complex64) == 8 && alignof(scorch_complex64) == 8 &&
                  sizeof(scorch_complex128) == 16 && alignof(scorch_complex128) == 16,
              "complex values must have torch's complex layout");

template <typename T>
inline T scorch_relu(T x) {
  return x > T(0) ? x : T(0);
}
template <typename T>
inline T scorch_sigmoid(T x) {
  return T(1) / (T(1) + std::exp(-x));
}
template <typename T>
inline T scorch_tanh(T x) {
  return std::tanh(x);
}
template <typename T>
inline T scorch_gelu(T x) {
  return x * T(0.5) *
      (T(1) + std::tanh(T(0.7978845608) *
                        (x + T(0.044715) * x * x * x)));
}

#include "scorch_policy.h"

template <typename T>
static inline void scorch_zero_dense(T* __restrict__ p, int64_t n) {
  const int64_t bytes = n * static_cast<int64_t>(sizeof(T));
#ifdef SCORCH_TUNE_HOOKS
  {
    const char* setting = std::getenv("SCORCH_CODEGEN_ALLOC");
    if (setting && *setting && std::atol(setting) == 0) {
      std::memset(p, 0, static_cast<size_t>(bytes));
      return;
    }
  }
#endif
  // A span below the grain is zeroed serially, so it never asks for the ceiling.
  const int thread_count =
      bytes < SCORCH_MEMSET_GRAIN_BYTES ? 1 : scorch_thread_ceiling();
  if (thread_count <= 1) {
    std::memset(p, 0, static_cast<size_t>(bytes));
    return;
  }
#pragma omp parallel num_threads(thread_count)
  {
    const int thread = omp_get_thread_num();
    const int team_size = omp_get_num_threads();
    const int64_t chunk = (n + team_size - 1) / team_size;
    const int64_t begin = static_cast<int64_t>(thread) * chunk;
    const int64_t end = std::min(begin + chunk, n);
    if (end > begin) {
      std::memset(p + begin, 0,
                  static_cast<size_t>(end - begin) * sizeof(T));
    }
  }
}

// ####################################
// Parallel single-pass sparse assembly
// ####################################
//
// The generated single-pass sparse builders append into std::vector in outer-
// loop order, which is sequential by construction. These helpers let a builder
// keep that one-pass strategy and still run in parallel: each CHUNK of the
// outer dense loop appends into its own private buffers, and the buffers are
// concatenated afterwards in chunk order, which is outer-loop order.
//
// Chunks rather than threads own the buffers deliberately. Under a dynamic
// schedule one thread may take a low row range and then a high one, so
// concatenating per-THREAD buffers would not reproduce the required
// lexicographic order; concatenating per-CHUNK buffers does, whatever the
// schedule did, so load balancing costs nothing in ordering.

// Rows per output chunk. The width is scorch_chunk's dynamic-schedule width,
// but never so narrow that the chunk COUNT exceeds ~SCORCH_CHUNKS_PER_THREAD
// per worker: here each chunk owns its own output buffers, so the count is an
// allocation budget as well as a load-balancing knob, and scorch_chunk's
// SCORCH_CHUNK_MAX clamp is a schedule bound that would otherwise let the
// buffer count grow without limit in `rows`.
inline int64_t scorch_chunk_rows(long rows, long work,
                                 long grain_default = SCORCH_GRAIN_DEFAULT) {
  const int nt = scorch_nthreads(work, rows, grain_default);
  int64_t width = static_cast<int64_t>(scorch_chunk(rows, work, grain_default));
  const int64_t budget = static_cast<int64_t>(nt) * SCORCH_CHUNKS_PER_THREAD;
  if (budget > 0) {
    const int64_t floor_width = (static_cast<int64_t>(rows) + budget - 1) / budget;
    if (width < floor_width) {
      width = floor_width;
    }
  }
  return width < 1 ? 1 : width;
}

// The exclusive upper row of one chunk.
inline int64_t scorch_chunk_end(int64_t begin, int64_t width, int64_t rows) {
  const int64_t end = begin + width;
  return end < rows ? end : rows;
}

// `chunks` empty private buffers. Returned by value; `auto` at the call site.
template <typename T>
inline std::vector<std::vector<T>> scorch_chunk_buffers(int64_t chunks) {
  if (chunks < 0) {
    throw std::out_of_range("negative chunk count");
  }
  return std::vector<std::vector<T>>(static_cast<size_t>(chunks));
}

// Grow a position array to `count` slots, preserving what it already holds.
// scorch_vector_set's append path is sequential-only; once the array is
// pre-sized every write inside the region takes its checked in-range store, so
// disjoint chunk workers may write their own slots concurrently.
template <typename T>
inline void scorch_presize_positions(std::vector<T>& positions, int64_t count) {
  if (count < 0) {
    throw std::out_of_range("negative position count");
  }
  const auto wanted = static_cast<typename std::vector<T>::size_type>(count);
  if (positions.size() < wanted) {
    positions.resize(wanted, T(0));
  }
}

// How many entries the chunks hold in total. O(chunks), never O(nnz).
//
// This replaces a per-chunk destination-offset ARRAY, which existed only so an
// OpenMP region could memcpy disjoint slices. The merge no longer has that
// region (see scorch_concat_chunks), and the array was a heap allocation per
// merge -- material at the small end, where a merge is tens of nanoseconds.
template <typename T>
inline size_t scorch_chunk_total(size_t begin,
                                 const std::vector<std::vector<T>>& parts) {
  size_t total = begin;
  for (const std::vector<T>& part : parts) {
    total += part.size();
  }
  return total;
}

// Append every chunk's entries, in chunk order.
//
// This copy is the whole price of the single-pass strategy -- it replaces
// legacy's redundant counting pass -- so it has to be cheap.
//
// The destination is grown with reserve plus one insert per chunk, and the point
// is what that does NOT do. `out` is a std::vector<T> the generated kernel
// declares and later MOVES into a tensor, so it cannot be given an allocator
// that default-initializes, and C++17 has no uninitialized resize. That leaves
// exactly two shapes:
//
//   * resize(total) value-initializes [begin, total) -- a whole pass of stores
//     over a range the copy then overwrites in full -- and buys the right to
//     memcpy disjoint slices from an OpenMP region;
//   * reserve(total) plus one insert per chunk writes the destination ONCE,
//     because insert copy-constructs into raw storage, but the copies are
//     necessarily serial: only the container may move its own size.
//
// So the first shape moves 3N bytes and the second 2N, and the parallel copy has
// to divide its 2N by more than two before the extra pass pays for itself. It
// does not, over the range these merges actually reach.
//
// Measured rather than argued, on two hosts, 144 points each: nine total sizes
// from 1 KB to 32 MB x {2, 8, 32} chunks x {1, 2, 4, all} threads x {int, float},
// ABBA-interleaved, min within a round and median across rounds, against a
// same-shape control whose floor is 0.97-1.03 at almost every point.
//
//   * the insert shape is faster at 97 of 144 points on an Apple M5 and 134 of
//     144 on x86;
//   * at ONE worker, where the parallel arm cannot fire at all, it is faster at
//     35 of 36 M5 points (0.906x-1.595x) and 36 of 36 x86 points
//     (1.019x-3.683x) -- that band is pure redundant zeroing removed;
//   * at exactly the 256 KB gate with more than one worker, which is the
//     smallest region the parallel arm fires on today, it is 3.2x-18.4x faster
//     on the M5 and 2.4x-4.8x on x86: the OpenMP region costs more than the copy
//     it parallelizes;
//   * the resize-and-parallel shape wins only high and only on one host at a
//     time -- from 4 MB up on the M5, best 1.66x at 32 MB, and on x86 only at
//     16 MB over 32 chunks and at 32 MB, best 1.28x.
//
// No byte threshold therefore provably avoids firing where it hurts, which is
// what CLAUDE.md asks a runtime gate to be, so the mechanism is removed rather
// than given a gate that cannot be right on both hosts. The cost is stated: a
// merge above 4 MB on the M5 gives up as much as 1.66x. Recovering it needs a
// destination the generated kernel declares with an allocator that
// default-initializes, which is a codegen change.
//
// One regression, quantified: a 1 KB total spread over 32 chunks is 0.897x-0.916x
// on the M5 -- 32-byte chunks, where insert's per-chunk bookkeeping outweighs a
// zero-fill that fits in a cache line burst. Twelve to eighteen nanoseconds, and
// x86 does not show it (1.208x-1.439x on the same points).
//
// `threads` is kept, unnamed: the generated call site passes the assembly thread
// count and its text is locked by the emitter's tests.
//
// scorch_concat_chunk_positions below still value-initializes for the same
// reason, and it is NOT changed here: what follows its resize is a transforming
// loop rather than a memcpy, so insert cannot express it and the trade is a
// different one that needs its own measurement.
template <typename T>
inline void scorch_concat_chunks(std::vector<T>& out,
                                 const std::vector<std::vector<T>>& parts,
                                 int = 1) {
  const size_t begin = out.size();
  const size_t total = scorch_chunk_total(begin, parts);
  if (total == begin) {
    return;
  }
  // One allocation for the whole merge; without it the insert chain reallocates
  // geometrically and copies what it has already appended.
  out.reserve(total);
  for (const std::vector<T>& part : parts) {
    if (!part.empty()) {
      out.insert(out.end(), part.begin(), part.end());
    }
  }
}

// The two merges below store a chunk's local position plus the child coordinates of
// every earlier chunk, computed in 64 bits and narrowed to the position type P. The
// largest value either stores is the child coordinates all chunks hold, so that
// total is what has to fit P; past it the narrowing wraps and the result comes back
// with wrong positions. Checked once per merge, before its parallel loop (a refusal
// thrown inside the region could not leave it).
template <typename P>
inline void scorch_check_position_capacity(int64_t child_coordinates) {
  if (child_coordinates > static_cast<int64_t>(std::numeric_limits<P>::max())) {
    scorch_native::refuse_index_capacity(
        "a result level's coordinates, merged from the parallel chunks,",
        child_coordinates);
  }
}

// Append each chunk's position entries after its leading zero, shifted by the
// running total of that chunk's child coordinates. Chunk c's local positions
// count into its own child buffer, so the shift is the number of child
// coordinates every earlier chunk contributed.
template <typename P, typename C>
inline void scorch_concat_chunk_positions(
    std::vector<P>& out,
    const std::vector<std::vector<P>>& position_parts,
    const std::vector<std::vector<C>>& child_parts,
    int threads = 1) {
  if (position_parts.size() != child_parts.size()) {
    throw std::out_of_range("chunk position/child buffer count mismatch");
  }
  const size_t begin = out.size();
  const size_t count = position_parts.size();
  // Each chunk contributes its entries after the leading zero, at a destination
  // offset and a value shift that are both prefix sums over the chunks.
  std::vector<size_t> offsets(count + 1);
  std::vector<int64_t> shifts(count + 1);
  offsets[0] = begin;
  shifts[0] = 0;
  for (size_t chunk = 0; chunk < count; chunk++) {
    const size_t entries =
        position_parts[chunk].empty() ? 0 : position_parts[chunk].size() - 1;
    offsets[chunk + 1] = offsets[chunk] + entries;
    shifts[chunk + 1] =
        shifts[chunk] + static_cast<int64_t>(child_parts[chunk].size());
  }
  scorch_check_position_capacity<P>(shifts.back());
  const size_t total = offsets.back();
  if (total == begin) {
    return;
  }
  out.resize(total);
  P* const destination = out.data();
  const int64_t bytes =
      static_cast<int64_t>(total - begin) * static_cast<int64_t>(sizeof(P));
  const int64_t chunks = static_cast<int64_t>(count);
  if (threads > 1 && bytes >= SCORCH_MEMSET_GRAIN_BYTES) {
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int64_t chunk = 0; chunk < chunks; chunk++) {
      const size_t index = static_cast<size_t>(chunk);
      const std::vector<P>& part = position_parts[index];
      P* slot = destination + offsets[index];
      for (size_t entry = 1; entry < part.size(); entry++) {
        *slot++ =
            static_cast<P>(static_cast<int64_t>(part[entry]) + shifts[index]);
      }
    }
    return;
  }
  for (int64_t chunk = 0; chunk < chunks; chunk++) {
    const size_t index = static_cast<size_t>(chunk);
    const std::vector<P>& part = position_parts[index];
    P* slot = destination + offsets[index];
    for (size_t entry = 1; entry < part.size(); entry++) {
      *slot++ = static_cast<P>(static_cast<int64_t>(part[entry]) + shifts[index]);
    }
  }
}

// Add each chunk's running coordinate base to the dense-indexed position slots
// that chunk wrote. The first compressed level's position array is indexed by
// the outer dense loop, so it is shared and pre-sized rather than chunked; only
// its values are chunk-local counts. Chunk c wrote slots (lo, hi], where lo/hi
// are its own row range, so the shift range is exact rather than searched for.
template <typename P, typename C>
inline void scorch_shift_chunk_positions(
    std::vector<P>& positions,
    const std::vector<std::vector<C>>& child_parts,
    int64_t width,
    int64_t rows,
    int threads = 1) {
  const size_t count = child_parts.size();
  std::vector<int64_t> shifts(count + 1);
  shifts[0] = 0;
  for (size_t chunk = 0; chunk < count; chunk++) {
    shifts[chunk + 1] =
        shifts[chunk] + static_cast<int64_t>(child_parts[chunk].size());
  }
  scorch_check_position_capacity<P>(shifts.back());
  if (static_cast<int64_t>(positions.size()) < rows + 1) {
    throw std::out_of_range("position array was not pre-sized for the chunks");
  }
  P* const slots = positions.data();
  const int64_t chunks = static_cast<int64_t>(count);
  const int64_t bytes = (rows + 1) * static_cast<int64_t>(sizeof(P));
  if (threads > 1 && bytes >= SCORCH_MEMSET_GRAIN_BYTES) {
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int64_t chunk = 1; chunk < chunks; chunk++) {
      const int64_t begin = chunk * width;
      const int64_t end = scorch_chunk_end(begin, width, rows);
      const int64_t base = shifts[static_cast<size_t>(chunk)];
      for (int64_t slot = begin + 1; slot <= end; slot++) {
        slots[slot] =
            static_cast<P>(static_cast<int64_t>(slots[slot]) + base);
      }
    }
    return;
  }
  // Chunk 0's base is zero, so its slots already hold the global count.
  for (int64_t chunk = 1; chunk < chunks; chunk++) {
    const int64_t begin = chunk * width;
    const int64_t end = scorch_chunk_end(begin, width, rows);
    const int64_t base = shifts[static_cast<size_t>(chunk)];
    for (int64_t slot = begin + 1; slot <= end; slot++) {
      slots[slot] = static_cast<P>(static_cast<int64_t>(slots[slot]) + base);
    }
  }
}



// ####################################
// ===== BEGIN === COO WKSP IMPL ======
// ####################################

/**
 * This class implements a workspace to store the intermediate results of tensor
 * operations. It keeps track of the intermediate tensor in the coordinate list
 * format.
 * - It provides an interface to insert a coordinate-value pair into the workspace.
 *   - If the coordinate already exists in the workspace, the new value would be
 *     accumulated to the existing value by addition.
 * - It also provides an interface to iterate through the coordinate-value
 *   pairs in the order sorted by the coordinates.
 *   - For example, for a 3-dimensional workspace, the coordinate-value pairs could be:
 *     (0, 0, 0) - 11
 *     (1, 1, 1) - 22
 *     (1, 1, 0) - 33
 *     Then the iterator would return the pairs in the order:
 *     (0, 0, 0) - 11
 *     (1, 1, 0) - 33
 *     (1, 1, 1) - 22
 *
 * @tparam T type of the values stored, e.g. float, double, int, etc.
 */

template <typename T, int N>
class coo_workspace_1d {
  static constexpr int INITIAL_CAPACITY = 1024;
  static constexpr int GROWTH_FACTOR = 2;

  std::unique_ptr<T[]> _values;
  std::unique_ptr<int64_t[]> _indices;
  std::vector<uint8_t> _set_flags;
  int64_t _size = 0;
  int64_t _capacity = 0;

 public:
  explicit coo_workspace_1d(int64_t capacity = INITIAL_CAPACITY)
      : _values(make_uninitialized<T>(capacity)),
        _indices(make_uninitialized<int64_t>(capacity)),
        _set_flags(checked_capacity(capacity), uint8_t{0}),
        _capacity(capacity) {}

  coo_workspace_1d(const coo_workspace_1d&) = delete;
  coo_workspace_1d& operator=(const coo_workspace_1d&) = delete;
  coo_workspace_1d(coo_workspace_1d&&) noexcept = default;
  coo_workspace_1d& operator=(coo_workspace_1d&&) noexcept = default;

  void insert(int64_t coord, T value) {
    if (coord < 0) {
      throw std::out_of_range("negative workspace coordinate");
    }
    if (coord >= _capacity) {
      resize(checked_growth_capacity(coord, _capacity));
    }

    if (!_set_flags[coord]) {
      _values[coord] = value;
      _indices[_size++] = coord;
      _set_flags[coord] = 1;
    } else {
      _values[coord] += value;
    }
  }

  void resize(int64_t new_capacity) {
    const auto capacity = checked_capacity(new_capacity);
    if (new_capacity <= _capacity) {
      return;
    }

    auto values = std::unique_ptr<T[]>(new T[capacity]);
    auto indices = std::unique_ptr<int64_t[]>(new int64_t[capacity]);
    for (int64_t i = 0; i < _size; i++) {
      const int64_t coord = _indices[i];
      values[coord] = std::move(_values[coord]);
      indices[i] = coord;
    }
    _set_flags.resize(capacity, uint8_t{0});
    _values = std::move(values);
    _indices = std::move(indices);
    _capacity = new_capacity;
  }

  void sort() {
    if (_size > 1) {
      std::sort(_indices.get(), _indices.get() + _size);
    }
  }

  void clear() {
    for (int64_t i = 0; i < _size; i++) {
      _set_flags[_indices[i]] = 0;
    }
    _size = 0;
  }

  class iterator {
    int64_t _index;
    T* _values;
    int64_t* _indices;

   public:
    iterator(int64_t index, T* values, int64_t* indices)
        : _index(index), _values(values), _indices(indices) {}

    iterator& operator++() {
      _index++;
      return *this;
    }

    bool operator!=(const iterator& other) const {
      return _index != other._index;
    }

    std::pair<int64_t, T> operator*() const {
      int64_t index = _indices[_index];
      return {index, _values[index]};
    }
  };

  iterator begin() { return iterator(0, _values.get(), _indices.get()); }

  iterator end() { return iterator(_size, _values.get(), _indices.get()); }

  int64_t size() const { return _size; }

 private:
  static int64_t checked_growth_capacity(int64_t coord, int64_t capacity) {
    if (coord == std::numeric_limits<int64_t>::max()) {
      throw std::length_error("workspace coordinate exceeds supported capacity");
    }
    const int64_t required = coord + 1;
    const int64_t maximum = std::numeric_limits<int64_t>::max();
    const int64_t grown =
        capacity > maximum / GROWTH_FACTOR
        ? maximum
        : capacity * GROWTH_FACTOR;
    return std::max(required, grown);
  }

  static size_t checked_capacity(int64_t capacity) {
    if (capacity < 0) {
      throw std::invalid_argument("workspace capacity cannot be negative");
    }
    return static_cast<size_t>(capacity);
  }

  template <typename U>
  static std::unique_ptr<U[]> make_uninitialized(int64_t capacity) {
    const auto size = checked_capacity(capacity);
    if (size == 0) {
      return {};
    }
    return std::unique_ptr<U[]>(new U[size]);
  }
};

/**
 * Linked-list workspace for 1D sparse accumulation.
 * Uses two dense arrays (sums + next pointers) sized to the coordinate range.
 * O(1) insert, O(nnz) iterate/clear — no setFlags overhead.
 */
template <typename T>
class linked_list_workspace_view_1d {
  T* _sums = nullptr;
  int64_t* _next = nullptr;
  int64_t* _sorted = nullptr;
  size_t _capacity = 0;
  int64_t _head = -2;
  int64_t _size = 0;
  int64_t _sorted_size = 0;

 public:
  linked_list_workspace_view_1d(
      T* sums, int64_t* next, int64_t* sorted, size_t capacity)
      : _sums(sums),
        _next(next),
        _sorted(sorted),
        _capacity(capacity) {}

  linked_list_workspace_view_1d(
      const linked_list_workspace_view_1d&) = delete;
  linked_list_workspace_view_1d& operator=(
      const linked_list_workspace_view_1d&) = delete;
  linked_list_workspace_view_1d(
      linked_list_workspace_view_1d&&) noexcept = default;
  linked_list_workspace_view_1d& operator=(
      linked_list_workspace_view_1d&&) noexcept = default;

  // Allocation happens serially before OpenMP. Generated kernels defer this
  // non-throwing first touch so each worker initializes its own pages inside
  // the already-established parallel team.
  void initialize_worker_storage() noexcept {
    std::fill_n(_sums, _capacity, T{});
    std::fill_n(_next, _capacity, int64_t{-1});
    _head = -2;
    _size = 0;
    _sorted_size = 0;
  }

  SCORCH_FORCE_INLINE void insert(int64_t coord, T value) {
    if (coord < 0 || static_cast<size_t>(coord) >= _capacity) {
      throw std::out_of_range("workspace coordinate is out of range");
    }
    insert_unchecked(coord, value);
  }

  // Generated kernels call this only after native_abi.h has validated every
  // source coordinate against the same logical extent. Keeping the checked
  // public entry point while removing a redundant branch from every SpGEMM
  // product preserves fail-fast behavior at the ABI boundary.
  SCORCH_FORCE_INLINE void insert_unchecked(int64_t coord, T value) {
    T* SCORCH_RESTRICT sums = _sums;
    int64_t* SCORCH_RESTRICT next = _next;
    sums[coord] += value;
    const int64_t previous = next[coord];
    const bool first = previous == -1;
    const uint64_t first_mask = uint64_t{0} - static_cast<uint64_t>(first);
    next[coord] = static_cast<int64_t>(
        (static_cast<uint64_t>(_head) & first_mask) |
        (static_cast<uint64_t>(previous) & ~first_mask));
    _head = static_cast<int64_t>(
        (static_cast<uint64_t>(coord) & first_mask) |
        (static_cast<uint64_t>(_head) & ~first_mask));
    _size += static_cast<int64_t>(first);
  }

  void sort() {} // no-op: sorting is done during iteration

  void clear() {
    int64_t h = _head;
    while (h >= 0) {
      int64_t tmp = h;
      h = _next[h];
      _next[tmp] = -1;
      _sums[tmp] = T{};
    }
    _head = -2;
    _size = 0;
  }

  int64_t size() const { return _size; }

  class iterator {
    int64_t _index;
    int64_t* _sorted_coords;
    T* _sums;

   public:
    iterator(int64_t index, int64_t* sorted_coords, T* sums)
        : _index(index), _sorted_coords(sorted_coords), _sums(sums) {}

    iterator& operator++() { _index++; return *this; }
    bool operator!=(const iterator& other) const { return _index != other._index; }
    std::pair<int64_t, T> operator*() const {
      int64_t c = _sorted_coords[_index];
      return {c, _sums[c]};
    }
  };

  iterator begin() {
    int64_t pos = 0, h = _head;
    while (h >= 0) {
      _sorted[pos++] = h;
      h = _next[h];
    }
    _sorted_size = pos;
    if (_sorted_size > 1) {
      std::sort(_sorted, _sorted + _sorted_size);
    }
    return iterator(0, _sorted, _sums);
  }

  iterator end() {
    return iterator(_sorted_size, _sorted, _sums);
  }

};

template <typename T>
class linked_list_workspace_1d {
  std::unique_ptr<T[]> _sums_owner;
  std::unique_ptr<int64_t[]> _next_owner;
  std::unique_ptr<int64_t[]> _sorted_owner;
  size_t _capacity;
  linked_list_workspace_view_1d<T> _serial_view;
  bool _worker_storage_initialized = false;

 public:
  explicit linked_list_workspace_1d(
      int64_t capacity, bool defer_worker_initialization = false)
      : _sums_owner(scorch_make_unique_array_pool<T>(
            1, checked_capacity(capacity))),
        _next_owner(scorch_make_unique_array_pool<int64_t>(
            1, checked_capacity(capacity))),
        _sorted_owner(scorch_make_unique_array_pool<int64_t>(
            1, checked_capacity(capacity))),
        _capacity(checked_capacity(capacity)),
        _serial_view(
            _sums_owner.get(),
            _next_owner.get(),
            _sorted_owner.get(),
            _capacity) {
    if (!defer_worker_initialization) {
      initialize_worker_storage();
    }
  }

  linked_list_workspace_1d(const linked_list_workspace_1d&) = delete;
  linked_list_workspace_1d& operator=(const linked_list_workspace_1d&) = delete;
  linked_list_workspace_1d(linked_list_workspace_1d&&) noexcept = default;
  linked_list_workspace_1d& operator=(
      linked_list_workspace_1d&&) noexcept = default;

  linked_list_workspace_view_1d<T> make_view() {
    // OpenMP may choose a different dynamic team size for two consecutive
    // regions. Initialize on the first use of each owner, rather than assuming
    // that an earlier region visited the same worker id. A worker id addresses
    // exactly one owner within a region, and the regions are sequential.
    if (!_worker_storage_initialized) {
      initialize_worker_storage();
    }
    return linked_list_workspace_view_1d<T>(
        _sums_owner.get(),
        _next_owner.get(),
        _sorted_owner.get(),
        _capacity);
  }

  void initialize_worker_storage() noexcept {
    _serial_view.initialize_worker_storage();
    _worker_storage_initialized = true;
  }
  SCORCH_FORCE_INLINE void insert(int64_t coord, T value) {
    _serial_view.insert(coord, value);
  }
  SCORCH_FORCE_INLINE void insert_unchecked(int64_t coord, T value) {
    _serial_view.insert_unchecked(coord, value);
  }
  void sort() { _serial_view.sort(); }
  void clear() { _serial_view.clear(); }
  int64_t size() const { return _serial_view.size(); }
  typename linked_list_workspace_view_1d<T>::iterator begin() {
    return _serial_view.begin();
  }
  typename linked_list_workspace_view_1d<T>::iterator end() {
    return _serial_view.end();
  }

 private:
  static size_t checked_capacity(int64_t capacity) {
    if (capacity < 0) {
      throw std::invalid_argument("workspace capacity cannot be negative");
    }
    return static_cast<size_t>(capacity);
  }
};

template <typename T, int N>
class coo_workspace {
  static_assert(N > 0, "coordinate workspace rank must be positive");
  static constexpr int BLOCK_SIZE = 1024;

  struct Entry {
    std::array<int64_t, N> coords;
    T value;
  };

  std::vector<Entry> _entries;
  std::unordered_map<int64_t, size_t> _existingCoords;
  std::vector<size_t> _sortedIndices;
  std::vector<int64_t> _resultShape;

 public:
  // The shape as a span: a kernel's result_shape is one (kernel_runtime.h), and a
  // std::vector<int64_t> converts to one.
  explicit coo_workspace(
      int capacity, scorch_native::span<const int64_t> result_shape)
      : _resultShape(result_shape.begin(), result_shape.end()) {
    if (capacity < 0) {
      throw std::invalid_argument("workspace capacity cannot be negative");
    }
    _entries.reserve(static_cast<size_t>(capacity));
  }

  // The shape as a braced list of extents, as a kernel spells a workspace over some of the
  // result's modes ({result_shape[1], result_shape[2]}); {} is the empty shape.
  explicit coo_workspace(int capacity, std::initializer_list<int64_t> result_shape)
      : coo_workspace(capacity, scorch_native::span<const int64_t>(result_shape.begin(),
                                                                    result_shape.size())) {}

  explicit coo_workspace() : coo_workspace(BLOCK_SIZE, {}) {}

  coo_workspace(const coo_workspace&) = delete;
  coo_workspace& operator=(const coo_workspace&) = delete;
  coo_workspace(coo_workspace&&) noexcept = default;
  coo_workspace& operator=(coo_workspace&&) noexcept = default;

  void insert(const std::vector<int64_t>& coord, T value) {
    if (coord.size() != N || _resultShape.size() != N) {
      throw std::invalid_argument("workspace coordinate rank mismatch");
    }
    int64_t index = 0;
    for (int i = 0; i < N; i++) {
      const int64_t extent = _resultShape[i];
      const int64_t component = coord[i];
      if (extent < 0) {
        throw std::invalid_argument("workspace extent cannot be negative");
      }
      if (component < 0 || component >= extent) {
        throw std::out_of_range("workspace coordinate is out of range");
      }
      if (i == 0) {
        index = component;
        continue;
      }
      if (index >
          (std::numeric_limits<int64_t>::max() - component) / extent) {
        throw std::length_error("workspace coordinate flattening overflow");
      }
      index = index * extent + component;
    }

    auto existingCoordIt = _existingCoords.find(index);
    if (existingCoordIt != _existingCoords.end()) {
      _entries[existingCoordIt->second].value += value;
      return;
    }

    Entry entry;
    std::copy(coord.begin(), coord.end(), entry.coords.begin());
    entry.value = value;
    _entries.push_back(entry);

    _existingCoords[index] = _entries.size() - 1;
  }

  void sort() {
    _sortedIndices.resize(_entries.size());
    std::iota(_sortedIndices.begin(), _sortedIndices.end(), 0);

    auto radixComparator = [this](size_t a, size_t b) {
      for (int i = 0; i < N; i++) {
        if (_entries[a].coords[i] != _entries[b].coords[i]) {
          return _entries[a].coords[i] < _entries[b].coords[i];
        }
      }
      return false;
    };
    std::sort(_sortedIndices.begin(), _sortedIndices.end(), radixComparator);
  }

  class iterator {
    size_t _index;
    std::vector<Entry>& _entries;
    std::vector<size_t>* _sortedIndices;

   public:
    iterator(size_t index, std::vector<Entry>& entries,
             std::vector<size_t>* sortedIndices)
        : _index(index), _entries(entries), _sortedIndices(sortedIndices) {}

    iterator& operator++() {
      _index++;
      return *this;
    }

    bool operator!=(const iterator& other) const {
      return _index != other._index;
    }

    std::pair<std::vector<int64_t>, T> operator*() const {
      size_t sortedIndex = (*_sortedIndices)[_index];
      std::vector<int64_t> coord(_entries[sortedIndex].coords.begin(),
                                 _entries[sortedIndex].coords.end());
      return {coord, _entries[sortedIndex].value};
    }
  };

  iterator begin() {
    return iterator(0, _entries, &_sortedIndices);
  }

  iterator end() {
    return iterator(_entries.size(), _entries, &_sortedIndices);
  }

  int64_t size() const { return static_cast<int64_t>(_entries.size()); }

  int64_t capacity() const { return static_cast<int64_t>(_entries.capacity()); }
};


// ####################################
// ====== END ==== COO WKSP IMPL ======
// ####################################

#undef SCORCH_FORCE_INLINE
#undef SCORCH_RESTRICT
#undef SCORCH_SUPPORT_UNLIKELY

#endif  // SCORCH_KERNEL_SUPPORT_H
