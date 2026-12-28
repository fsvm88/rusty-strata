// include/strata/kernels/validate.h - argument validation for the C ABI (`kernels.hip`, `blas.hip`).
//
// Every `extern "C"` entry point is a public boundary: the Rust `Hip` wrappers validate their own arguments (S11-R011),
// but the ABI can be called by anything (a future embedder, a test, a symbol-level caller), and a corrupt GGUF can
// produce shapes that only show up here. These checks are the last gate before a launch or a size computation, so a
// bad value is a typed error instead of a device read/write past an allocation.
//
// A failure returns one of the codes below (2001..2011). They are NOT `hipError_t` values: `strata_hip_error_string`
// maps them to their text, and the Rust side maps the whole range to `HipError::Invalid` with the operation name, so a
// failure reads "HIP <op> failed (2004): invalid argument: ..." and the pair (op, code) pinpoints the call site.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::validate {

/// A library failure carried as a value: `code` is the HIP error or one of the validation codes below. Launch helpers
/// throw it and the C entry points translate it to their return code instead of terminating the process.
struct HipFailure {
    int code;
};

// The rejection classes. Each is stable: the Rust `HipError` text and the docs table use these numbers.
constexpr int kNull = 2001;         // a required pointer is null
constexpr int kPositive = 2002;     // a count or dimension must be at least 1
constexpr int kNonNegative = 2003;  // a count, offset or position must not be negative
constexpr int kRange = 2004;        // an argument is outside its documented range
constexpr int kOverflow = 2005;     // a size or index computation overflows
constexpr int kStride = 2006;       // a stride does not cover its rows
constexpr int kKind = 2007;         // an unknown weight type, cache format or selector
constexpr int kAlignment = 2008;    // a row is not a whole number of quantization blocks
constexpr int kShape = 2009;        // a shape relation between arguments is broken
constexpr int kIndex = 2010;        // an index or id is outside its table
constexpr int kBuffer = 2011;       // a byte count does not match the shape

/// A count or dimension that must be at least 1.
constexpr bool positive(int v) { return v > 0; }

/// A count, offset or position that may be zero but not negative.
constexpr bool non_negative(int v) { return v >= 0; }

/// `lo <= v <= hi`.
constexpr bool within(int v, int lo, int hi) { return v >= lo && v <= hi; }

/// `a * b` fits in `size_t`.
constexpr bool product_fits(std::size_t a, std::size_t b) {
    return a == 0 || b <= static_cast<std::size_t>(-1) / a;
}

/// `a + b` fits in `size_t`.
constexpr bool sum_fits(std::size_t a, std::size_t b) {
    return b <= static_cast<std::size_t>(-1) - a;
}

/// A value that must fit the kernels' `int` arguments.
constexpr bool fits_int(std::size_t v) {
    return v <= static_cast<std::size_t>(0x7fffffff);
}

/// A cache format selector: 0..=3 is the f32 cache with rounding on append (f32, f16, int8, q4), 10..=13 a packed cache
/// (`Buffer::store_mode`/`read_mode` in `kvfmt.rs`; packed code `c` = `10 + c`).
constexpr bool kv_format(int fmt) {
    return within(fmt, 0, 3) || within(fmt, 10, 13);
}

}  // namespace strata::validate

/// Returns `code` from the enclosing C entry point when `cond` is false.
#define STRATA_REQUIRE(cond, code)  \
    do {                            \
        if (!(cond)) return (code); \
    } while (0)
