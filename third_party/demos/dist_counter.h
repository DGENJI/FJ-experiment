/*
 * dist_counter.h -- a single global counter of distance computations.
 *
 * Latency alone cannot separate "this method visits fewer nodes" from "this
 * method's inner loop is cheaper", and the three graph families here differ in
 * both. Counting distance evaluations gives the hardware-independent half of
 * that comparison, which is what makes numbers from different machines (or from
 * a contended run) still worth something.
 *
 * Every timed search in this study is single-threaded, so a plain global is
 * correct and costs one increment on an already-hot cache line. Reset it before
 * a run, read it after:
 *     distc::reset();  ...search...;  size_t n = distc::count();
 */

#pragma once

#include <cstddef>

namespace distc {

inline size_t& counter() {
    static size_t c = 0;
    return c;
}
inline void reset() { counter() = 0; }
inline size_t count() { return counter(); }
inline void tick() { ++counter(); }

} // namespace distc
