// Minimal stand-in for boost::dynamic_bitset, used ONLY when the system has no
// Boost headers (the Makefile adds -Ithird_party/compat in that case). It
// covers exactly what GitHub NSG's index_nsg.cpp uses: construction with
// {size, 0}, operator[] read/write and reset(). Same semantics, no algorithm
// change.
#pragma once
#include <cstddef>
#include <vector>
namespace boost {
template <typename Block = unsigned long>
class dynamic_bitset {
    std::vector<bool> b_;
public:
    dynamic_bitset() = default;
    dynamic_bitset(std::size_t n, unsigned long v) : b_(n, false) { if (n && (v & 1)) b_[0] = true; }
    std::vector<bool>::reference operator[](std::size_t i) { return b_[i]; }
    bool operator[](std::size_t i) const { return b_[i]; }
    dynamic_bitset& reset() { std::fill(b_.begin(), b_.end(), false); return *this; }
    std::size_t size() const { return b_.size(); }
};
}  // namespace boost
