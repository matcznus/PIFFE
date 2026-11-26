#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
// Combinatorial rank/unrank supplies deterministic state indices without
// storing a hash table of auxiliary histories.
namespace dyson::detail {
using Index = std::uint32_t;
inline constexpr Index none = std::numeric_limits<Index>::max();
using PackedKey = std::vector<std::uint16_t>;
// Each interval stores three four-bit branch-occupancy fields: left, mid, right.
// There is no limit on the number of intervals imposed by this local encoding.
struct Symbol {
    std::uint16_t code;
    unsigned count, degree;
};
inline constexpr std::array<Symbol, 18> symbols = {{{0, 0, 0},
                                                    {16, 1, 0},
                                                    {64, 1, 0},
                                                    {32, 2, 1},
                                                    {80, 2, 1},
                                                    {128, 2, 1},
                                                    {48, 3, 2},
                                                    {96, 3, 2},
                                                    {144, 3, 2},
                                                    {192, 3, 2},
                                                    {256, 1, 2},
                                                    {1024, 1, 2},
                                                    {1, 1, 2},
                                                    {257, 2, 2},
                                                    {1025, 2, 2},
                                                    {4, 1, 2},
                                                    {260, 2, 2},
                                                    {1028, 2, 2}}};
inline const auto symbol_index = [] {
    std::array<signed char, 1029> lut{};
    lut.fill(-1);
    for (unsigned j = 0; j < symbols.size(); ++j)
        lut[symbols[j].code] = static_cast<signed char>(j);
    return lut;
}();
enum class Kind { persistent, first_zero, second_zero, first_one, left_zero };
class Space {
    std::size_t cap_ = 0, old_cap_ = 0, double_cap_ = 0;
    unsigned degree_ = 0;
    bool oldest_zero_ = false;
    Kind kind_ = Kind::persistent;
    std::vector<Index> suffix_;
    std::vector<std::array<Index, 18>> prefix_;
    std::size_t cell(std::size_t pos, std::size_t b, unsigned q) const {
        return (pos * (cap_ + 1) + b) * (degree_ + 1) + q;
    }
    unsigned cost(std::size_t pos, unsigned id) const {
        return kind_ != Kind::persistent && pos + 1 == slots ? 0 : symbols[id].degree;
    }
    bool allowed(std::size_t pos, std::size_t b, unsigned q, unsigned id) const {
        const auto &s = symbols[id];
        if (s.count > b || cost(pos, id) > q || (oldest_zero_ && pos == 0 && id))
            return false;
        if (kind_ == Kind::persistent || pos + 1 != slots)
            return true;
        const auto used = cap_ - b; // old vertices, before consuming the newest symbol
        if (kind_ == Kind::second_zero) {
            if (id == 0)
                return used <= old_cap_;
            if (id == 1 || id == 2)
                return old_cap_ > 0 && used < old_cap_;
            return id >= 3 && id <= 5 && used <= double_cap_;
        }
        if (kind_ == Kind::first_one) {
            if (id == 0)
                return slots > 1 && used <= double_cap_;
            return (id == 1 || id == 2) && used <= old_cap_;
        }
        if (id == 0)
            return old_cap_ > 0 && used < old_cap_;
        const bool opening =
            kind_ == Kind::left_zero ? (id == 12 || id == 15) : (id == 1 || id == 2);
        return opening && used <= old_cap_;
    }

  public:
    std::size_t slots = 0, count = 1;
    Space() = default;
    Space(std::size_t n, unsigned q, std::size_t max_open, bool expire, Kind kind,
          std::size_t limit, bool literal_cap = false)
        : degree_(q), oldest_zero_(expire), kind_(kind), slots(n) {
        if (!n || n > (none - 2) / 24)
            throw std::invalid_argument("Invalid or excessive memory window");
        const auto old = n - 1;
        const bool bounded = max_open || literal_cap;
        if (kind == Kind::persistent)
            cap_ = std::min(bounded ? max_open : n + q, n + q);
        else {
            degree_ = kind == Kind::first_one ? 1 : 0;
            const auto maximum = old + (kind == Kind::first_one && old > 0);
            old_cap_ = std::min(bounded ? max_open : maximum, maximum);
            cap_ = old_cap_ + (kind == Kind::second_zero ? 2 : 1);
            if (bounded)
                cap_ = std::min(cap_, max_open + 1);
            const auto below = max_open ? max_open - 1 : 0;
            double_cap_ = kind == Kind::first_one ? std::min(bounded ? below : old, old)
                                                  : std::min(old_cap_, bounded ? below : old_cap_);
        }
        const auto rows = (slots + 1) * (cap_ + 1) * (degree_ + 1);
        if (rows / (slots + 1) / (degree_ + 1) != cap_ + 1)
            throw std::length_error("Rank table size overflow");
        suffix_.assign(rows, 0);
        for (std::size_t b = 0; b <= cap_; ++b)
            for (unsigned d = 0; d <= degree_; ++d)
                suffix_[cell(slots, b, d)] = 1;
        for (std::size_t j = slots; j-- > 0;)
            for (std::size_t b = 0; b <= cap_; ++b)
                for (unsigned d = 0; d <= degree_; ++d) {
                    std::uint64_t total = 0;
                    for (unsigned id = 0; id < symbols.size(); ++id)
                        if (allowed(j, b, d, id))
                            total = std::min<std::uint64_t>(
                                none,
                                total +
                                    suffix_[cell(j + 1, b - symbols[id].count, d - cost(j, id))]);
                    suffix_[cell(j, b, d)] = static_cast<Index>(total);
                }
        count = suffix_[cell(0, cap_, degree_)];
        if (count > limit || count >= none)
            throw std::runtime_error("State limit exceeded while building cached topology");
        // Precomputed offsets turn rank() into one table lookup per interval.
        prefix_.resize(rows);
        for (std::size_t j = 0; j < slots; ++j)
            for (std::size_t b = 0; b <= cap_; ++b)
                for (unsigned d = 0; d <= degree_; ++d) {
                    auto &p = prefix_[cell(j, b, d)];
                    p.fill(none);
                    std::uint64_t total = 0;
                    for (unsigned id = 0; id < symbols.size(); ++id)
                        if (allowed(j, b, d, id)) {
                            p[id] = static_cast<Index>(total);
                            total = std::min<std::uint64_t>(
                                none,
                                total +
                                    suffix_[cell(j + 1, b - symbols[id].count, d - cost(j, id))]);
                        }
                }
    }
    Index find(const PackedKey &key) const {
        if (key.size() != slots)
            return none;
        std::uint64_t rank = 0;
        auto b = cap_;
        auto q = degree_;
        for (std::size_t j = 0; j < slots; ++j) {
            const auto v = key[j];
            if (v >= symbol_index.size() || symbol_index[v] < 0)
                return none;
            const unsigned id = static_cast<unsigned>(symbol_index[v]);
            const auto offset = prefix_[cell(j, b, q)][id];
            if (offset == none)
                return none;
            rank += offset;
            if (rank >= count)
                return none;
            b -= symbols[id].count;
            q -= cost(j, id);
        }
        return static_cast<Index>(rank);
    }
    void key(std::size_t rank, PackedKey &key) const {
        key.resize(slots);
        auto b = cap_;
        auto q = degree_;
        for (std::size_t j = 0; j < slots; ++j)
            for (unsigned id = 0; id < symbols.size(); ++id) {
                if (prefix_[cell(j, b, q)][id] == none)
                    continue;
                const auto ways = suffix_[cell(j + 1, b - symbols[id].count, q - cost(j, id))];
                if (rank < ways) {
                    key[j] = symbols[id].code;
                    b -= symbols[id].count;
                    q -= cost(j, id);
                    break;
                }
                rank -= ways;
            }
    }
    std::size_t bytes() const {
        return suffix_.capacity() * sizeof(Index) + prefix_.capacity() * sizeof(prefix_[0]);
    }
};
} // namespace dyson::detail
