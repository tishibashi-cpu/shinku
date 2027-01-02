// Bounding volume hierarchies: BoxTree over boxes of any primitives, and BVH
// over a triangle mesh, for closest-hit ray queries.
//
// Build: binned surface area heuristic (SAH) on box centres.
// Query: iterative traversal, nearer child first.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "kosen/geometry.hpp"

namespace kosen {

struct Box {
  Vec3 lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::infinity()};
  Vec3 hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()};
  void grow(const Vec3& p) {
    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
  }
  void grow(const Box& b) {
    grow(b.lo);
    grow(b.hi);
  }
  // Relative chance that a ray meets the box. For rays of all directions it is
  // the surface; synchrotron light runs close to the horizontal plane (x, y),
  // which seldom crosses the faces normal to z. Only the speed depends on this:
  // with equal weights the strips of a chamber wall, stacked in z, are not
  // separated and a ray in a ring can cost ten times more.
  double cost() const {
    const Vec3 d = hi - lo;
    if (d.x < 0) return 0.0;
    return 0.1 * d.x * d.y + d.y * d.z + d.z * d.x;
  }
};

inline double axis(const Vec3& v, int a) { return a == 0 ? v.x : (a == 1 ? v.y : v.z); }

// Slab test; returns the entry distance or +inf if the ray misses within [t0, t1].
inline double hit_box(const Box& b, const Vec3& o, const Vec3& inv, double t0, double t1) {
  for (int a = 0; a < 3; ++a) {
    double ta = (axis(b.lo, a) - axis(o, a)) * axis(inv, a);
    double tb = (axis(b.hi, a) - axis(o, a)) * axis(inv, a);
    if (ta > tb) std::swap(ta, tb);
    // NaN (0 * inf) from a ray in the slab plane: keep the interval
    if (ta == ta) t0 = std::max(t0, ta);
    if (tb == tb) t1 = std::min(t1, tb);
    if (t0 > t1) return std::numeric_limits<double>::infinity();
  }
  return t0;
}

// Intersect both children at once. Ordered comparisons ignore NaN slab
// endpoints exactly as hit_box does for a ray in a boundary plane.
inline std::array<double, 2> children(const Box& l, const Box& r, const Vec3& o,
                                      const Vec3& inv, double t0, double t1) {
#if (defined(__clang__) || defined(__GNUC__)) && (defined(__aarch64__) || defined(__SSE2__)) && defined(KOSEN_SIMD_BOXES)
  using Pair = double __attribute__((vector_size(16)));
  Pair near_t{t0, t0}, far_t{t1, t1};
  for (int a = 0; a < 3; ++a) {
    const Pair lo{axis(l.lo, a), axis(r.lo, a)};
    const Pair hi{axis(l.hi, a), axis(r.hi, a)};
    const Pair x = (lo - axis(o, a)) * axis(inv, a);
    const Pair y = (hi - axis(o, a)) * axis(inv, a);
    const Pair first = x > y ? y : x;
    const Pair last = x > y ? x : y;
    near_t = first > near_t ? first : near_t;
    far_t = last < far_t ? last : far_t;
  }
  const double inf = std::numeric_limits<double>::infinity();
  return {near_t[0] > far_t[0] ? inf : near_t[0], near_t[1] > far_t[1] ? inf : near_t[1]};
#else
  return {hit_box(l, o, inv, t0, t1), hit_box(r, o, inv, t0, t1)};
#endif
}

struct ClosestHit {
  double t = std::numeric_limits<double>::infinity();
  std::int64_t tri = -1;  // -1: no hit
  double u = 0, v = 0;
};

// Hierarchy of axis-aligned boxes over primitives given by their bounding
// boxes. Build: binned surface area heuristic (SAH) on the box centres.
// `closest` visits the leaves nearer-first and lets a callback test the
// primitives; the callback shrinks t_best when it finds a closer hit.
class BoxTree {
 public:
  BoxTree() = default;

  explicit BoxTree(std::vector<Box> boxes, int leaf_size = 4) : boxes_(std::move(boxes)) {
    const std::size_t n = boxes_.size();
    order_.resize(n);
    cent_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      order_[i] = static_cast<std::int64_t>(i);
      cent_[i] = 0.5 * (boxes_[i].lo + boxes_[i].hi);
    }
    nodes_.reserve(2 * n + 1);
    if (n > 0) build(0, n, leaf_size);
    // only needed while building (72 bytes per primitive)
    std::vector<Box>().swap(boxes_);
    std::vector<Vec3>().swap(cent_);
    nodes_.shrink_to_fit();
  }

  std::size_t size() const { return order_.size(); }
  std::size_t node_count() const { return nodes_.size(); }
  Box bounds() const { return nodes_.empty() ? Box{} : nodes_[0].box; }

  // test(prim, t_best) is called for every primitive in a leaf the ray
  // reaches before t_best; it may lower t_best.
  template <class Test>
  void closest(const Ray& ray, double t_min, double& t_best, Test&& test) const {
    if (nodes_.empty()) return;
    const Vec3 inv{1.0 / ray.dir.x, 1.0 / ray.dir.y, 1.0 / ray.dir.z};
    // depth <= kMaxSahDepth + log2(n) + 1, so 256 entries suffice
    struct Visit { std::int32_t node; double entry; };
    std::array<Visit, 256> stack;
    int sp = 0;
    const double root = hit_box(nodes_[0].box, ray.origin, inv, t_min, t_best);
    if (root == std::numeric_limits<double>::infinity()) return;
    stack[sp++] = {0, root};
    while (sp > 0) {
      const Visit visit = stack[--sp];
      // Only the upper bound can shrink since this box was tested.
      if (visit.entry > t_best) continue;
      const Node& nd = nodes_[visit.node];
      if (nd.count > 0) {
        for (std::int32_t k = 0; k < nd.count; ++k) test(order_[nd.first + k], t_best);
      } else {
        const std::int32_t l = nd.left, r = nd.left + 1;
        const auto distances = children(nodes_[l].box, nodes_[r].box, ray.origin, inv, t_min, t_best);
        const double tl = distances[0], tr = distances[1];
        // push the farther child first so the nearer one is visited first
        if (tl <= tr) {
          if (tr < t_best) stack[sp++] = {r, tr};
          if (tl < t_best) stack[sp++] = {l, tl};
        } else {
          if (tl < t_best) stack[sp++] = {l, tl};
          if (tr < t_best) stack[sp++] = {r, tr};
        }
      }
    }
  }

  // Depth-first GPU layout. The escape link skips an entire missed subtree.
  void pack(float* dst, std::int64_t* indices) const {
    std::copy(order_.begin(), order_.end(), indices);
    std::size_t next = 0;
    auto visit = [&](auto& self, int id) -> void {
      const auto& n = nodes_[id];
      float* row = dst + 9 * next++;
      for (int k=0; k<3; ++k) {
        row[k] = axis(n.box.lo, k);
        row[k+3] = axis(n.box.hi, k);
      }
      row[6] = n.first;
      row[7] = n.count;
      if (!n.count) { self(self, n.left); self(self, n.left+1); }
      row[8] = next;
    };
    if (!nodes_.empty()) visit(visit, 0);
  }

 private:
  struct Node {
    Box box;
    std::int32_t left = -1;   // index of the left child (right = left + 1)
    std::int32_t count = 0;   // > 0: leaf with `count` primitives from `first`
    std::int64_t first = 0;
  };

  void build(std::size_t first, std::size_t last, int leaf_size) {
    // iterative over a work list to avoid deep recursion
    struct Item {
      std::int32_t node;
      std::size_t first, last;
      int depth;
    };
    nodes_.push_back(Node{});
    std::vector<Item> work{{0, first, last, 0}};
    while (!work.empty()) {
      Item it = work.back();
      work.pop_back();
      Box box, cbox;
      for (std::size_t i = it.first; i < it.last; ++i) {
        box.grow(boxes_[order_[i]]);
        cbox.grow(cent_[order_[i]]);
      }
      nodes_[it.node].box = box;
      const std::size_t n = it.last - it.first;
      std::size_t mid = split(it.first, it.last, cbox, box, leaf_size, it.depth >= kMaxSahDepth);
      if (mid == it.first || mid == it.last) {
        nodes_[it.node].count = static_cast<std::int32_t>(n);
        nodes_[it.node].first = static_cast<std::int64_t>(it.first);
        continue;
      }
      const std::int32_t l = static_cast<std::int32_t>(nodes_.size());
      nodes_.push_back(Node{});
      nodes_.push_back(Node{});
      nodes_[it.node].left = l;
      work.push_back({l, it.first, mid, it.depth + 1});
      work.push_back({l + 1, mid, it.last, it.depth + 1});
    }
  }

  // Returns the split position, or `first` to make a leaf.
  std::size_t split(std::size_t first, std::size_t last, const Box& cbox, const Box& box,
                    int leaf_size, bool median_only) {
    const std::size_t n = last - first;
    if (n <= static_cast<std::size_t>(leaf_size)) return first;
    if (median_only) return median(first, last, cbox);
    constexpr int kBins = 16;
    double best_cost = std::numeric_limits<double>::infinity();
    int best_axis = -1, best_bin = -1;
    for (int a = 0; a < 3; ++a) {
      const double lo = axis(cbox.lo, a), hi = axis(cbox.hi, a);
      if (!(hi > lo)) continue;
      std::array<Box, kBins> bb;
      std::array<std::size_t, kBins> cnt{};
      const double scale = kBins / (hi - lo);
      for (std::size_t i = first; i < last; ++i) {
        int b = static_cast<int>((axis(cent_[order_[i]], a) - lo) * scale);
        b = std::clamp(b, 0, kBins - 1);
        bb[b].grow(boxes_[order_[i]]);
        ++cnt[b];
      }
      std::array<double, kBins> right_area{};
      std::array<std::size_t, kBins> right_cnt{};
      Box acc;
      std::size_t c = 0;
      for (int b = kBins - 1; b > 0; --b) {
        acc.grow(bb[b]);
        c += cnt[b];
        right_area[b] = acc.cost();
        right_cnt[b] = c;
      }
      acc = Box{};
      c = 0;
      for (int b = 0; b < kBins - 1; ++b) {
        acc.grow(bb[b]);
        c += cnt[b];
        const double cost = acc.cost() * c + right_area[b + 1] * right_cnt[b + 1];
        if (cost < best_cost) {
          best_cost = cost;
          best_axis = a;
          best_bin = b;
        }
      }
    }
    if (best_axis < 0 || best_cost >= box.cost() * n) {
      // no useful SAH split: median split on the longest axis
      return median(first, last, cbox);
    }
    const double lo = axis(cbox.lo, best_axis);
    const double scale = kBins / (axis(cbox.hi, best_axis) - lo);
    auto it = std::partition(order_.begin() + first, order_.begin() + last, [&](std::int64_t p) {
      int b = static_cast<int>((axis(cent_[p], best_axis) - lo) * scale);
      return std::clamp(b, 0, kBins - 1) <= best_bin;
    });
    return static_cast<std::size_t>(it - order_.begin());
  }

  std::size_t median(std::size_t first, std::size_t last, const Box& cbox) {
    const Vec3 d = cbox.hi - cbox.lo;
    const int a = (d.x >= d.y && d.x >= d.z) ? 0 : (d.y >= d.z ? 1 : 2);
    const std::size_t mid = first + (last - first) / 2;
    std::nth_element(order_.begin() + first, order_.begin() + mid, order_.begin() + last,
                     [&](std::int64_t p, std::int64_t q) {
                       return axis(cent_[p], a) < axis(cent_[q], a);
                     });
    return mid;
  }

  static constexpr int kMaxSahDepth = 64;
  std::vector<Box> boxes_;
  std::vector<std::int64_t> order_;
  std::vector<Vec3> cent_;
  std::vector<Node> nodes_;
};

// Triangle mesh with a BoxTree, for closest-hit ray queries.
class BVH {
 public:
  BVH() = default;

  BVH(std::vector<Triangle> tris, int leaf_size = 4) : tris_(std::move(tris)) {
    std::vector<Box> boxes(tris_.size());
    degenerate_.assign(tris_.size(), 0);
    for (std::size_t i = 0; i < tris_.size(); ++i) {
      boxes[i].grow(tris_[i].a);
      boxes[i].grow(tris_[i].b);
      boxes[i].grow(tris_[i].c);
      // margin for rounding: a ray through an edge must not miss both boxes
      const Vec3 &l = boxes[i].lo, &h = boxes[i].hi;
      const double pad = 1e-12 * (1.0 + std::max({-l.x, -l.y, -l.z, h.x, h.y, h.z}));
      boxes[i].lo = l - Vec3{pad, pad, pad};
      boxes[i].hi = h + Vec3{pad, pad, pad};
      // zero-area triangles (sin of the corner angle below 1e-10) are never
      // hit: rounding would give them arbitrary hits
      const Vec3 e1 = tris_[i].b - tris_[i].a, e2 = tris_[i].c - tris_[i].a;
      const Vec3 n = cross(e1, e2);
      degenerate_[i] = dot(n, n) <= 1e-20 * dot(e1, e1) * dot(e2, e2);
    }
    tree_ = BoxTree(std::move(boxes), leaf_size);
  }

  std::size_t size() const { return tris_.size(); }
  std::size_t node_count() const { return tree_.node_count(); }
  Box bounds() const { return tree_.bounds(); }
  void pack(float* dst, std::int64_t* indices) const { tree_.pack(dst, indices); }
  bool valid(std::size_t i) const { return !degenerate_[i]; }
  const Triangle& triangle(std::size_t i) const { return tris_[i]; }

  // Closest hit with t in (t_min, t_max); the triangle `skip` is ignored
  // (the one a reflected ray starts from).
  ClosestHit closest(const Ray& ray, double t_min = 1e-12,
                     double t_max = std::numeric_limits<double>::infinity(),
                     std::int64_t skip = -1) const {
    ClosestHit best;
    double t_best = t_max;
    tree_.closest(ray, t_min, t_best, [&](std::int64_t ti, double& tb) {
      if (ti == skip || degenerate_[ti]) return;
      auto h = intersect(ray, tris_[ti], t_min);
      if (h && h->t < tb) {
        tb = h->t;
        best = ClosestHit{h->t, ti, h->u, h->v};
      }
    });
    if (best.tri < 0) best.t = std::numeric_limits<double>::infinity();
    return best;
  }

 private:
  std::vector<Triangle> tris_;
  std::vector<char> degenerate_;
  BoxTree tree_;
};

}  // namespace kosen
