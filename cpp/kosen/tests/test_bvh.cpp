// BVH closest hits against brute force on random triangle soups and a tube.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "kosen/bvh.hpp"

using namespace kosen;

static int failures = 0;
#define CHECK(c)                                              \
  do {                                                        \
    if (!(c)) {                                               \
      std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++failures;                                             \
    }                                                         \
  } while (0)

static ClosestHit brute(const std::vector<Triangle>& tris, const Ray& r) {
  ClosestHit best;
  for (std::size_t i = 0; i < tris.size(); ++i) {
    auto h = intersect(r, tris[i]);
    if (h && h->t < best.t) best = ClosestHit{h->t, static_cast<std::int64_t>(i), h->u, h->v};
  }
  return best;
}

int main() {
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  // Parallel rays on slab boundaries, including 0 * infinity.
  const Box left{{0, 0, 0}, {1, 1, 1}}, right{{1, 0, 0}, {2, 1, 1}};
  const double inf = std::numeric_limits<double>::infinity();
  for (double x : {-1., 0., 1., 2., 3.}) {
    for (double dx : {-inf, inf, 1., -1.}) {
      Vec3 origin{x, .5, 2}, inv{dx, inf, -1};
      const auto pair = children(left, right, origin, inv, 0, 2);
      CHECK(pair[0] == hit_box(left, origin, inv, 0, 2));
      CHECK(pair[1] == hit_box(right, origin, inv, 0, 2));
    }
  }
  // random soup
  std::vector<Triangle> tris;
  for (int i = 0; i < 3000; ++i) {
    Vec3 c{U(rng), U(rng), U(rng)};
    auto p = [&] { return c + 0.05 * Vec3{U(rng), U(rng), U(rng)}; };
    tris.push_back({p(), p(), p()});
  }
  BVH bvh(tris);
  int hits = 0;
  for (int k = 0; k < 20000; ++k) {
    Ray r{{U(rng) * 1.5, U(rng) * 1.5, U(rng) * 1.5}, {U(rng), U(rng), U(rng)}};
    auto a = bvh.closest(r);
    auto b = brute(tris, r);
    CHECK(a.tri == b.tri);
    if (b.tri >= 0) {
      ++hits;
      CHECK(std::fabs(a.t - b.t) < 1e-12);
    }
  }
  CHECK(hits > 1000);

  // tube of radius 1 along z, rays from the axis: every ray hits at t = 1/|d_perp|
  std::vector<Triangle> tube;
  const int nphi = 64, nz = 200;
  for (int i = 0; i < nz; ++i)
    for (int j = 0; j < nphi; ++j) {
      double z0 = i * 0.1, z1 = (i + 1) * 0.1;
      double p0 = 2 * M_PI * j / nphi, p1 = 2 * M_PI * (j + 1) / nphi;
      Vec3 a{std::cos(p0), std::sin(p0), z0}, b{std::cos(p1), std::sin(p1), z0};
      Vec3 c{std::cos(p1), std::sin(p1), z1}, d{std::cos(p0), std::sin(p0), z1};
      tube.push_back({a, b, c});
      tube.push_back({a, c, d});
    }
  BVH tb(tube);
  for (int k = 0; k < 5000; ++k) {
    double phi = 2 * M_PI * (k + 0.5) / 5000;
    Ray r{{0, 0, 10.0}, {std::cos(phi), std::sin(phi), 0.01}};
    auto h = tb.closest(r);
    CHECK(h.tri >= 0);
    // polygon radius between cos(pi/nphi) and 1
    CHECK(h.t > std::cos(M_PI / nphi) - 1e-12 && h.t < 1.0 + 1e-12);
    // skip the hit triangle: the next hit is farther or none
    auto h2 = tb.closest(r, 1e-12, 1e300, h.tri);
    CHECK(h2.tri != h.tri);
  }
  if (failures == 0) std::printf("test_bvh: all passed (%d hits)\n", hits);
  return failures == 0 ? 0 : 1;
}
