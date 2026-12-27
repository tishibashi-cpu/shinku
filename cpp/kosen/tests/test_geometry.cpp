#include <cmath>
#include <cstdio>

#include "kosen/geometry.hpp"

using namespace kosen;

static int failures = 0;
#define CHECK(cond)                                              \
  do {                                                           \
    if (!(cond)) {                                               \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                \
    }                                                            \
  } while (0)

int main() {
  const Triangle tri{{0, 0, 1}, {1, 0, 1}, {0, 1, 1}};

  // Straight hit inside the triangle.
  auto h = intersect({{0.2, 0.3, 0}, {0, 0, 1}}, tri);
  CHECK(h && std::fabs(h->t - 1.0) < 1e-14);
  CHECK(h && std::fabs(h->u - 0.2) < 1e-14 && std::fabs(h->v - 0.3) < 1e-14);

  // Outside the triangle, behind the origin, and parallel: no hit.
  CHECK(!intersect({{0.8, 0.8, 0}, {0, 0, 1}}, tri));
  CHECK(!intersect({{0.2, 0.3, 2}, {0, 0, 1}}, tri));
  CHECK(!intersect({{0.2, 0.3, 0}, {1, 0, 0}}, tri));

  // Grazing ray, as SR photons are: 1 mrad onto a wall 10 mm away.
  const Triangle wall{{-1, 0.01, 0}, {100, 0.01, 0}, {-1, 0.01, 100}};
  auto g = intersect({{0, 0, 1}, {1, 1e-3, 0}}, wall);
  CHECK(g && std::fabs(g->t - 10.0) < 1e-9);

  if (failures == 0) std::printf("all geometry tests passed\n");
  return failures == 0 ? 0 : 1;
}
