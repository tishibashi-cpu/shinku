// Scene: mesh instances against a mesh built in the global frame, and
// perforated plates against independent checks (convex holes: a ray passes
// a hole if it enters and leaves the plate inside the same hole) and the
// analytic direct transmission of a cylindrical hole.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "kosen/scene.hpp"

using namespace kosen;

static int failures = 0;
#define CHECK(c)                                                 \
  do {                                                           \
    if (!(c)) {                                                  \
      std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++failures;                                                \
    }                                                            \
  } while (0)

static Frame random_frame(std::mt19937_64& rng) {
  std::normal_distribution<double> N(0.0, 1.0);
  Vec3 a{N(rng), N(rng), N(rng)}, b{N(rng), N(rng), N(rng)};
  Vec3 ex = (1.0 / norm(a)) * a;
  Vec3 ey = b - dot(b, ex) * ex;
  ey = (1.0 / norm(ey)) * ey;
  return Frame{{N(rng), N(rng), N(rng)}, ex, ey, cross(ex, ey)};
}

int main() {
  std::mt19937_64 rng(2024);
  std::uniform_real_distribution<double> U(-1.0, 1.0), U01(0.0, 1.0);

  // --- mesh instances ---------------------------------------------------
  std::vector<Triangle> soup;
  for (int i = 0; i < 500; ++i) {
    Vec3 c{U(rng), U(rng), U(rng)};
    auto p = [&] { return c + 0.1 * Vec3{U(rng), U(rng), U(rng)}; };
    soup.push_back({p(), p(), p()});
  }
  Scene sc;
  const int part = sc.add_part(soup, std::vector<std::int32_t>(soup.size(), 7));
  Frame f1 = random_frame(rng), f2 = random_frame(rng);
  sc.add_instance(part, f1);
  sc.add_instance(part, f2);
  sc.build();
  std::vector<Triangle> global;
  for (const Frame* f : {&f1, &f2})
    for (const auto& t : soup) global.push_back({f->to_global(t.a), f->to_global(t.b), f->to_global(t.c)});
  BVH ref(global);
  int nhit = 0;
  for (int k = 0; k < 20000; ++k) {
    Ray r{{2 * U(rng), 2 * U(rng), 2 * U(rng)}, {U(rng), U(rng), U(rng)}};
    auto a = sc.closest(r);
    auto b = ref.closest(r);
    CHECK((a.object >= 0) == (b.tri >= 0));
    if (b.tri >= 0 && a.object >= 0) {
      ++nhit;
      CHECK(a.object * 500 + a.prim == b.tri);
      CHECK(std::fabs(a.t - b.t) < 1e-9);
      CHECK(a.tag == 7);
      CHECK(dot(a.normal, r.dir) < 0);
    }
  }
  CHECK(nhit > 1000);

  // --- perforated plates: entry/exit test for convex holes --------------
  for (int shape : {kCircle, kSlot, kRectangle}) {
    PerforatedPlate pl;
    pl.lu = 0.1;
    pl.lv = 0.03;
    pl.thick = 0.002;
    HoleArray h;
    h.shape = shape;
    h.u0 = 0.01;
    h.v0 = 0.01;
    h.pu = 0.012;
    h.pv = 0.01;
    h.nu = 7;
    h.nv = 2;
    h.a = shape == kSlot ? 0.002 : 0.004;
    h.b = shape == kCircle ? 0.0 : 0.003;
    pl.holes.push_back(h);
    pl.frame = random_frame(rng);
    Scene ps;
    ps.add_plate(pl, 1, 2);
    ps.build();
    auto hole_of = [&](double u, double v) {
      for (int i = 0; i < h.nu; ++i)
        for (int j = 0; j < h.nv; ++j) {
          const double du = u - (h.u0 + i * h.pu), dv = v - (h.v0 + j * h.pv);
          bool in;
          if (shape == kCircle) in = std::hypot(du, dv) < h.a;
          else if (shape == kSlot) in = std::hypot(std::max(std::fabs(du) - h.a, 0.0), dv) < h.b;
          else in = std::fabs(du) < h.a && std::fabs(dv) < h.b;
          if (in) return i * 100 + j;
        }
      return -1;
    };
    int n_pass = 0, n_face = 0, n_wall = 0;
    for (int k = 0; k < 200000; ++k) {
      // start above the face w = 0 inside the plate outline, mostly towards +w
      Vec3 o{0.005 + 0.09 * U01(rng), 0.005 + 0.02 * U01(rng), -0.001};
      Vec3 d{0.4 * U(rng), 0.4 * U(rng), 1.0};
      const double t0 = (0 - o.z) / d.z, t1 = (pl.thick - o.z) / d.z;
      const double ui = o.x + t0 * d.x, vi = o.y + t0 * d.y;
      const double ue = o.x + t1 * d.x, ve = o.y + t1 * d.y;
      const int hi = hole_of(ui, vi), he = hole_of(ue, ve);
      Ray r{pl.frame.to_global(o), pl.frame.dir_to_global(d)};
      auto s = ps.closest(r);
      if (hi < 0) {
        CHECK(s.object == 0 && s.prim == 0 && std::fabs(s.t - t0) < 1e-12 && s.tag == 1);
        ++n_face;
      } else if (hi == he) {
        CHECK(s.object == -1);
        ++n_pass;
      } else {
        CHECK(s.object == 0 && s.prim == 2 && s.tag == 2 && s.t > t0 && s.t < t1);
        if (s.object == 0) {
          // the hit lies on the hole boundary, normal against the ray
          const Vec3 q = pl.frame.to_local(r.origin + s.t * r.dir);
          CHECK(std::fabs(q.x - s.u) < 1e-12);
          CHECK(dot(s.normal, r.dir) < 0);
          ++n_wall;
        }
      }
    }
    CHECK(n_pass > 1000 && n_face > 1000 && n_wall > 1000);
  }

  // --- direct transmission of a cylindrical hole, cosine incidence -------
  for (double x : {0.5, 1.0, 2.0}) {  // x = thickness / radius
    PerforatedPlate pl;
    pl.lu = pl.lv = 2.0;
    pl.thick = x;
    HoleArray h;
    h.u0 = h.v0 = 1.0;
    h.pu = h.pv = 2.0;
    h.nu = h.nv = 1;
    h.a = 1.0;
    pl.holes.push_back(h);
    Scene ps;
    ps.add_plate(pl, 0, 0);
    ps.build();
    const int n = 400000;
    int pass = 0;
    for (int k = 0; k < n; ++k) {
      const double r = std::sqrt(U01(rng)), ph = 2 * M_PI * U01(rng);
      const double ct = std::sqrt(U01(rng)), st = std::sqrt(1 - ct * ct), a = 2 * M_PI * U01(rng);
      Ray ray{{1.0 + r * std::cos(ph), 1.0 + r * std::sin(ph), -1e-9},
              {st * std::cos(a), st * std::sin(a), ct}};
      if (ps.closest(ray).object < 0) ++pass;
    }
    const double w = 1 + x * x / 2 - x / 2 * std::sqrt(x * x + 4);
    const double got = double(pass) / n;
    CHECK(std::fabs(got - w) < 4 * std::sqrt(w * (1 - w) / n));
    std::printf("  hole L/R = %.1f: transmission %.4f, analytic %.4f\n", x, got, w);
  }

  if (failures == 0) std::printf("test_scene: all passed (%d instance hits)\n", nhit);
  return failures == 0 ? 0 : 1;
}
