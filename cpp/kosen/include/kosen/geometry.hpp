// Basic geometry for the Kosen ray tracer.
#pragma once

#include <cmath>
#include <optional>

namespace kosen {

struct Vec3 {
  double x = 0, y = 0, z = 0;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(double s, Vec3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm(Vec3 a) { return std::sqrt(dot(a, a)); }

struct Ray {
  Vec3 origin;
  Vec3 dir;  // need not be normalised; t is in units of |dir|
};

struct Triangle {
  Vec3 a, b, c;
};

struct Hit {
  double t;     // distance along the ray in units of |dir|
  double u, v;  // barycentric coordinates of the hit (weights of b and c)
};

// Moller-Trumbore ray/triangle intersection. Returns the hit with t > t_min.
// The barycentric bounds have a small tolerance so that rays through an
// edge shared by two triangles are not lost to rounding.
constexpr double kEdgeTol = 1e-12;
inline std::optional<Hit> intersect(const Ray& ray, const Triangle& tri,
                                    double t_min = 1e-12) {
  const Vec3 e1 = tri.b - tri.a;
  const Vec3 e2 = tri.c - tri.a;
  const Vec3 p = cross(ray.dir, e2);
  const double det = dot(e1, p);
  if (std::fabs(det) < 1e-300) return std::nullopt;  // parallel
  const double inv = 1.0 / det;
  const Vec3 s = ray.origin - tri.a;
  const double u = dot(s, p) * inv;
  if (u < -kEdgeTol || u > 1.0 + kEdgeTol) return std::nullopt;
  const Vec3 q = cross(s, e1);
  const double v = dot(ray.dir, q) * inv;
  if (v < -kEdgeTol || u + v > 1.0 + kEdgeTol) return std::nullopt;
  const double t = dot(e2, q) * inv;
  if (t <= t_min) return std::nullopt;
  return Hit{t, u, v};
}

}  // namespace kosen
