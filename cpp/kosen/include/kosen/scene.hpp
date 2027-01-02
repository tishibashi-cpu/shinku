// A scene of surfaces for ray queries: triangle meshes placed by rigid
// frames (instances, so that a part is stored once however often it is
// placed) and perforated plates whose holes are evaluated exactly at the hit
// point instead of being cut into triangles.
//
// Hit normals point to the side the ray came from (the vacuum side).
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "kosen/bvh.hpp"

namespace kosen {

// Rigid frame: global = o + x ex + y ey + z ez, with orthonormal axes.
struct Frame {
  Vec3 o{0, 0, 0}, ex{1, 0, 0}, ey{0, 1, 0}, ez{0, 0, 1};
  Vec3 to_local(Vec3 p) const {
    const Vec3 d = p - o;
    return {dot(d, ex), dot(d, ey), dot(d, ez)};
  }
  Vec3 dir_to_local(Vec3 d) const { return {dot(d, ex), dot(d, ey), dot(d, ez)}; }
  Vec3 to_global(Vec3 p) const { return o + p.x * ex + p.y * ey + p.z * ez; }
  Vec3 dir_to_global(Vec3 d) const { return d.x * ex + d.y * ey + d.z * ez; }
};

enum HoleShape : int { kCircle = 0, kSlot = 1, kRectangle = 2 };

// Rectangular array of equal holes in plate coordinates (u, v): centres at
// (u0 + i pu, v0 + j pv) for 0 <= i < nu, 0 <= j < nv. Circle: radius a.
// Slot: straight part of half length a along u, round ends of radius b.
// Rectangle: half sizes a (along u) and b (along v). Every hole lies inside
// its cell (pu by pv), so the hole around a point is found by rounding.
struct HoleArray {
  int shape = kCircle;
  double u0 = 0, v0 = 0, pu = 1, pv = 1;
  int nu = 0, nv = 0;
  double a = 0, b = 0;
};

// Plate occupying 0 <= u <= lu, 0 <= v <= lv, 0 <= w <= thick in its frame
// (u, v, w = x, y, z of the frame). Holes go through the plate along w.
// The edges of the plate (its four narrow sides) are not surfaces: plates
// are meant to be joined to other walls there.
struct PerforatedPlate {
  Frame frame;
  double lu = 0, lv = 0, thick = 0;
  std::vector<HoleArray> holes;
};

namespace detail {

inline bool in_hole(const HoleArray& h, double du, double dv) {
  switch (h.shape) {
    case kCircle:
      return du * du + dv * dv < h.a * h.a;
    case kSlot: {
      const double x = std::max(std::fabs(du) - h.a, 0.0);
      return x * x + dv * dv < h.b * h.b;
    }
    default:
      return std::fabs(du) < h.a && std::fabs(dv) < h.b;
  }
}

// Larger and smaller roots of |p + t d - c|^2 = r^2 (2D); false if none.
inline bool circle_roots(double px, double py, double dx, double dy, double cx, double cy,
                         double r, double& t_lo, double& t_hi) {
  const double qx = px - cx, qy = py - cy;
  const double A = dx * dx + dy * dy;
  if (A == 0) return false;
  const double B = qx * dx + qy * dy, C = qx * qx + qy * qy - r * r;
  const double disc = B * B - A * C;
  if (disc < 0) return false;
  const double s = std::sqrt(disc);
  t_lo = (-B - s) / A;
  t_hi = (-B + s) / A;
  return true;
}

// Exit of a 2D ray p + t d (p relative to the hole centre, inside the hole)
// through the hole boundary: smallest t > eps and the outward normal there.
// Returns +inf when the ray runs along w (d = 0).
inline double hole_exit(const HoleArray& h, double px, double py, double dx, double dy,
                        double& nx, double& ny) {
  constexpr double eps = 1e-13;
  double best = std::numeric_limits<double>::infinity();
  auto take = [&](double t, double mx, double my) {
    if (t > eps && t < best) {
      best = t;
      nx = mx;
      ny = my;
    }
  };
  auto line = [&](int axis_u, double c, double half, double sgn) {
    // boundary u = c (axis_u) or v = c, extent |other| <= half
    const double p0 = axis_u ? px : py, d0 = axis_u ? dx : dy;
    const double p1 = axis_u ? py : px, d1 = axis_u ? dy : dx;
    if (d0 == 0) return;
    const double t = (c - p0) / d0;
    if (std::fabs(p1 + t * d1) <= half) take(t, axis_u ? sgn : 0.0, axis_u ? 0.0 : sgn);
  };
  double lo, hi;
  switch (h.shape) {
    case kCircle:
      if (circle_roots(px, py, dx, dy, 0, 0, h.a, lo, hi))
        take(hi, (px + hi * dx) / h.a, (py + hi * dy) / h.a);
      break;
    case kSlot:
      line(0, h.b, h.a, 1.0);
      line(0, -h.b, h.a, -1.0);
      for (double c : {h.a, -h.a}) {
        if (!circle_roots(px, py, dx, dy, c, 0, h.b, lo, hi)) continue;
        for (double t : {lo, hi}) {
          const double x = px + t * dx - c;
          if (x * c >= 0 || h.a == 0) take(t, x / h.b, (py + t * dy) / h.b);
        }
      }
      break;
    default:
      line(1, h.a, h.b, 1.0);
      line(1, -h.a, h.b, -1.0);
      line(0, h.b, h.a, 1.0);
      line(0, -h.b, h.a, -1.0);
  }
  return best;
}

}  // namespace detail

struct PlateHit {
  double t;
  int prim;  // 0: face w = 0, 1: face w = thick, 2: wall of a hole
  double u, v;
  Vec3 normal;  // local frame, towards the ray's origin side
};

// Closest hit of a ray (in the plate frame) with t in (t_min, t_max).
inline std::optional<PlateHit> intersect_plate(const PerforatedPlate& pl, const Vec3& o,
                                               const Vec3& d, double t_min, double t_max) {
  if (d.z == 0) return std::nullopt;  // edge-on
  const double ta = (0.0 - o.z) / d.z, tb = (pl.thick - o.z) / d.z;
  const double tin = std::min(ta, tb), tout = std::max(ta, tb);
  if (tout <= t_min || tin >= t_max) return std::nullopt;
  const bool inside = tin <= t_min;  // starts within the plate (in a hole)
  const double ts = inside ? t_min : tin;
  const double pu = o.x + ts * d.x, pv = o.y + ts * d.y;
  if (!inside && (pu < 0 || pu > pl.lu || pv < 0 || pv > pl.lv)) return std::nullopt;
  for (const HoleArray& h : pl.holes) {
    const double fi = std::round((pu - h.u0) / h.pu), fj = std::round((pv - h.v0) / h.pv);
    if (fi < 0 || fi >= h.nu || fj < 0 || fj >= h.nv) continue;
    const double cu = h.u0 + fi * h.pu, cv = h.v0 + fj * h.pv;
    if (!detail::in_hole(h, pu - cu, pv - cv)) continue;
    double nx = 0, ny = 0;
    const double te = ts + detail::hole_exit(h, pu - cu, pv - cv, d.x, d.y, nx, ny);
    if (te < tout && te < t_max)
      return PlateHit{te, 2, o.x + te * d.x, o.y + te * d.y, Vec3{-nx, -ny, 0.0}};
    return std::nullopt;  // through the hole
  }
  if (inside) return std::nullopt;
  const int face = d.z > 0 ? 0 : 1;
  return PlateHit{tin, face, pu, pv, Vec3{0, 0, d.z > 0 ? -1.0 : 1.0}};
}

struct SceneHit {
  double t = std::numeric_limits<double>::infinity();
  std::int32_t object = -1;  // -1: no hit
  std::int64_t prim = -1;    // mesh: triangle of the part; plate: PlateHit::prim
  std::int32_t tag = -1;
  double u = 0, v = 0;       // mesh: barycentric; plate: plate coordinates
  Vec3 normal;               // unit, global, towards the ray's origin side
};

class Scene {
 public:
  int add_part(std::vector<Triangle> tris, std::vector<std::int32_t> tags) {
    if (tags.size() != tris.size()) throw std::invalid_argument("one tag per triangle");
    parts_.push_back(Part{BVH(std::move(tris)), std::move(tags)});
    return static_cast<int>(parts_.size()) - 1;
  }

  int add_instance(int part, const Frame& f) {
    if (part < 0 || part >= static_cast<int>(parts_.size())) throw std::out_of_range("part");
    instances_.push_back(Instance{part, f});
    objects_.push_back(Object{0, static_cast<int>(instances_.size()) - 1});
    built_ = false;
    return static_cast<int>(objects_.size()) - 1;
  }

  int add_plate(const PerforatedPlate& p, std::int32_t tag_face, std::int32_t tag_hole) {
    for (const HoleArray& h : p.holes) {
      const double hu = h.shape == kSlot ? h.a + h.b : h.a;
      const double hv = h.shape == kCircle ? h.a : h.b;
      if (!(h.pu > 0 && h.pv > 0 && 2 * hu <= h.pu && 2 * hv <= h.pv))
        throw std::invalid_argument("every hole must fit in its cell");
    }
    plates_.push_back(Plate{p, tag_face, tag_hole});
    objects_.push_back(Object{1, static_cast<int>(plates_.size()) - 1});
    built_ = false;
    return static_cast<int>(objects_.size()) - 1;
  }

  void build() {
    std::vector<Box> boxes(objects_.size());
    for (std::size_t i = 0; i < objects_.size(); ++i) boxes[i] = object_box(i);
    tree_ = BoxTree(std::move(boxes), 1);
    built_ = true;
  }

  std::size_t n_objects() const { return objects_.size(); }
  std::size_t n_parts() const { return parts_.size(); }

  const BVH& mesh(std::size_t part) const { return parts_.at(part).bvh; }

  // Re-evaluate a device hint in the original local coordinates.
  SceneHit refine(const Ray& ray, double t_min, std::int64_t oi, std::int64_t ti, bool guard) const {
    if (oi >= 0 && std::size_t(oi) < objects_.size() && objects_[oi].kind == 0) {
      const auto& in = instances_[objects_[oi].index];
      const auto& part = parts_[in.part];
      if (ti >= 0 && std::size_t(ti) < part.bvh.size() && part.bvh.valid(ti)) {
        const Ray local{in.frame.to_local(ray.origin), in.frame.dir_to_local(ray.dir)};
        const auto& tr = part.bvh.triangle(ti);
        auto h = intersect(local, tr, t_min);
        if (h && h->u > 1e-5 && h->v > 1e-5 && h->u + h->v < 1.-1e-5) {
          // In overlapping chambers a valid FP32 candidate can lie behind a
          // different surface. Use the refined hit only as a pruning bound.
          if (guard) {
            double limit = h->t + 1e-9 * (1. + std::fabs(h->t));
            auto first = closest(ray, t_min, limit);
            if (first.object >= 0) return first;
            return closest(ray, t_min);
          }
          Vec3 n = cross(tr.b - tr.a, tr.c - tr.a);
          if (dot(n, local.dir) > 0) n = -1.0 * n;
          return SceneHit{h->t, static_cast<std::int32_t>(oi), ti, part.tags[ti], h->u, h->v,
                          unit(in.frame.dir_to_global(n))};
        }
      }
    }
    return closest(ray, t_min);
  }

  // Closest hit with t in (t_min, t_max). The triangle (skip_object,
  // skip_prim) of a mesh is ignored (the one a reflected ray starts from).
  SceneHit closest(const Ray& ray, double t_min = 1e-12,
                   double t_max = std::numeric_limits<double>::infinity(),
                   std::int32_t skip_object = -1, std::int64_t skip_prim = -1) const {
    if (!built_) throw std::logic_error("Scene::build() not called");
    SceneHit best;
    double t_best = t_max;
    tree_.closest(ray, t_min, t_best, [&](std::int64_t oi, double& tb) {
      const Object& ob = objects_[oi];
      if (ob.kind == 0) {
        const Instance& in = instances_[ob.index];
        const Part& part = parts_[in.part];
        const Ray local{in.frame.to_local(ray.origin), in.frame.dir_to_local(ray.dir)};
        const auto h = part.bvh.closest(local, t_min, tb, oi == skip_object ? skip_prim : -1);
        if (h.tri < 0 || h.t >= tb) return;
        const Triangle& tr = part.bvh.triangle(h.tri);
        Vec3 n = cross(tr.b - tr.a, tr.c - tr.a);
        if (dot(n, local.dir) > 0) n = -1.0 * n;
        tb = h.t;
        best = SceneHit{h.t, static_cast<std::int32_t>(oi), h.tri, part.tags[h.tri], h.u, h.v,
                        unit(in.frame.dir_to_global(n))};
      } else {
        const Plate& pl = plates_[ob.index];
        const Frame& f = pl.plate.frame;
        const auto h = intersect_plate(pl.plate, f.to_local(ray.origin),
                                       f.dir_to_local(ray.dir), t_min, tb);
        if (!h) return;
        tb = h->t;
        best = SceneHit{h->t, static_cast<std::int32_t>(oi), h->prim,
                        h->prim == 2 ? pl.tag_hole : pl.tag_face, h->u, h->v,
                        f.dir_to_global(h->normal)};
      }
    });
    return best;
  }

 private:
  struct Part {
    BVH bvh;
    std::vector<std::int32_t> tags;
  };
  struct Instance {
    int part;
    Frame frame;
  };
  struct Plate {
    PerforatedPlate plate;
    std::int32_t tag_face, tag_hole;
  };
  struct Object {
    int kind;  // 0: mesh instance, 1: plate
    int index;
  };

  static Vec3 unit(Vec3 v) { return (1.0 / norm(v)) * v; }

  static Box frame_box(const Frame& f, const Box& local) {
    Box b;
    for (int k = 0; k < 8; ++k)
      b.grow(f.to_global(Vec3{k & 1 ? local.hi.x : local.lo.x, k & 2 ? local.hi.y : local.lo.y,
                          k & 4 ? local.hi.z : local.lo.z}));
    return b;
  }

  Box object_box(std::size_t i) const {
    const Object& ob = objects_[i];
    Box b;
    if (ob.kind == 0) {
      const Instance& in = instances_[ob.index];
      b = frame_box(in.frame, parts_[in.part].bvh.bounds());
    } else {
      const PerforatedPlate& p = plates_[ob.index].plate;
      Box local;
      local.grow(Vec3{0, 0, 0});
      local.grow(Vec3{p.lu, p.lv, p.thick});
      b = frame_box(p.frame, local);
    }
    // pad for rounding in the transforms
    const double pad = 1e-12 * (1.0 + norm(b.hi - b.lo));
    b.lo = b.lo - Vec3{pad, pad, pad};
    b.hi = b.hi + Vec3{pad, pad, pad};
    return b;
  }

  std::vector<Part> parts_;
  std::vector<Instance> instances_;
  std::vector<Plate> plates_;
  std::vector<Object> objects_;
  BoxTree tree_;
  bool built_ = false;
};

}  // namespace kosen
