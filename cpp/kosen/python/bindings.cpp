// Python bindings of the Kosen ray tracer (module shinku._kosen).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "kosen/bvh.hpp"
#include "rays.hpp"
#include "kosen/parallel.hpp"
#include "kosen/scene.hpp"

namespace py = pybind11;
using kosen::BVH;
using kosen::Ray;
using kosen::Triangle;
using kosen::Vec3;

namespace {

using Dbl = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Int = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

void check_n3(const py::buffer_info& b, const char* what) {
  if (b.ndim != 2 || b.shape[1] != 3) throw std::invalid_argument(std::string(what) + " must be (n, 3)");
}

class Mesh {
 public:
  Mesh(Dbl vertices, Int faces, int leaf_size) {
    auto vb = vertices.request(), fb = faces.request();
    check_n3(vb, "vertices");
    check_n3(fb, "faces");
    const double* v = static_cast<const double*>(vb.ptr);
    const std::int64_t* f = static_cast<const std::int64_t*>(fb.ptr);
    const std::int64_t nv = vb.shape[0];
    std::vector<Triangle> tris(fb.shape[0]);
    for (py::ssize_t i = 0; i < fb.shape[0]; ++i) {
      Vec3 p[3];
      for (int k = 0; k < 3; ++k) {
        const std::int64_t j = f[3 * i + k];
        if (j < 0 || j >= nv) throw std::out_of_range("face index out of range");
        p[k] = {v[3 * j], v[3 * j + 1], v[3 * j + 2]};
      }
      tris[i] = {p[0], p[1], p[2]};
    }
    py::gil_scoped_release release;
    bvh_ = BVH(std::move(tris), leaf_size);
  }

  py::tuple trace(Dbl origins, Dbl dirs, double t_min, py::object skip_obj) const {
    auto ob = origins.request(), db = dirs.request();
    check_n3(ob, "origins");
    check_n3(db, "dirs");
    if (ob.shape[0] != db.shape[0]) throw std::invalid_argument("origins and dirs differ in length");
    const py::ssize_t n = ob.shape[0];
    std::vector<std::int64_t> skip;
    if (!skip_obj.is_none()) {
      Int s = skip_obj.cast<Int>();
      auto sb = s.request();
      if (sb.ndim != 1 || sb.shape[0] != n) throw std::invalid_argument("skip must be (n,)");
      const auto* sp = static_cast<const std::int64_t*>(sb.ptr);
      skip.assign(sp, sp + n);
    }
    py::array_t<double> t(n), u(n), v(n);
    py::array_t<std::int64_t> tri(n);
    const double* o = static_cast<const double*>(ob.ptr);
    const double* d = static_cast<const double*>(db.ptr);
    double *tp = t.mutable_data(), *up = u.mutable_data(), *vp = v.mutable_data();
    std::int64_t* ip = tri.mutable_data();
    {
      py::gil_scoped_release release;
      kosen::parallel_for(n, [&](std::int64_t i) {
        Ray r{{o[3 * i], o[3 * i + 1], o[3 * i + 2]}, {d[3 * i], d[3 * i + 1], d[3 * i + 2]}};
        auto h = bvh_.closest(r, t_min, std::numeric_limits<double>::infinity(),
                              skip.empty() ? -1 : skip[i]);
        tp[i] = h.t;
        ip[i] = h.tri;
        up[i] = h.u;
        vp[i] = h.v;
      });
    }
    return py::make_tuple(t, tri, u, v);
  }

  std::size_t n_triangles() const { return bvh_.size(); }
  std::size_t n_nodes() const { return bvh_.node_count(); }

 private:
  BVH bvh_;
};

kosen::Frame make_frame(Dbl origin, Dbl axes) {
  auto ob = origin.request(), ab = axes.request();
  if (ob.size != 3 || ab.ndim != 2 || ab.shape[0] != 3 || ab.shape[1] != 3)
    throw std::invalid_argument("origin (3,) and axes (3, 3) with rows ex, ey, ez");
  const double* o = static_cast<const double*>(ob.ptr);
  const double* a = static_cast<const double*>(ab.ptr);
  return kosen::Frame{{o[0], o[1], o[2]}, {a[0], a[1], a[2]}, {a[3], a[4], a[5]}, {a[6], a[7], a[8]}};
}

class PyScene {
 public:
  int add_part(Dbl vertices, Int faces, py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> tags) {
    auto vb = vertices.request(), fb = faces.request(), tb = tags.request();
    check_n3(vb, "vertices");
    check_n3(fb, "faces");
    if (tb.ndim != 1 || tb.shape[0] != fb.shape[0]) throw std::invalid_argument("tags must be (n_faces,)");
    const double* v = static_cast<const double*>(vb.ptr);
    const std::int64_t* f = static_cast<const std::int64_t*>(fb.ptr);
    const std::int64_t nv = vb.shape[0];
    std::vector<Triangle> tris(fb.shape[0]);
    for (py::ssize_t i = 0; i < fb.shape[0]; ++i) {
      Vec3 p[3];
      for (int k = 0; k < 3; ++k) {
        const std::int64_t j = f[3 * i + k];
        if (j < 0 || j >= nv) throw std::out_of_range("face index out of range");
        p[k] = {v[3 * j], v[3 * j + 1], v[3 * j + 2]};
      }
      tris[i] = {p[0], p[1], p[2]};
    }
    const auto* tp = static_cast<const std::int32_t*>(tb.ptr);
    std::vector<std::int32_t> tg(tp, tp + tb.shape[0]);
    py::gil_scoped_release release;
    return scene_.add_part(std::move(tris), std::move(tg));
  }

  int add_instance(int part, Dbl origin, Dbl axes) {
    return scene_.add_instance(part, make_frame(origin, axes));
  }

  // holes: (m, 9) rows shape, u0, v0, pu, pv, nu, nv, a, b
  int add_plate(Dbl origin, Dbl axes, double lu, double lv, double thick, Dbl holes,
                std::int32_t tag_face, std::int32_t tag_hole) {
    kosen::PerforatedPlate pl;
    pl.frame = make_frame(origin, axes);
    pl.lu = lu;
    pl.lv = lv;
    pl.thick = thick;
    auto hb = holes.request();
    if (hb.size > 0) {
      if (hb.ndim != 2 || hb.shape[1] != 9) throw std::invalid_argument("holes must be (m, 9)");
      const double* h = static_cast<const double*>(hb.ptr);
      for (py::ssize_t i = 0; i < hb.shape[0]; ++i) {
        const double* r = h + 9 * i;
        kosen::HoleArray a;
        a.shape = static_cast<int>(r[0]);
        a.u0 = r[1];
        a.v0 = r[2];
        a.pu = r[3];
        a.pv = r[4];
        a.nu = static_cast<int>(r[5]);
        a.nv = static_cast<int>(r[6]);
        a.a = r[7];
        a.b = r[8];
        pl.holes.push_back(a);
      }
    }
    return scene_.add_plate(pl, tag_face, tag_hole);
  }

  void build() {
    py::gil_scoped_release release;
    scene_.build();
  }

  py::tuple trace(Dbl origins, Dbl dirs, double t_min, py::object skip_obj, py::object skip_prim_obj, py::object hints, bool guard) const {
    auto ob = origins.request(), db = dirs.request();
    check_n3(ob, "origins");
    check_n3(db, "dirs");
    if (ob.shape[0] != db.shape[0]) throw std::invalid_argument("origins and dirs differ in length");
    const py::ssize_t n = ob.shape[0];
    std::vector<std::int64_t> so, sp;
    if (!skip_obj.is_none()) {
      Int a = skip_obj.cast<Int>(), b = skip_prim_obj.cast<Int>();
      auto ab = a.request(), bb = b.request();
      if (ab.ndim != 1 || ab.shape[0] != n || bb.ndim != 1 || bb.shape[0] != n)
        throw std::invalid_argument("skip_object and skip_prim must be (n,)");
      so.assign(static_cast<const std::int64_t*>(ab.ptr), static_cast<const std::int64_t*>(ab.ptr) + n);
      sp.assign(static_cast<const std::int64_t*>(bb.ptr), static_cast<const std::int64_t*>(bb.ptr) + n);
    }
    py::array_t<double> t(n), u(n), v(n);
    Int ids;
    const std::int64_t* candidate = nullptr;
    if (!hints.is_none()) {
      ids = hints.cast<Int>();
      if (!skip_obj.is_none() || ids.ndim()!=2 || ids.shape(0)!=n || ids.shape(1)!=2)
        throw std::invalid_argument("hints must be (n,2) without skip");
      candidate = ids.data();
    }
    py::array_t<double> nrm({n, static_cast<py::ssize_t>(3)});
    py::array_t<std::int32_t> obj(n), tag(n);
    py::array_t<std::int64_t> prim(n);
    const double* o = static_cast<const double*>(ob.ptr);
    const double* d = static_cast<const double*>(db.ptr);
    double *tp = t.mutable_data(), *up = u.mutable_data(), *vp = v.mutable_data(), *np = nrm.mutable_data();
    std::int32_t *op = obj.mutable_data(), *gp = tag.mutable_data();
    std::int64_t* pp = prim.mutable_data();
    {
      py::gil_scoped_release release;
      kosen::parallel_for(n, [&](std::int64_t i) {
        Ray r{{o[3 * i], o[3 * i + 1], o[3 * i + 2]}, {d[3 * i], d[3 * i + 1], d[3 * i + 2]}};
        auto h = candidate ? scene_.refine(r, t_min, candidate[2*i], candidate[2*i+1], guard)
                           : so.empty() ? scene_.closest(r, t_min)
                            : scene_.closest(r, t_min, std::numeric_limits<double>::infinity(),
                                             static_cast<std::int32_t>(so[i]), sp[i]);
        tp[i] = h.t;
        op[i] = h.object;
        pp[i] = h.prim;
        gp[i] = h.tag;
        up[i] = h.u;
        vp[i] = h.v;
        np[3 * i] = h.normal.x;
        np[3 * i + 1] = h.normal.y;
        np[3 * i + 2] = h.normal.z;
      });
    }
    return py::make_tuple(t, obj, prim, tag, u, v, nrm);
  }

  py::tuple packed(std::size_t part) const {
    const auto& bvh_ = scene_.mesh(part);
    const auto n = static_cast<py::ssize_t>(bvh_.node_count());
    const auto m = static_cast<py::ssize_t>(bvh_.size());
    if (n > 16777215 || m > 16777215) throw std::invalid_argument("GPU index limit");
    py::array_t<float> boxes({n, py::ssize_t(9)});
    py::array_t<std::int64_t> order(m);
    bvh_.pack(boxes.mutable_data(), order.mutable_data());
    return py::make_tuple(boxes, order);
  }

  std::size_t n_objects() const { return scene_.n_objects(); }

 private:
  kosen::Scene scene_;
};

}  // namespace

// Preserve NumPy's separate product rounding, even on FMA targets.
static double blend(double a, double b, double f) {
  volatile double x = (1.0 - f) * a;
  volatile double y = f * b;
  return x + y;
}

static Dbl interpolate_grid(Dbl values, Int rows, Dbl fe, Int cols, Dbl fa) {
  auto v = values.unchecked<2>();
  auto i = rows.unchecked<2>();
  auto j = cols.unchecked<2>();
  auto x = fe.unchecked<2>();
  auto y = fa.unchecked<2>();
  for (int d = 0; d < 2; ++d) {
    if (i.shape(d) != j.shape(d) || i.shape(d) != x.shape(d) || i.shape(d) != y.shape(d))
      throw std::invalid_argument("grid shapes differ");
  }
  Dbl out({i.shape(0), i.shape(1)});
  auto result = out.mutable_unchecked<2>();
  py::gil_scoped_release release;
  for (py::ssize_t a = 0; a < i.shape(0); ++a) {
    for (py::ssize_t b = 0; b < i.shape(1); ++b) {
      const auto r = i(a, b), c = j(a, b);
      if (r < 0 || c < 0 || r >= v.shape(0) - 1 || c >= v.shape(1) - 1)
        throw std::out_of_range("reflectivity grid index");
      result(a, b) = blend(blend(v(r, c), v(r, c + 1), y(a, b)),
                           blend(v(r + 1, c), v(r + 1, c + 1), y(a, b)), x(a, b));
    }
  }
  return out;
}

static double cross2(double a, double b, double c, double d) {
  volatile double first = a * d;
  volatile double second = b * c;
  return first - second;
}

// Keep direction generation and both reductions in NumPy. Only the
// point/edge intersection search moves here, without (points,edges) scratch.
static Dbl duct_paths(Dbl vertices, Dbl edges, Dbl points, Dbl cosine, Dbl sine) {
  auto p = vertices.unchecked<2>();
  auto d = edges.unchecked<2>();
  auto x = points.unchecked<2>();
  auto c = cosine.unchecked<1>();
  auto s = sine.unchecked<1>();
  const auto n = x.shape(0);
  if (p.shape(1) != 2 || d.shape(1) != 2 || x.shape(1) != 2 || p.shape(0) != d.shape(0)
      || c.shape(0) != n || s.shape(0) != n)
    throw std::invalid_argument("invalid duct dimensions");
  Dbl out(n);
  auto path = out.mutable_unchecked<1>();
  py::gil_scoped_release release;
  kosen::parallel_for(n, [&](std::int64_t i) {
    double best = std::numeric_limits<double>::infinity();
    for (py::ssize_t j = 0; j < p.shape(0); ++j) {
      const double dx = d(j, 0), dy = d(j, 1);
      const double ex = p(j, 0) - x(i, 0), ey = p(j, 1) - x(i, 1);
      const double det = cross2(c(i), s(i), dx, dy);
      if (det == 0) continue;
      const double f = cross2(ex, ey, c(i), s(i)) / det;
      if (f >= 0 && f <= 1) {
        const double r = cross2(ex, ey, dx, dy) / det;
        if (r > 0) best = std::min(best, r);
      }
    }
    path(i) = best;
  });
  return out;
}

PYBIND11_MODULE(_kosen, m) {
  m.attr("_rays_source") = py::str(rays_source);
  m.def("_duct_paths", &duct_paths);
  m.def("_interpolate_grid", &interpolate_grid);
  m.doc() = "Kosen ray tracer: triangle meshes and perforated plates with BVHs, closest-hit queries";
  py::class_<Mesh>(m, "Mesh")
      .def(py::init<Dbl, Int, int>(), py::arg("vertices"), py::arg("faces"),
           py::arg("leaf_size") = 4)
      .def("trace", &Mesh::trace, py::arg("origins"), py::arg("dirs"),
           py::arg("t_min") = 1e-12, py::arg("skip") = py::none(),
           "Closest hit of each ray: (t, triangle, u, v); triangle -1 and t inf "
           "for a miss. t is in units of |dir|.")
      .def_property_readonly("n_triangles", &Mesh::n_triangles)
      .def_property_readonly("n_nodes", &Mesh::n_nodes);
  py::class_<PyScene>(m, "Scene")
      .def(py::init<>())
      .def("add_part", &PyScene::add_part, py::arg("vertices"), py::arg("faces"), py::arg("tags"))
      .def("add_instance", &PyScene::add_instance, py::arg("part"), py::arg("origin"), py::arg("axes"))
      .def("add_plate", &PyScene::add_plate, py::arg("origin"), py::arg("axes"), py::arg("lu"),
           py::arg("lv"), py::arg("thick"), py::arg("holes"), py::arg("tag_face"), py::arg("tag_hole"))
      .def("build", &PyScene::build)
      .def("_packed", &PyScene::packed)
      .def("trace", &PyScene::trace, py::arg("origins"), py::arg("dirs"), py::arg("t_min") = 1e-12,
           py::arg("skip_object") = py::none(), py::arg("skip_prim") = py::none(), py::arg("_hints") = py::none(),
           py::arg("_guard") = false,
           "Closest hit of each ray: (t, object, prim, tag, u, v, normal); object -1 "
           "and t inf for a miss. Normals point to the side the ray came from.")
      .def_property_readonly("n_objects", &PyScene::n_objects);
}
