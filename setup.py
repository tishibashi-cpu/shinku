"""Build of the C++ extension shinku._kosen (metadata is in pyproject.toml)."""
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext = Pybind11Extension(
    "shinku._kosen",
    ["cpp/kosen/python/bindings.cpp"],
    include_dirs=["cpp/kosen/include"],
    cxx_std=17,
    extra_compile_args=["-O3", "-fopenmp"],
    extra_link_args=["-fopenmp"],
)
setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})
