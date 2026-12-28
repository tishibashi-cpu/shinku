"""Build of the C++ extension shinku._kosen, and the README for PyPI (the rest is in pyproject.toml)."""
import re
import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

args = [] if sys.platform == "win32" else ["-O3", "-pthread"]
ext = Pybind11Extension(
    "shinku._kosen",
    ["cpp/kosen/python/bindings.cpp"],
    include_dirs=["cpp/kosen/include"],
    cxx_std=17,
    extra_compile_args=args,
    extra_link_args=args[1:],
)
# links to files of the repository lead nowhere on PyPI
readme = re.sub(r"\]\((?!https?:|#)", "](https://github.com/tishibashi-cpu/shinku/blob/main/",
                Path(__file__).with_name("README.md").read_text(encoding="utf-8"))
setup(ext_modules=[ext], cmdclass={"build_ext": build_ext},
      long_description=readme, long_description_content_type="text/markdown")
