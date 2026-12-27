"""Build of the C++ extension shinku._kosen, and the README for PyPI (the rest is in pyproject.toml)."""
import re
import subprocess
import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

compile_args, link_args = ["-O3", "-fopenmp"], ["-fopenmp"]
if sys.platform == "darwin":            # Apple's clang takes OpenMP from Homebrew's libomp
    omp = subprocess.run(["brew", "--prefix", "libomp"], capture_output=True, text=True, check=True)
    omp = omp.stdout.strip()
    compile_args = ["-O3", "-Xpreprocessor", "-fopenmp", f"-I{omp}/include"]
    link_args = [f"-L{omp}/lib", "-lomp"]

ext = Pybind11Extension(
    "shinku._kosen",
    ["cpp/kosen/python/bindings.cpp"],
    include_dirs=["cpp/kosen/include"],
    cxx_std=17,
    extra_compile_args=compile_args,
    extra_link_args=link_args,
)
# links to files of the repository lead nowhere on PyPI
readme = re.sub(r"\]\((?!https?:|#)", "](https://github.com/tishibashi-cpu/shinku/blob/main/",
                Path(__file__).with_name("README.md").read_text(encoding="utf-8"))
setup(ext_modules=[ext], cmdclass={"build_ext": build_ext},
      long_description=readme, long_description_content_type="text/markdown")
