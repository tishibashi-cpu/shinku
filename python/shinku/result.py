"""What the results of all calculations have in common."""

from __future__ import annotations


class Result:
    """Base of the results: ``report`` gives a text, ``write`` the files of the command, ``plot`` one
    of the figures named in ``plots``."""

    def report(self) -> str:
        """The result as text."""
        raise NotImplementedError

    def write(self, out):
        """Write the files into the folder ``out``."""
        raise NotImplementedError

    def _drawings(self) -> dict:
        """{name: function that draws into the axes given, or into new ones, and returns them}"""
        return {}

    @property
    def plots(self) -> list:
        """Names of the figures."""
        return list(self._drawings())

    def plot(self, name=None, ax=None):
        """Draw a figure (default: the first) and return its matplotlib axes. ax: draw there."""
        d = self._drawings()
        if name is None and d:
            name = next(iter(d))
        if name not in d:
            raise ValueError(f"no figure {name!r}; there are: {', '.join(d) or 'none'}")
        return d[name](ax)

    def _title(self) -> str:
        return getattr(self, "title", None) or getattr(self, "input", {}).get("title", "")

    def __repr__(self):
        try:
            names = ", ".join(self.plots) or "no figures"
        except ImportError:
            names = "matplotlib, which is not installed"
        return (f"<{type(self).__name__} {self._title()!r}: report(), write(folder), "
                f"plot(name) with {names}>")


def save(drawings: dict, folder, dpi=160, **options):
    """Every figure as a PNG file. Figures that were open before stay open."""
    import matplotlib.pyplot as plt
    import numpy as np
    for name, draw in drawings.items():
        fig = np.ravel(draw(None))[0].figure
        fig.savefig(folder / f"{name}.png", dpi=dpi, **options)
        plt.close(fig)


def no_window():
    """For the commands: figures only go to files."""
    try:
        import matplotlib
    except ImportError:
        return
    matplotlib.use("Agg")
