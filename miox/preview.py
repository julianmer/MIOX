####################################################################################################
#                                            preview.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 12/10/26                                                                                #
#                                                                                                  #
# Purpose: One still picture of a spectroscopy file: the spectra of its Quick Look page            #
#          (miox.quicklook, processed by miox.processing) drawn as a figure, with the steps that   #
#          led to them named below.                                                                #
#                                                                                                  #
####################################################################################################


#*************#
# imports                                                                                          #
#*************#
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

# own
from miox.data import BasisSet, MRImage, MRSData
from miox.quicklook import METABOLITE_SCALE, BasisPage, ImagePage, Page, Plot

COLOURS = ("#1f4e79", "#c0392b", "#2e7d32", "#6a1b9a")
THUMBNAIL = (12.0, 9.0)  # inches of a spectroscopy thumbnail before it is scaled: 4:3
THUMBNAIL_BLUE = "#3d8bd9"  # its first line: a blue that reads on a light and a dark background
THUMBNAIL_LIMIT = 64 * 2 ** 20  # bytes of a file (or folder) read for a thumbnail
TRANSFORM = "spectrum: first point halved, zero-filled twice, real part"


#**************************************************************************************************#
#                                             Preview                                              #
#**************************************************************************************************#
#                                                                                                  #
# The picture of a file: a title with the file name, a line of acquisition facts, the lines of the #
# page's Spectrum tab in the main panel (the dataset the page shows, its edit conditions stacked   #
# on one scale, two with their difference), beside it the water reference the page uses and the    #
# file's other datasets (up to four panels; each as the page of that dataset alone shows it), and  #
# a footer naming everything that was done to the data. Nothing is processed here: every line is   #
# the page's. 1H spectra other than water scans are drawn on the page's Metabolites scale (the     #
# vertical range of 0.2-4.2 ppm, what leaves it is not drawn), the others on their full range.     #
# Data the page does not process (no dwell time or frequency) are drawn as stored, as on the page. #
# A basis set is drawn as stacked metabolite spectra, real part as stored, each scaled to its      #
# peak.                                                                                            #
#                                                                                                  #
#**************************************************************************************************#
class Preview:
    SIZE = (12.0, 6.75)
    PANELS = 4
    BASIS_LINES = 24

    def __init__(self, datasets: list, title: str = "", figure: Figure | None = None,
                 source: Path | None = None, notes: tuple[str, ...] = (),
                 metabolites: bool = False):
        self.datasets = [d for d in datasets if isinstance(d, MRSData)]
        if not self.datasets:
            raise ValueError("no spectroscopy data to preview")
        self.title = title or self.datasets[0].name
        self.source, self.notes = source, notes
        self.metabolites = metabolites  # of data with the Metabolites view only its ppm range
        self.figure = figure if figure is not None else Figure(figsize=self.SIZE)
        self.figure.set_facecolor("white")
        self.steps: list[str] = []
        self._draw()

    def _draw(self) -> None:
        basis = next((d for d in self.datasets if isinstance(d, BasisSet)), None)
        if basis is not None:
            self._basis(self.figure.add_axes((0.06, 0.12, 0.9, 0.72)), basis)
            shown = basis
        else:
            page = Page(self.datasets, self.title, self.source, self.notes)
            shown = page.main
            water = page.results[0].water if page.results and page.water is not None else None
            others = [d for d in self.datasets if d is not page.main and d is not page.water]
            beside = ([("water", page)] if water is not None else []) + [
                ("page", Page([d], d.name)) for d in others]
            beside = beside[: self.PANELS - 1]
            ax = self.figure.add_axes((0.06, 0.12, 0.62 if beside else 0.9, 0.72))
            drawn = "also in the file, not shown"  # the page's note: here they are beside
            self.steps += [step for step in self._panel(ax, page) if not step.startswith(drawn)]
            if len(self.datasets) > 1:
                ax.set_title(page.main.name, fontsize=10, loc="left")
            for i, (kind, other) in enumerate(beside):
                height = 0.72 / len(beside)
                ax = self.figure.add_axes((0.73, 0.12 + i * height + 0.06, 0.24, height - 0.08))
                if kind == "water":
                    self._water(ax, other)
                else:
                    steps = self._panel(ax, other, small=True)
                    self.steps.append(f"{other.main.name}: {', '.join(steps)}")
            if not (page.blank or page.kspace):  # something is drawn
                self.steps.append(TRANSFORM)
        self.figure.text(0.06, 0.95, self.title, fontsize=15, weight="bold", va="top")
        self.figure.text(0.06, 0.895, self._facts(shown), fontsize=10, color="#444444",
                         va="top")
        footer = textwrap.wrap("; ".join(dict.fromkeys(self.steps)), 150)
        # the footer's top plus the axis labels below a panel (0.075): the panels move up
        room = max(0.0, 0.012 + 0.0185 * len(footer) + 0.075 - 0.12)
        for ax in self.figure.axes:
            x0, y0, width, height = ax.get_position().bounds
            scale = (0.72 - room) / 0.72
            ax.set_position((x0, 0.84 - (0.84 - y0) * scale, width, height * scale))
        self.figure.text(0.06, 0.012, "\n".join(footer), fontsize=7.5, color="#777777",
                         va="bottom")
        self.figure.text(0.97, 0.95, "MIOX", fontsize=9, color="#999999", ha="right", va="top")

    def _panel(self, ax, page: Page, small: bool = False) -> list[str]:
        """The page's Spectrum tab in one panel; returns what was done to the data."""
        if small:
            ax.set_title(page.main.name, fontsize=8, loc="left")
        if not page.processable or page.failure:
            return self._unprocessed(ax, page, small)
        curves = page.curves()
        xlim = page.xlim(curves[0][1])
        if self.metabolites and page.switch:  # nothing then leaves the vertical range
            xlim = (min(xlim[0], METABOLITE_SCALE[0]), max(xlim[1], METABOLITE_SCALE[1]))
        window = METABOLITE_SCALE if page.switch else xlim
        top = 0.0
        for i, (name, x, y) in enumerate(reversed(curves)):  # the page's first line on top
            view = (x >= min(xlim)) & (x <= max(xlim))
            low, high = Plot.ylim(x, [y], window, 0.06 if page.switch else 0.0)
            y = np.where((y[view] < low) | (y[view] > high), np.nan, y[view])
            offset = top - (low if i else 0.0)
            ax.plot(x[view], y + offset, lw=0.6 if small else 0.9,
                    color=COLOURS[i % len(COLOURS)], label=name if len(curves) > 1 else None)
            top = offset + high + 0.15 * ((high - low) or 1.0)
        self._style(ax, xlim, "ppm", small)
        if len(curves) > 1:
            ax.legend(frameon=False, fontsize=6 if small else 8, loc="upper left", reverse=True)
        scale = ([f"vertical range of {max(window):g}-{min(window):g} ppm, what leaves it not "
                  "drawn"] if page.switch else [])
        return page.steps() + scale

    def _unprocessed(self, ax, page: Page, small: bool) -> list[str]:
        """Data the page does not process: as stored without dwell time or frequency, a line of
        text for data that are all zero or k-space."""
        if page.blank or page.kspace:
            what = "all zero" if page.blank else "k-space"
            ax.text(0.5, 0.5, f"The data are {what}: nothing to show.", ha="center",
                    va="center", transform=ax.transAxes, color="#777777")
            ax.set_axis_off()
            return [f"data {what}: nothing drawn"]
        x, spec, unit, note = page.unstated_spectrum()
        ax.plot(x, spec, lw=0.6 if small else 0.9, color=COLOURS[0])
        self._style(ax, (float(x.max()), float(x.min())), unit, small)
        return [note.rstrip(".")]

    def _water(self, ax, page: Page) -> None:
        """The water reference as the pipeline leaves it (the page's Water tab), focus voxel."""
        x, spec = page.spectrum(page.focus(page.results[0].water))
        xlim = page.xlim(x)
        view = (x >= min(xlim)) & (x <= max(xlim))
        ax.plot(x[view], spec[0].real[view], lw=0.6, color="#777777")
        ax.set_title(f"water reference ({page.water.name})", fontsize=8, loc="left")
        self._style(ax, xlim, "ppm", small=True)
        self.steps += page.water_notes

    @staticmethod
    def _style(ax, xlim: tuple, unit: str, small: bool) -> None:
        """Axis range, label and frame of a spectrum panel."""
        ax.set_xlim(*xlim)
        ax.set_xlabel("chemical shift (ppm)" if unit == "ppm" else unit,
                      fontsize=8 if small else 10)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7 if small else 9)

    def _basis(self, ax, d: BasisSet) -> None:
        page = BasisPage(d, self.title)
        total = len(d.metabolites)
        count = min(total, self.BASIS_LINES)
        if page.spectra is None:
            ax.text(0.5, 0.5, "The file states no dwell time or frequency.", ha="center",
                    va="center", transform=ax.transAxes, color="#777777")
            ax.set_axis_off()
            return
        x, xlim, spectra = page.spectra
        for m in range(count):
            y = spectra[m][0] / (float(np.abs(spectra[m][0]).max()) or 1.0)
            ax.plot(x, y + 1.2 * m, lw=0.7, color=COLOURS[m % len(COLOURS)])
            ax.text(min(xlim), 1.2 * m + 0.2, f" {d.metabolites[m]}", fontsize=7, va="bottom")
        self._style(ax, xlim, "ppm", small=False)
        subs = f", the first of {page.subs} sub-spectra" if page.subs > 1 else ""
        self.steps.append(f"basis set: {count} of {total} spectra{subs}, real part as stored "
                          "(zero-filled twice), each scaled to its peak")

    @staticmethod
    def _facts(d: MRSData) -> str:
        meta, facts = d.meta, []
        if d.nucleus:
            facts.append(d.nucleus)
        if d.spectrometer_frequency:
            facts.append(f"{d.spectrometer_frequency:.2f} MHz")
        if "EchoTime" in meta:
            facts.append(f"TE {Page.ms(meta['EchoTime'])} ms")
        if "RepetitionTime" in meta:
            facts.append(f"TR {Page.ms(meta['RepetitionTime'])} ms")
        for key in ("SequenceName", "ProtocolName"):
            if key in meta and str(meta[key]).strip():
                facts.append(str(meta[key]).strip())
                break
        sizes = [f"{tag.removeprefix('DIM_').lower()} {n}" for tag, n in
                 zip(d.dim_tags, d.shape[4:], strict=False) if tag and n > 1]
        facts += sizes
        facts.append(f"{d.n_points} points")
        if d.provenance.format:
            facts.append(str(d.provenance.format))
        return "  ·  ".join(facts)


def preview(path_or_datasets, save: str | Path | None = None, dpi: int = 100,
            title: str = "", figure: Figure | None = None) -> Figure:
    """The quick-look picture of a spectroscopy file (or of loaded datasets); saved when
    ``save`` names a file (PNG, PDF, SVG by its suffix)."""
    if isinstance(path_or_datasets, (str, Path)):
        from miox.quicklook import Oversize, load

        path = Path(path_or_datasets)
        datasets, notes = load(path)
        if any(isinstance(d, Oversize) for d in datasets):
            raise ValueError(f"{path.name} is too large for a preview; to view it, run: "
                             f"miox view {path}")
        shown = Preview(datasets, title or path.name, figure, path, notes)
    else:
        shown = Preview(list(path_or_datasets), title, figure)
    if save is not None:
        shown.figure.savefig(save, dpi=dpi)
    return shown.figure


def thumbnail(datasets: list, size: int = 256, title: str = "", source: Path | None = None,
              notes: tuple[str, ...] = ()) -> Figure | None:
    """The small picture a file manager shows for a file, ``size`` pixels on its longer side
    (saved at the figure's own dpi): of spectroscopy data the lines of the main panel of the
    quick-look picture alone, drawn thick, without axis, text or background, over the ppm range
    of the Metabolites view where the data have one (the whole line is then inside the picture);
    of an image the first plane of its Quick Look page (in the window of that page); None for
    everything else."""
    if any(isinstance(d, MRSData) for d in datasets):
        figure = Preview(datasets, title, None, source, notes, metabolites=True).figure
        figure.set_facecolor("none")
        main, *beside = figure.axes
        for artist in (*figure.texts, *main.texts, *beside, main.get_legend()):
            if artist is not None:
                artist.set_visible(False)
        main.set_title("")
        main.set_axis_off()
        main.set_position((0.04, 0.06, 0.92, 0.88))
        figure.set_size_inches(*THUMBNAIL)
        figure.set_dpi(size / max(THUMBNAIL))
        for line in main.lines:  # two pixels wide, more on large thumbnails
            line.set_linewidth(max(2.0, size / 128) * 72 / figure.dpi)
            if line.get_color() == COLOURS[0]:
                line.set_color(THUMBNAIL_BLUE)
        return figure
    image = next((d for d in datasets if isinstance(d, MRImage) and "frequency" not in d.dims),
                 None)
    if image is None:
        return None
    page = ImagePage(image, title)
    planes = page.planes()
    plane, across, down = planes[0][1:4] if planes else (page.volume.reshape(1, -1), 1.0, 1.0)
    wide, high = plane.shape[1] * across, plane.shape[0] * down
    figure = Figure(figsize=(wide / max(wide, high), high / max(wide, high)), dpi=size)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.imshow(page.shown(plane), cmap="gray", vmin=page.window[0], vmax=page.window[1],
                aspect="auto")
    axes.set_axis_off()
    return figure
