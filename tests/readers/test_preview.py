####################################################################################################
#                                         test_preview.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 12/10/26                                                                                #
#                                                                                                  #
# Purpose: The quick-look picture on synthetic spectra: its lines are the lines of the Quick       #
#          Look page (one processing for both), the footer names every step and none the page      #
#          does not apply, a water reference is drawn beside, edit conditions are named as on the  #
#          page, and the command line writes a PDF or declines files that are no spectra.          #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request

import numpy as np
import pytest

# own
import miox
from miox.cli import main
from miox.data import MRSData, Provenance
from miox.meta import Meta
from miox.preview import THUMBNAIL_BLUE, Preview, thumbnail
from miox.quicklook import Page

FREQUENCY = 123.2  # MHz, 3 T
DWELL = 2.5e-4  # s: 4000 Hz
POINTS = 2048
T = np.arange(POINTS) * DWELL


def peak(ppm: float, amplitude: float = 1.0, width: float = 4.0) -> np.ndarray:
    """A Lorentzian line at ``ppm`` in the NIfTI-MRS convention (4.65 ppm at 0 Hz)."""
    hz = (4.65 - ppm) * FREQUENCY
    return amplitude * np.exp(2j * np.pi * hz * T - np.pi * width * T)


def dataset(data: np.ndarray, tags=(None, None, None), name: str = "test") -> MRSData:
    meta = Meta({})
    meta.set("SpectrometerFrequency", [FREQUENCY], "test")
    meta.set("ResonantNucleus", ["1H"], "test")
    provenance = Provenance((), miox.Format.NIFTI_MRS, "test", {})
    return MRSData(data.reshape(1, 1, 1, *data.shape), DWELL, np.eye(4), meta, provenance,
                   tuple(tags), name=name)


def footer(preview: Preview) -> str:
    return preview.figure.texts[2].get_text().replace("\n", " ")


def noisy_coils() -> MRSData:
    rng = np.random.default_rng(0)
    signal = peak(2.01) + peak(3.03, 0.8) + peak(4.70, 30.0, 6.0)  # with residual water
    gains = rng.uniform(0.2, 1.0, 4) * np.exp(1j * rng.uniform(-np.pi, np.pi, 4))
    data = signal[:, None, None] * gains[:, None] * np.ones((1, 1, 8))
    noise = rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape)
    return dataset(data + 0.01 * noise, ("DIM_COIL", "DIM_DYN", None))


def test_the_figure_draws_the_lines_of_the_page():
    d = noisy_coils()
    [(_, x, y)] = Page([d], "test").curves()
    [line] = Preview([d]).figure.axes[0].lines
    view = (x >= 0.0) & (x <= 6.0)  # the page's 1H range
    assert np.array_equal(line.get_xdata(), x[view])
    drawn = ~np.isnan(line.get_ydata())  # the Metabolites scale leaves the water's top out
    assert drawn.sum() > 0.5 * drawn.size and not drawn.all()
    assert np.array_equal(line.get_ydata()[drawn], y[view][drawn])


def test_the_footer_names_the_steps_of_the_page_and_no_others():
    d = noisy_coils()
    text = footer(Preview([d]))
    for step in Page([d], "test").steps():
        assert step in text
    assert "zero-filled twice" in text and "vertical range of 4.2-0.2 ppm" in text
    for gone in ("HLSVD", "magnitude", "signal / noise weighted", "broadening"):
        assert gone not in text


def test_water_reference_is_drawn_beside():
    water = dataset(peak(4.65, 1000.0), name="x_ref")
    preview = Preview([dataset(peak(2.01) + peak(3.03, 0.8), name="x"), water])
    main, beside = preview.figure.axes
    assert beside.get_title(loc="left") == "water reference (x_ref)"
    x, y = beside.lines[0].get_data()
    assert abs(x[np.argmax(y)] - 4.65) < 0.02
    assert "eddy currents corrected (water, smoothed phase)" in footer(preview)


def test_edit_conditions_are_named_as_on_the_page():
    off = peak(2.01) + peak(3.03, 0.3)
    on = peak(2.01, 0.6) + peak(3.03, 0.45)
    d = dataset(np.stack([on, off], axis=1), ("DIM_EDIT", None, None))
    preview = Preview([d])
    labels = [t.get_text() for t in preview.figure.axes[0].get_legend().get_texts()]
    assert labels == [name for name, _, _ in Page([d], "test").curves()]
    assert labels == ["edit 1", "edit 2", "difference 1 − 2"]
    assert "edit-off" not in footer(preview)


def test_command_line_writes_pdf_and_declines_other_files(tmp_path, capsysbinary):
    import nibabel as nib

    fid = peak(2.01) + peak(3.03, 0.8)
    path = tmp_path / "svs.nii.gz"
    image = nib.Nifti2Image(fid.astype(np.complex64).reshape(1, 1, 1, -1), np.eye(4))
    image.header.set_intent(0, name="mrs_v0_9")
    image.header["pixdim"][4] = DWELL
    extension = b'{"SpectrometerFrequency": [123.2], "ResonantNucleus": ["1H"]}'
    image.header.extensions.append(nib.nifti1.Nifti1Extension(44, extension))
    image.to_filename(path)
    assert main(["preview", str(path), "--to", "-"]) == 0
    assert capsysbinary.readouterr().out.startswith(b"%PDF")
    other = tmp_path / "notes.dat"
    other.write_bytes(b"\x00\x01" * 100)
    assert main(["preview", str(other), "--to", "-"]) == 2


def mrs_file(folder):
    import nibabel as nib

    fid = peak(2.01) + peak(3.03, 0.8)
    image = nib.Nifti2Image(fid.astype(np.complex64).reshape(1, 1, 1, -1), np.eye(4))
    image.header.set_intent(0, name="mrs_v0_9")
    image.header["pixdim"][4] = DWELL
    extension = b'{"SpectrometerFrequency": [123.2], "ResonantNucleus": ["1H"]}'
    image.header.extensions.append(nib.nifti1.Nifti1Extension(44, extension))
    image.to_filename(folder / "svs.nii.gz")
    return folder / "svs.nii.gz"


def png_size(path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG")
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def test_thumbnail_of_spectroscopy_data_an_image_and_nothing_else(tmp_path, capsys,
                                                                  monkeypatch):
    import nibabel as nib

    out = tmp_path / "thumbnail.png"
    assert main(["thumbnail", str(mrs_file(tmp_path)), str(out), "--size", "256"]) == 0
    assert png_size(out) == (256, 192)  # the lines of the quick-look picture, 4:3
    volume = np.arange(20 * 10 * 4, dtype=np.float32).reshape(20, 10, 4)
    image = tmp_path / "image.nii"
    nib.Nifti1Image(volume, np.diag([1.0, 3.0, 5.0, 1.0])).to_filename(image)
    assert main(["thumbnail", str(image), str(out), "--size", "128"]) == 0
    assert png_size(out) == (85, 128)  # the axial plane: 20 mm across, 30 mm down
    other = tmp_path / "notes.dat"
    other.write_bytes(b"\x00\x01" * 100)
    out.unlink()
    assert main(["thumbnail", str(other), str(out)]) == 2
    assert not out.exists() and "no known format" in capsys.readouterr().err
    monkeypatch.setattr("miox.preview.THUMBNAIL_LIMIT", 100)
    assert main(["thumbnail", str(image), str(out)]) == 2
    assert not out.exists() and "too large for a thumbnail" in capsys.readouterr().err


def test_thumbnail_of_spectroscopy_data_is_its_lines_alone():
    figure = thumbnail([dataset(peak(2.01) + peak(3.03, 0.8), name="x")], 256)
    axes = figure.axes[0]
    assert not axes.axison and axes.lines and not any(t.get_visible() for t in figure.texts)
    assert [line.get_linewidth() * figure.dpi / 72 for line in axes.lines] == [2.0]  # pixels
    assert tuple(figure.get_size_inches() * figure.dpi) == (256, 192)
    assert figure.get_facecolor()[3] == 0  # no background: the file manager's own shows
    assert [line.get_color() for line in axes.lines] == [THUMBNAIL_BLUE]
    large = thumbnail([dataset(peak(2.01), name="x")], 1024)
    assert [line.get_linewidth() * large.dpi / 72 for line in large.axes[0].lines] == [8.0]


def test_thumbnail_is_the_metabolite_range_with_the_whole_line_inside():
    data = dataset(peak(4.7, 40.0) + peak(2.01) + peak(3.03, 0.8), name="x")  # water left over
    [whole] = Preview([data]).figure.axes[0].lines  # the picture leaves out what is too tall
    assert not np.isfinite(whole.get_ydata()).all()
    axes = thumbnail([data], 256).axes[0]
    assert axes.get_xlim() == (4.2, 0.2)
    [line] = axes.lines
    assert np.isfinite(line.get_ydata()).all()
    low, high = axes.get_ylim()
    assert low <= line.get_ydata().min() and line.get_ydata().max() <= high


@pytest.mark.parametrize("platform", sorted({sys.platform, "linux"}))
def test_browser_opens_the_page_or_one_saying_why_there_is_none(tmp_path, monkeypatch, platform):
    opened = []

    def browser(url):  # reads the page as a web browser would: a file, or what is served once
        reader = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        opened.append((url, reader.open(url, timeout=30).read().decode("utf-8")))
        return True

    monkeypatch.setattr("webbrowser.open", browser)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr("sys.platform", platform)
    assert main(["preview", str(mrs_file(tmp_path)), "--browser"]) == 0
    url, page = opened[-1]
    assert url.endswith("/svs.nii.gz.html") and ">Spectrum</label>" in page
    assert url.startswith("http://127.0.0.1:" if platform == "linux" else "file:")
    other = tmp_path / "notes.dat"
    other.write_bytes(b"\x00\x01" * 100)
    monkeypatch.setattr("sys.stderr", None)  # as when Windows starts it without a console
    assert main(["preview", str(other), "--browser"]) == 2
    url, page = opened[-1]
    assert "<h1>notes.dat</h1>" in page and "notes.dat has no page" in page
    if platform == "linux":  # nothing stays behind, and the address answers no second time
        assert not list(tmp_path.glob("miox-*"))
        with pytest.raises(urllib.error.URLError):
            browser(url)


def test_browser_clears_the_pages_of_earlier_days(tmp_path, monkeypatch):
    monkeypatch.setattr("webbrowser.open", lambda url: None)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    old, new, other = (tmp_path / name / "file.html" for name in ("miox-old", "miox-new", "x"))
    for page in (old, new, other):
        page.parent.mkdir()
        page.write_text("page")
    for page in (old, other):
        os.utime(page, (0, 0))
    main(["preview", str(mrs_file(tmp_path)), "--browser"])
    assert not old.parent.exists() and new.exists() and other.exists()


@pytest.mark.parametrize("tags", [("DIM_COIL", "DIM_DYN", None), (None, None, None)])
def test_preview_draws(tags):
    data = peak(2.01).reshape(-1, 1, 1) * np.ones((1, 2, 3)) if tags[0] else peak(2.01)
    figure = Preview([dataset(data, tags)], "file.dat").figure
    assert figure.texts[0].get_text() == "file.dat"
