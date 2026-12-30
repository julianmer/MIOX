####################################################################################################
#                                              cli.py                                              #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 01/10/26                                                                                #
#                                                                                                  #
# Purpose: Console entry point for the ``miox`` command: ``info`` (what a file holds: data         #
#          shape, standard keys and their sources), ``sniff`` (format of files or directories),    #
#          ``audit`` (metadata coverage tables of a file), ``view`` (a quick look at what a file   #
#          holds, in a window or saved to a file), ``preview`` (one picture of a spectroscopy      #
#          file, or the Quick Look page of a file of any kind) and ``thumbnail`` (the small        #
#          picture of a file for a file manager).                                                  #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path

# own
from miox import __version__
from miox.audit import Auditor
from miox.data import (
    FitResult,
    MRImage,
    MRSData,
    NoiseCovariance,
    Phantom,
    PhysioData,
    PriorSet,
    Protocol,
    PulseSequence,
    RawData,
    RelaxationData,
    RFPulse,
    Surface,
    Tractogram,
    Transform,
)
from miox.readers import Loader, ReaderError
from miox.sniffing import Format, Kind, Sniffer


#**************************************************************************************************#
#                                               CLI                                                #
#**************************************************************************************************#
#                                                                                                  #
# The ``miox`` command line: one method per subcommand, each returning the exit status.            #
#                                                                                                  #
#**************************************************************************************************#
class CLI:
    NOT_SPECTROSCOPY = (Kind.IMAGING, Kind.TRACTOGRAM, Kind.SURFACE, Kind.TRANSFORM, Kind.PHYSIO,
                        Kind.SEQUENCE, Kind.PROTOCOL, Kind.PHANTOM, Kind.RELAXOMETRY)
    def __init__(self):
        self.parser = argparse.ArgumentParser(prog="miox", description="Open any MR file.")
        self.parser.add_argument("--version", action="version", version=f"miox {__version__}")
        commands = self.parser.add_subparsers(dest="command", required=True)

        info = commands.add_parser("info", help="data shape, standard keys and their sources")
        info.add_argument("paths", nargs="+", type=Path)
        info.add_argument("--json", action="store_true", help="one JSON object per dataset")
        info.set_defaults(func=self.info)

        sniff = commands.add_parser("sniff", help="identify the format of files or directories")
        sniff.add_argument("paths", nargs="+", type=Path)
        sniff.add_argument("--json", action="store_true", help="one JSON object per line")
        sniff.set_defaults(func=self.sniff)

        audit = commands.add_parser("audit", help="metadata coverage tables for a file, one per "
                                    "vendor header (Markdown)")
        audit.add_argument("path", type=Path)
        audit.set_defaults(func=self.audit)

        view = commands.add_parser("view", help="quick look in a window or saved to a file")
        view.add_argument("paths", nargs="+", type=Path)
        view.add_argument("--save", type=Path, help="save to this file instead of a window "
                          "(several datasets: name-1.png, name-2.png, ...)")
        view.set_defaults(func=self.view)

        preview = commands.add_parser("preview", help="one picture of a spectroscopy file; with "
                                      "--to x.html the Quick Look page of a file of any kind")
        preview.add_argument("path", type=Path)
        preview.add_argument("--to", default=None, help="file to write (format by suffix: html "
                             "for the Quick Look page, pdf, png, svg), or - for PDF on standard "
                             "output; default: a window")
        preview.add_argument("--browser", action="store_true", help="open the Quick Look page "
                             "of the file in the web browser")
        preview.set_defaults(func=self.preview)

        thumbnail = commands.add_parser("thumbnail", help="the small picture of a file for a "
                                        "file manager (PNG): spectroscopy data and images")
        thumbnail.add_argument("path", type=Path)
        thumbnail.add_argument("to", type=Path)
        thumbnail.add_argument("--size", type=int, default=256, help="pixels of its longer side")
        thumbnail.set_defaults(func=self.thumbnail)

    def run(self, argv: list[str] | None = None) -> int:
        args = self.parser.parse_args(argv)
        try:
            return args.func(args)
        except FileNotFoundError as e:
            print(f"miox: no such file or folder: {e}", file=sys.stderr)
            return 1

    @staticmethod
    def _failed(command: str, path: Path, e: Exception) -> None:
        """Why ``path`` could not be read, on standard error."""
        if isinstance(e, FileNotFoundError):
            text = f"no such file or folder: {path}"
        elif isinstance(e, ReaderError):
            text = str(e)
        else:
            text = f"{path}: {type(e).__name__}: {e}"
        print(f"miox {command}: {text}", file=sys.stderr)

    def info(self, args: argparse.Namespace) -> int:
        """Summary of every dataset in every path; status 1 if any path cannot be read."""
        loader = Loader()
        status = 0
        for path in args.paths:
            try:
                datasets = loader.load(path)
            except (ReaderError, OSError) as e:
                self._failed("info", path, e)
                status = 1
                continue
            for d in datasets:
                print(json.dumps(self._finite(d.to_dict()), default=str) if args.json
                      else self._describe(d))
        return status

    @classmethod
    def _finite(cls, value):
        """The summary with every float that is not finite as None (JSON has no NaN)."""
        if isinstance(value, dict):
            return {k: cls._finite(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._finite(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def _describe(self, d) -> str:
        lines = [f"{d.provenance.paths[0]}: {d.provenance.format} ({d.provenance.reader})"]
        if isinstance(d, RawData):
            trajectory = ", with trajectory" if d.trajectory is not None else ""
            waveforms = f", {len(d.waveforms)} waveforms" if d.waveforms else ""
            lines.append(
                f"  {d.name}: {d.n_readouts} readouts x {d.n_coils} coils x "
                f"{d.data.shape[-1]} samples, {d.data.dtype}{trajectory}{waveforms}"
            )
        elif isinstance(d, MRImage):
            dims = " ".join(f"{name}={n}" for name, n in zip(d.dims, d.shape, strict=True))
            sizes = " x ".join(f"{v:.4g}" for v in d.voxel_sizes)
            lines.append(f"  {d.name}: {dims}, {d.data.dtype}, voxels {sizes} mm")
        elif isinstance(d, PriorSet):
            lines.append(f"  {d.name}: {len(d.metabolites)} metabolites, {len(d.lines)} lines")
        elif isinstance(d, Protocol):
            where = f" in {' / '.join(d.location)}" if d.location else ""
            lines.append(f"  protocol {d.name}{where}")
        elif isinstance(d, Phantom):
            lines.append(f"  {d.name}: {d.n_spins} spins, {', '.join(d.properties)}")
        elif isinstance(d, Tractogram):
            lines.append(f"  {d.name}: {d.n_streamlines} streamlines, {d.n_points} "
                         f"points ({d.space})")
        elif isinstance(d, Surface):
            faces = f", {d.faces.shape[0]} faces" if d.faces is not None else ""
            data = ", ".join(list(d.vertex_data) + list(d.labels))
            lines.append(f"  {d.name}: {d.n_vertices} vertices{faces}{', ' + data if data else ''}")
        elif isinstance(d, Transform):
            lines.append(f"  {d.name}: {d.kind} transform ({d.convention})")
        elif isinstance(d, PhysioData):
            rate = f" at {d.sampling_frequency:g} Hz" if d.sampling_frequency else ""
            events = "".join(f", {len(v)} {k}" for k, v in d.events.items())
            channels = ", ".join(d.channels)
            lines.append(f"  {d.name}: {d.n_samples} samples of {channels}{rate}{events}")
        elif isinstance(d, RFPulse):
            duration = f", {d.duration * 1e3:.4g} ms" if d.duration is not None else ""
            lines.append(f"  {d.name}: RF pulse, {d.n_samples} samples{duration}, "
                         f"amplitude in {d.amplitude_unit}")
        elif isinstance(d, RelaxationData):
            curves = f" x {d.n_curves} curves" if d.n_curves > 1 else ""
            lines.append(f"  {d.name}: {d.sequence} relaxation, {d.n_points} points{curves}")
        elif isinstance(d, NoiseCovariance):
            lines.append(
                f"  {d.name}: noise covariance of {d.n_coils} channels, {d.sample_count} samples"
            )
        elif isinstance(d, PulseSequence):
            events = ", ".join(f"{len(t)} {n}" for n, t in d.events.items())
            duration = f", {d.duration:.4g} s" if d.duration is not None else ""
            pulseq = f"Pulseq {d.version}, " if d.provenance.format == Format.PULSEQ else ""
            lines.append(f"  {d.name}: {pulseq}{d.n_blocks} blocks{duration}; {events}")
        elif isinstance(d, FitResult):
            voxel = f", voxel {d.voxel}" if d.voxel else ""
            curves = f", curves: {', '.join(d.curves)}" if d.curves else ""
            lines.append(f"  {d.name}: {len(d.rows)} metabolites{voxel}{curves}")
            lines.extend(f"    {name}: {value}" for name, value in d.diagnostics.items())
        else:
            dims = " ".join(f"{name}={n}" for name, n in zip(d.dims, d.shape, strict=True))
            width = "" if d.spectral_width is None else f" ({d.spectral_width:.6g} Hz)"
            lines += [f"  {d.name}: {dims}", f"    {d.acquisition()}{width}, {d.n_points} points"]
        width = max((len(key) for key in d.meta), default=0)
        for key, value in d.meta.items():
            text = json.dumps(value, default=str)
            if len(text) > 50:
                text = text[:49] + "…"
            lines.append(f"    {key:<{width}}  {text:<50}  {d.meta.source[key]}")
        lines.append(f"    vendor header: {len(d.meta.vendor_fields())} fields")
        lines.extend(f"    note: {note}" for note in d.provenance.notes)
        return "\n".join(lines)

    def sniff(self, args: argparse.Namespace) -> int:
        """One line (or JSON object) per path; status 1 if any path is unknown or missing."""
        sniffer = Sniffer()
        status = 0
        for path in args.paths:
            try:
                result = sniffer.sniff(path)
            except OSError as e:
                self._failed("sniff", path, e)
                status = 1
                continue
            if result.format == Format.UNKNOWN:
                status = 1
            print(json.dumps(result.to_dict()) if args.json else result)
        return status

    def audit(self, args: argparse.Namespace) -> int:
        """Coverage tables as Markdown, one per vendor header; status 2 if the file cannot be
        read."""
        try:
            print("\n".join(c.to_markdown() for c in Auditor().audit(args.path)), end="")
        except (ReaderError, OSError) as e:
            self._failed("audit", args.path, e)
            return 2
        return 0

    def view(self, args: argparse.Namespace) -> int:
        """Every dataset that has a view; status 1 if a path cannot be read or nothing is shown."""
        from miox.viewer import VIEWS, show, view  # matplotlib only when viewing

        loader = Loader()
        status, datasets = 0, []
        for path in args.paths:
            try:
                loaded = loader.load(path)
            except (ReaderError, OSError) as e:
                self._failed("view", path, e)
                status = 1
                continue
            for d in loaded:
                if isinstance(d, tuple(VIEWS)):
                    datasets.append(d)
                else:
                    print(f"miox view: no view for {type(d).__name__} yet ({d.name})",
                          file=sys.stderr)
        if not datasets:
            return 1
        if args.save is None:
            show(datasets)
        elif len(datasets) == 1:
            view(datasets[0], args.save)
        else:
            for n, d in enumerate(datasets, 1):
                view(d, args.save.with_name(f"{args.save.stem}-{n}{args.save.suffix}"))
        return status


    def preview(self, args: argparse.Namespace) -> int:
        """Status 2 when the file holds no spectroscopy data (files whose format cannot hold any
        are declined before loading), 1 when it cannot be read."""
        from miox.preview import Preview  # matplotlib only when previewing
        from miox.quicklook import Oversize, load, write

        if args.browser:
            return self._browse(args.path)
        sniffed = Sniffer().sniff(args.path)
        page = bool(args.to) and str(args.to).endswith(".html")  # the Quick Look page: every kind
        declined = set() if page else set(self.NOT_SPECTROSCOPY)
        if sniffed.format == Format.UNKNOWN or sniffed.kind in declined:
            what = "has no page" if page else "is not spectroscopy"
            print(f"miox preview: {args.path.name} {what} ({sniffed.format})", file=sys.stderr)
            return 2
        if page:
            try:
                datasets, notes = load(args.path)
                write(datasets, args.path.name, args.to, source=args.path, notes=notes)
            except (ReaderError, ValueError) as e:
                print(f"miox preview: {e}", file=sys.stderr)
                return 1 if isinstance(e, ReaderError) else 2
            return 0
        window = None
        if args.to is None:
            import matplotlib.pyplot as plt

            window = plt.figure(figsize=Preview.SIZE)
        try:
            datasets, notes = load(args.path)  # what the page of the file shows
        except ReaderError as e:
            print(f"miox preview: {e}", file=sys.stderr)
            return 1
        if any(isinstance(d, Oversize) for d in datasets):
            print(f"miox preview: {args.path.name} is too large for a preview; to view it, "
                  f"run: miox view {args.path}", file=sys.stderr)
            return 2
        if not any(isinstance(d, MRSData) for d in datasets):
            print(f"miox preview: {args.path.name} holds no spectroscopy data", file=sys.stderr)
            return 2
        figure = Preview(datasets, args.path.name, window, args.path, notes).figure
        if window is not None:
            plt.show()
        elif args.to == "-":
            buffer = io.BytesIO()
            figure.savefig(buffer, format="pdf")
            sys.stdout.buffer.write(buffer.getvalue())
        else:
            figure.savefig(args.to, dpi=150)
        return 0

    def _browse(self, path: Path) -> int:
        """The Quick Look page of the file in the web browser, for opening a file from a file
        manager: a file without a page gets one that says why, so there is always an answer."""
        import contextlib
        import shutil
        import tempfile
        import time
        import webbrowser

        from miox.quicklook import document

        for page in Path(tempfile.gettempdir()).glob("miox-*/*.html"):  # pages of earlier days
            if time.time() - page.stat().st_mtime > 86400:
                shutil.rmtree(page.parent, ignore_errors=True)
        out = Path(tempfile.mkdtemp(prefix="miox-")) / f"{path.name}.html"
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            status = self.preview(argparse.Namespace(path=path, to=str(out), browser=False))
        if status:
            if sys.stderr:  # none when Windows starts the command without a console
                sys.stderr.write(said.getvalue())
            out.write_text(document(path.name, said.getvalue().strip(), []), encoding="utf-8")
        if sys.platform.startswith("linux"):
            self._serve(out)
            shutil.rmtree(out.parent, ignore_errors=True)
        else:
            webbrowser.open(out.as_uri())
        return status

    @staticmethod
    def _serve(page: Path, patience: float = 60.0) -> None:
        """Opens the page in the web browser from an address of this computer, which answers
        once: a browser installed as a snap or Flatpak cannot read a file in the temporary
        folder. The address holds a secret, so no other user of the computer gets the page."""
        import http.server
        import secrets
        import threading
        import webbrowser
        from urllib.parse import quote

        body = page.read_bytes()
        address = f"/{secrets.token_urlsafe(16)}/{quote(page.name)}"
        served = threading.Event()

        class Once(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != address:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                served.set()

            def log_message(self, *args):
                pass

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Once) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            if webbrowser.open(f"http://127.0.0.1:{server.server_port}{address}"):
                served.wait(patience)
            server.shutdown()

    def thumbnail(self, args: argparse.Namespace) -> int:
        """Status 2 when the file has no thumbnail (neither spectroscopy data nor an image, or
        larger than THUMBNAIL_LIMIT, which a file manager would read for every file it lists),
        1 when it cannot be read."""
        from miox.preview import THUMBNAIL_LIMIT, thumbnail  # matplotlib only when drawing
        from miox.quicklook import Oversize, load

        if Sniffer().sniff(args.path).format == Format.UNKNOWN:
            print(f"miox thumbnail: {args.path.name} is of no known format", file=sys.stderr)
            return 2
        if Oversize.bytes(args.path) > THUMBNAIL_LIMIT:
            print(f"miox thumbnail: {args.path.name} is too large for a thumbnail",
                  file=sys.stderr)
            return 2
        try:
            datasets, notes = load(args.path)
        except ReaderError as e:
            print(f"miox thumbnail: {e}", file=sys.stderr)
            return 1
        figure = thumbnail(datasets, args.size, args.path.name, args.path, notes)
        if figure is None:
            print(f"miox thumbnail: {args.path.name} has no thumbnail", file=sys.stderr)
            return 2
        figure.savefig(args.to, dpi=figure.dpi, format="png")
        return 0


#**************************************************************************************************#
#                                               main                                               #
#**************************************************************************************************#
#                                                                                                  #
# Console-script entry point.                                                                      #
#                                                                                                  #
#**************************************************************************************************#
def main(argv: list[str] | None = None) -> int:
    return CLI().run(argv)


if __name__ == "__main__":
    sys.exit(main())
