#!/bin/bash
# Tests the MIOX package on a fresh Debian or Ubuntu system (run as root, in a container started
# with --privileged or on a machine): installs it, then checks the command, the file types, the
# desktop entry, "Open with MIOX Preview" and the thumbnails GNOME's own thumbnailer makes of
# files written here, inside its sandbox. Usage: linux/test.sh <package.deb> [folder for pictures]
set -euo pipefail

DEB="$(realpath "$1")"
OUT="${2:-$(mktemp -d)}"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq "$DEB" shared-mime-info desktop-file-utils xdg-utils libglib2.0-bin \
    python3-gi gir1.2-gnomedesktop-3.0 bubblewrap >/dev/null
id miox-test >/dev/null 2>&1 || useradd -m miox-test
FILES="$(su miox-test -c 'mktemp -d')"
mkdir -p "$OUT" && chmod 777 "$OUT"

echo "== Command"
[[ "$(miox --version)" == "miox $(dpkg-deb -f "$DEB" Version)" ]]
miox --version

echo "== Sample files: a spectrum, an image, a file that is no MR data"
/usr/lib/miox/python/bin/python3 -I - "$FILES" <<'PY'
import sys
import nibabel as nib
import numpy as np

folder = sys.argv[1]
t = np.arange(2048) * 2.5e-4
fid = sum(a * np.exp(2j * np.pi * (4.65 - ppm) * 123.2 * t - np.pi * 4 * t)
          for ppm, a in ((2.01, 1.0), (3.03, 0.8)))
spectrum = nib.Nifti2Image(fid.astype(np.complex64).reshape(1, 1, 1, -1), np.eye(4))
spectrum.header.set_intent(0, name="mrs_v0_9")
spectrum.header["pixdim"][4] = 2.5e-4
extension = b'{"SpectrometerFrequency": [123.2], "ResonantNucleus": ["1H"]}'
spectrum.header.extensions.append(nib.nifti1.Nifti1Extension(44, extension))
spectrum.to_filename(f"{folder}/spectrum.nii.gz")
x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in (64, 48, 16)), indexing="ij")
ball = (x ** 2 + y ** 2 + z ** 2 < 0.6).astype(np.float32) * (2 + x)
nib.Nifti1Image(ball, np.diag([2.0, 2.0, 4.0, 1.0])).to_filename(f"{folder}/image.nii")
open(f"{folder}/notes.dat", "wb").write(b"\x00\x01" * 100)
PY
chown -R miox-test "$FILES"

echo "== File types"
for name in spectrum.nii.gz image.nii notes.dat; do
    type="$(xdg-mime query filetype "$FILES/$name")"
    echo "$name: $type"
    [[ $type == application/x-miox ]]
done
[[ "$(xdg-mime query default application/x-miox)" == miox.desktop ]]
desktop-file-validate /usr/share/applications/miox.desktop

echo "== Open with MIOX Preview (a stand-in browser keeps the page it is given the address of)"
cat > /usr/local/bin/miox-test-browser <<SH
#!/bin/sh
exec /usr/lib/miox/python/bin/python3 -I -c 'import sys, urllib.request
open(sys.argv[2], "wb").write(urllib.request.urlopen(sys.argv[1], timeout=30).read())' "\$1" $OUT/page.html
SH
chmod 755 /usr/local/bin/miox-test-browser
run="$(sed -n 's/^Exec=\(.*\) %f$/\1/p' /usr/share/applications/miox.desktop)"
su miox-test -c "BROWSER=miox-test-browser $run $FILES/spectrum.nii.gz"
grep -q ">Spectrum</label>" "$OUT/page.html"
su miox-test -c "BROWSER=miox-test-browser $run $FILES/notes.dat" 2>/dev/null && exit 1
grep -q "notes.dat has no page" "$OUT/page.html"
[[ -z "$(find /tmp -maxdepth 1 -name 'miox-*')" ]] || { echo "pages left in /tmp" >&2; exit 1; }
echo "pages opened"

echo "== Thumbnails by GNOME's thumbnailer"
# its sandbox needs user namespaces: where they are not allowed, this says so
su miox-test -c "bwrap --ro-bind / / true"
cat > "$OUT/factory.py" <<'PY'
import sys

import gi

gi.require_version("GnomeDesktop", "3.0")
from gi.repository import Gio, GLib, GnomeDesktop

out, folder = sys.argv[1:]
factory = GnomeDesktop.DesktopThumbnailFactory.new(GnomeDesktop.DesktopThumbnailSize.LARGE)
sizes = {}
for name in ("spectrum.nii.gz", "image.nii", "notes.dat"):
    file = Gio.File.new_for_path(f"{folder}/{name}")
    mime = file.query_info("standard::content-type", 0, None).get_content_type()
    assert factory.can_thumbnail(file.get_uri(), mime, 0), name
    try:
        picture = factory.generate_thumbnail(file.get_uri(), mime, None)
    except GLib.Error as e:
        sizes[name] = None
        print(f"{name}: no thumbnail ({e.message})")
        continue
    picture.savev(f"{out}/{name}.png", "png", [], [])
    sizes[name] = (picture.get_width(), picture.get_height())
    print(f"{name}: {sizes[name][0]} x {sizes[name][1]}")
assert sizes == {"spectrum.nii.gz": (256, 192), "image.nii": (256, 192), "notes.dat": None}, sizes
PY
su miox-test -c "python3 $OUT/factory.py $OUT $FILES"

echo "== Removal"
apt-get remove -y -qq miox >/dev/null
[[ ! -e /usr/lib/miox && ! -e /usr/bin/miox ]]
[[ "$(xdg-mime query filetype "$FILES/image.nii")" != application/x-miox ]]
echo "All checks passed. Pictures: $OUT"
