#!/bin/bash
# Builds the MIOX package for Debian and Ubuntu (.deb): a standalone Python with MIOX under
# /usr/lib/miox, the miox command, the file type of MR data, the thumbnailer of file managers and
# the "MIOX Preview" entry of their "Open with" menus, which opens the Quick Look page of a file
# in the web browser. Run on Linux, for the architecture it runs on. Usage: linux/build.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/linux"
BUILD="$SRC/build"
PKG="$BUILD/package"
HOME_DIR="$PKG/usr/lib/miox"
PYTHON_VERSION="3.12"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/miox/__init__.py")"
[[ -n $VERSION ]] || { echo "no __version__ found for the package's version" >&2; exit 1; }
ARCH="$(dpkg --print-architecture)"

# the file extensions MIOX claims on every system: the list of the macOS build
eval "$(sed -n '/^EXTENSIONS=(/,/)/p' "$ROOT/macos/build.sh")"
# what Linux already has a type for and MR data are stored in; the others get the MR data type
KNOWN_TYPES=(application/dicom application/x-hdf application/x-mif application/x-matlab-data)

rm -rf "$BUILD"
mkdir -p "$HOME_DIR" "$PKG/DEBIAN" "$PKG/usr/bin" "$PKG/usr/share/mime/packages" \
    "$PKG/usr/share/thumbnailers" "$PKG/usr/share/applications" \
    "$PKG/usr/share/icons/hicolor/256x256/apps"

echo "== Python $PYTHON_VERSION with MIOX"
uv python install "$PYTHON_VERSION" --install-dir "$BUILD/pythons" >/dev/null
cp -R "$(ls -d "$BUILD"/pythons/cpython-"$PYTHON_VERSION"*/ | head -1)" "$HOME_DIR/python"
rm -rf "$BUILD/pythons"
PY="$HOME_DIR/python/bin/python3"
# built from a copy, so that the build leaves nothing in the repository
mkdir "$BUILD/source"
cp -R "$ROOT"/{miox,pyproject.toml,README.md,LICENSE,THIRD_PARTY_LICENSES,MANIFEST.in} \
    "$BUILD/source"
uv pip install --quiet --python "$PY" --break-system-packages "$BUILD/source"
rm -rf "$BUILD/source"
# what a preview never runs: test suites, installers, Tk and IDLE, C headers
LIB="$HOME_DIR/python/lib"
find "$LIB/python$PYTHON_VERSION/site-packages" -type d \( -name tests -o -name test \) -prune \
    -exec rm -rf {} +
SITE="$LIB/python$PYTHON_VERSION/site-packages"
rm -rf "$LIB/python$PYTHON_VERSION"/{test,idlelib,tkinter,turtledemo,ensurepip} \
    "$SITE"/pip "$SITE"/pip-* \
    "$LIB"/tcl9* "$LIB"/tk9* "$LIB"/itcl* "$LIB"/thread* "$LIB"/libtcl* "$HOME_DIR/python/include"
# users cannot write bytecode under /usr: compile it now, valid whatever the file times
"$PY" -I -m compileall -q -j 0 --invalidation-mode unchecked-hash "$LIB"
# a thumbnailer may run in a sandbox without a home folder, where matplotlib would list the
# fonts anew for every file: the list is made here, of the fonts matplotlib brings itself
MPLCONFIGDIR="$BUILD/fonts" "$PY" -I -c "import matplotlib.font_manager"
cp "$BUILD"/fonts/fontlist-*.json "$HOME_DIR/"
rm -rf "$BUILD/fonts"

echo "== Commands, file type, thumbnailer, Open with"
cat > "$PKG/usr/bin/miox" <<'SH'
#!/bin/sh
exec /usr/lib/miox/python/bin/python3 -I -m miox "$@"
SH
cat > "$HOME_DIR/thumbnail" <<'SH'
#!/bin/sh
# thumbnail <file> <picture> <pixels>: matplotlib gets a folder of its own with the font list
dir="$(mktemp -d)" || exit 1
trap 'rm -rf "$dir"' EXIT
cp /usr/lib/miox/fontlist-*.json "$dir"
# a sandbox hands the file over under a name with its last extension only: of the claimed
# extensions, .gz is then a compressed NIfTI file, which is read by its full extension (a copy:
# a link would be followed back to the other name), unless it is larger than what gets a thumbnail
case "$1" in
    *.nii.gz) ;;
    *.gz) [ "$(stat -c %s "$1")" -le 67108864 ] || exit 2
          cp "$1" "$dir/file.nii.gz" && set -- "$dir/file.nii.gz" "$2" "$3" ;;
esac
MPLCONFIGDIR="$dir" /usr/lib/miox/python/bin/python3 -I -m miox thumbnail "$1" "$2" --size "$3"
SH
chmod 755 "$PKG/usr/bin/miox" "$HOME_DIR/thumbnail"

{
    echo '<?xml version="1.0" encoding="UTF-8"?>'
    echo '<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">'
    echo '  <mime-type type="application/x-miox">'
    echo '    <comment>MR data</comment>'
    # a weight below the usual 50: an extension that has a type keeps it
    for extension in "${EXTENSIONS[@]}" nii.gz; do
        echo "    <glob pattern=\"*.$extension\" weight=\"30\"/>"
    done
    echo '  </mime-type>'
    echo '</mime-info>'
} > "$PKG/usr/share/mime/packages/miox.xml"
TYPES="application/x-miox;$(IFS=';'; echo "${KNOWN_TYPES[*]}");"
sed "s|__TYPES__|$TYPES|" "$SRC/miox.thumbnailer" > "$PKG/usr/share/thumbnailers/miox.thumbnailer"
sed "s|__TYPES__|$TYPES|" "$SRC/miox.desktop" > "$PKG/usr/share/applications/miox.desktop"
"$PY" -I -c "
import sys
from PIL import Image
Image.open(sys.argv[1]).resize((256, 256), Image.LANCZOS).save(sys.argv[2])" \
    "$ROOT/assets/logo.png" "$PKG/usr/share/icons/hicolor/256x256/apps/miox.png"

echo "== Package"
find "$PKG" -type d -exec chmod 755 {} +
cat > "$PKG/DEBIAN/control" <<CONTROL
Package: miox
Version: $VERSION
Architecture: $ARCH
Maintainer: J. P. Merkofer <j.p.merkofer@tue.nl>
Section: science
Priority: optional
Homepage: https://github.com/julianmer/MIOX
Installed-Size: $(du -sk "$PKG/usr" | cut -f1)
Depends: libc6 (>= 2.17)
Recommends: shared-mime-info, desktop-file-utils, xdg-utils
Description: Opens any MR file: command, thumbnails and preview
 MIOX reads MR spectroscopy, images, raw k-space, sequences, protocols and NMR
 data of every vendor. This package brings its own Python: the miox command,
 thumbnails of MR files in file managers and "Open with MIOX Preview", which
 shows the preview page of a file in the web browser.
CONTROL
DEB="$BUILD/miox_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group -Zxz "$PKG" "$DEB" >/dev/null
ls -lh "$DEB"
