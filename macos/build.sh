#!/bin/bash
# Builds MIOX.app: a small host app carrying the Quick Look extension, which holds a standalone
# Python with MIOX installed and runs it inside its own process (a sandboxed extension may not
# start other programs), and the thumbnail extension, which gives Finder the pictures of MR data
# files with that same Python. Built for the processor it runs on. Signed ad hoc, not notarized.
# Usage: macos/build.sh [--quick] [--install] [--dmg]
#   --quick    keep the bundled Python of the last build (Swift and Info.plist changes only)
#   --install  copy the app to ~/Applications, register the extension and reset Quick Look.
#   --dmg      pack the app into a disk image for other Macs (drag to Applications, open once).
# Before installing, macos/Tests/CancellationTest.swift tests the extension's cancellation.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/macos"
BUILD="$SRC/build"
APP="$BUILD/MIOX.app"
APPEX="$APP/Contents/PlugIns/MIOXQuickLook.appex"
THUMBNAILS="$APP/Contents/PlugIns/MIOXThumbnail.appex"
PYTHON_VERSION="3.12"
version() { sed -n 's/^__version__ = "\(.*\)"/\1/p' "$1"; }  # __version__ of a miox/__init__.py
VERSION="$(version "$ROOT/miox/__init__.py")"
BUILD_NUMBER="$(git -C "$ROOT" rev-list --count HEAD)"  # CFBundleVersion: rises with every commit
ARCH="$(uname -m)"  # of the Mac it runs on: arm64 (Apple silicon) or x86_64 (Intel)
TARGET="$ARCH-apple-macos12.3"

# file extensions claimed for MR data that macOS has no type for, and the system's own types;
# public.data catches files without an extension (Philips XX_0001, Bruker fid/2dseq/ser), which
# MIOX declines at once when they are not MR data
EXTENSIONS=(dat 7 rda sdat spar ima basis coord table print mrui dpt ddf cmplx rsd rsp mrd data
            list mat jdx dx jdf tnt ft ft2 ucsf nmrml h5 nii mgz mgh nrrd nhdr mha mhd
            seq trk tck trx tt gii srf mz3 puls resp ecg ext acq pta tfm lta v16 fmr stc real
            cplx short
            mif mnc par rec brik head afni jnii bnii vti vtk gipl fdf fre idf int2 spr sdt
            ft1 ft3 ft4 pipe 1d sec csdf spe h2o lab sin job0 gep dps mdt
            trf vmr vtc vmp smp voi mtc poi glm ssm prt sdm fib tsf
            label annot curv sulc thickness inflated pial white sphere orig smoothwm
            exar1 examcard pro mode ymf phantom fts v mod con src)
TYPES=(io.github.julianmer.miox.mr-data org.nema.dicom gov.nih.nifti-1 org.gnu.gnu-zip-archive
       org.napari.napari.h5 com.mathworks.workspace public.data)
# thumbnails not of files without an extension (Finder would ask about every such file it lists)
# and not of DICOM, where macOS uses its own thumbnail whatever is claimed here
THUMBNAIL_TYPES=(io.github.julianmer.miox.mr-data gov.nih.nifti-1 org.gnu.gnu-zip-archive
                 org.napari.napari.h5 com.mathworks.workspace)

QUICK=0 INSTALL=0 DMG=0
for arg in "$@"; do
    case "$arg" in
        --quick) QUICK=1 ;;
        --install) INSTALL=1 ;;
        --dmg) DMG=1 ;;
        *) echo "unknown option $arg" >&2; exit 1 ;;
    esac
done
if [[ $QUICK == 1 && -x "$APPEX/Contents/Resources/python/bin/python3" ]]; then
    echo "== Keeping the bundled Python"
    # labelled with the MIOX the bundle holds, not the one in the repository
    VERSION="$(version \
        "$APPEX"/Contents/Resources/python/lib/python*/site-packages/miox/__init__.py)"
else
    QUICK=0
    rm -rf "$BUILD"
fi
[[ -n $VERSION ]] || { echo "no __version__ found for the app's version" >&2; exit 1; }
mkdir -p "$APP/Contents/MacOS" "$APPEX/Contents/MacOS" "$APPEX/Contents/Resources" \
    "$THUMBNAILS/Contents/MacOS"

PY="$APPEX/Contents/Resources/python/bin/python3"
if [[ $QUICK == 0 ]]; then
echo "== Python $PYTHON_VERSION with MIOX"
uv python install "cpython-$PYTHON_VERSION-macos-${ARCH/arm64/aarch64}" \
    --install-dir "$BUILD/pythons" >/dev/null
cp -R "$(ls -d "$BUILD"/pythons/cpython-"$PYTHON_VERSION"*/ | head -1)" "$APPEX/Contents/Resources/python"
# the packages as built for the macOS the app asks for, not for that of the Mac it is built on
MACOSX_DEPLOYMENT_TARGET=12.3 uv pip install --quiet --python "$PY" --break-system-packages \
    --python-platform "${ARCH/arm64/aarch64}-apple-darwin" "$ROOT"
rm -rf "$BUILD/pythons"
LIB="$APPEX/Contents/Resources/python/lib"
newest="$(grep -h "^Tag:.*macosx_" "$LIB/python$PYTHON_VERSION/site-packages"/*.dist-info/WHEEL \
    | sed 's/.*macosx_\([0-9]*\)_.*/\1/' | sort -n | tail -1)"
[[ $newest -le 12 ]] || { echo "a package asks for macOS $newest, the app for 12" >&2; exit 1; }
# what a preview never runs: test suites, installers, Tk and IDLE, C headers
find "$LIB/python$PYTHON_VERSION/site-packages" -type d \( -name tests -o -name test \) -prune \
    -exec rm -rf {} +
rm -rf "$LIB/python$PYTHON_VERSION"/{test,idlelib,tkinter,turtledemo,ensurepip} \
    "$LIB/python$PYTHON_VERSION/site-packages"/pip "$LIB/python$PYTHON_VERSION/site-packages"/pip-* \
    "$LIB"/tcl9* "$LIB"/tk9* "$LIB"/itcl* "$LIB"/thread* "$LIB"/libtcl* \
    "$APPEX/Contents/Resources/python/include"
# matplotlib's font list, of the fonts it brings itself: handed to matplotlib by the extensions,
# whose first picture would otherwise wait many seconds while it lists the fonts of the Mac
MPLCONFIGDIR="$BUILD/fonts" "$PY" -I -c '
import glob, json, os, sys
import matplotlib.font_manager
[made] = glob.glob(os.environ["MPLCONFIGDIR"] + "/fontlist-*.json")
fonts = json.load(open(made))
for kind in ("ttflist", "afmlist"):
    fonts[kind] = [font for font in fonts[kind] if not os.path.isabs(font["fname"])]
json.dump(fonts, open(os.path.join(sys.argv[1], os.path.basename(made)), "w"))
' "$APPEX/Contents/Resources/python"
rm -rf "$BUILD/fonts"
# the sandbox cannot write bytecode into the bundle: compile it now, valid whatever the file times
"$PY" -m compileall -q -j 0 --invalidation-mode unchecked-hash "$APPEX/Contents/Resources/python/lib"
fi

echo "== Swift"
plist() {  # Info.plist with the version, build number, extensions and types filled in
    local items="$2" indent="$3" text=""
    for item in $items; do text+="$indent<string>$item</string>\n"; done
    sed -e "s/__VERSION__/$VERSION/" -e "s/__BUILD__/$BUILD_NUMBER/" \
        -e "s/__SDK__/$(xcrun --sdk macosx --show-sdk-version)/g" \
        -e "s/__SDKBUILD__/$(xcrun --sdk macosx --show-sdk-build-version)/" "$1" | awk -v key="$4" -v text="$text" \
        '$0 ~ key { printf "%s", text; next } { print }'
}
plist "$SRC/App/Info.plist" "${EXTENSIONS[*]}" "                    " "__EXTENSIONS__" \
    > "$APP/Contents/Info.plist"
plist "$SRC/QuickLook/Info.plist" "${TYPES[*]}" "                " "__TYPES__" \
    > "$APPEX/Contents/Info.plist"
plist "$SRC/Thumbnail/Info.plist" "${THUMBNAIL_TYPES[*]}" "                " "__TYPES__" \
    > "$THUMBNAILS/Contents/Info.plist"
# the app's icon: the logo, in the sizes macOS asks for
ICONS="$BUILD/MIOX.iconset"
rm -rf "$ICONS" && mkdir -p "$ICONS" "$APP/Contents/Resources"
for size in 16 32 128 256 512; do
    sips -z $size $size "$ROOT/assets/logo.png" --out "$ICONS/icon_${size}x$size.png" >/dev/null
    sips -z $((2 * size)) $((2 * size)) "$ROOT/assets/logo.png" \
        --out "$ICONS/icon_${size}x$size@2x.png" >/dev/null
done
iconutil -c icns -o "$APP/Contents/Resources/MIOX.icns" "$ICONS"
rm -rf "$ICONS"
swiftc -O -target "$TARGET" -o "$APP/Contents/MacOS/MIOX" "$SRC/App/main.swift"
swiftc -O -target "$TARGET" -parse-as-library -application-extension \
    -module-name MIOXQuickLook -framework QuickLookUI \
    -Xlinker -e -Xlinker _NSExtensionMain \
    -o "$APPEX/Contents/MacOS/MIOXQuickLook" \
    "$SRC/QuickLook/EmbeddedPython.swift" "$SRC/QuickLook/PreviewProvider.swift"
swiftc -O -target "$TARGET" -parse-as-library -application-extension \
    -module-name MIOXThumbnail -framework QuickLookThumbnailing \
    -Xlinker -e -Xlinker _NSExtensionMain \
    -o "$THUMBNAILS/Contents/MacOS/MIOXThumbnail" \
    "$SRC/QuickLook/EmbeddedPython.swift" "$SRC/Thumbnail/ThumbnailProvider.swift"

echo "== Signing (ad hoc, this Mac only)"
codesign --force --sign - --entitlements "$SRC/QuickLook/QuickLook.entitlements" "$APPEX"
codesign --force --sign - --entitlements "$SRC/QuickLook/QuickLook.entitlements" "$THUMBNAILS"
codesign --force --sign - "$APP"
du -sh "$APP"

echo "== Cancellation test (the extension's code without Quick Look, ten synthetic tracts)"
TEST="$BUILD/cancellation"
rm -rf "$TEST" && mkdir -p "$TEST/files" "$TEST/tmp"
cat "$SRC/QuickLook/EmbeddedPython.swift" "$SRC/QuickLook/PreviewProvider.swift" \
    "$SRC/Tests/CancellationTest.swift" > "$TEST/main.swift"
swiftc -O -target "$TARGET" -framework QuickLookUI -o "$TEST/test" "$TEST/main.swift"
ln -s "$APPEX/Contents/Resources/python" "$TEST/python"  # where the extension looks for it
PYTHONDONTWRITEBYTECODE=1 "$PY" -I -c '
import sys, numpy as np, nibabel as nib
rng = np.random.default_rng(0)
for i in range(10):
    lines = np.cumsum(rng.standard_normal((20000, 150, 3), dtype=np.float32), axis=1)
    lines += rng.uniform(-60, 60, (20000, 1, 3)).astype(np.float32)
    nib.streamlines.save(nib.streamlines.Tractogram(list(lines), affine_to_rasmm=np.eye(4)),
                         f"{sys.argv[1]}/{i + 1:02d}.tck")' "$TEST/files"
TMPDIR="$TEST/tmp/" "$TEST/test" 0.1 "$TEST"/files/*.tck

if [[ $INSTALL == 1 ]]; then
    echo "== Installing to ~/Applications"
    mkdir -p "$HOME/Applications"
    rm -rf "$HOME/Applications/MIOX.app"
    ditto "$APP" "$HOME/Applications/MIOX.app"
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister \
        -f "$HOME/Applications/MIOX.app"
    pluginkit -a "$HOME/Applications/MIOX.app/Contents/PlugIns/MIOXQuickLook.appex"
    pluginkit -a "$HOME/Applications/MIOX.app/Contents/PlugIns/MIOXThumbnail.appex"
    pluginkit -e use -i io.github.julianmer.miox.quicklook
    pluginkit -e use -i io.github.julianmer.miox.thumbnail
    qlmanage -r >/dev/null && qlmanage -r cache >/dev/null
    echo "Installed. Select a spectroscopy file in Finder and press space."
fi

if [[ $DMG == 1 ]]; then
    echo "== Disk image"
    STAGE="$BUILD/dmg"
    rm -rf "$STAGE" && mkdir -p "$STAGE"
    ditto "$APP" "$STAGE/MIOX.app"
    ln -s /Applications "$STAGE/Applications"
    hdiutil create -quiet -ov -volname "MIOX $VERSION" -srcfolder "$STAGE" -format UDZO \
        "$BUILD/MIOX-$VERSION-$ARCH.dmg"
    rm -rf "$STAGE"
    ls -lh "$BUILD/MIOX-$VERSION-$ARCH.dmg"
fi
