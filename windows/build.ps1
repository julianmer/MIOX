# Builds the MIOX installer for Windows: a standalone Python with MIOX, the miox command, the
# handlers of Explorer's preview pane and thumbnails (PreviewHandler, .NET Framework 4.8 with
# WebView2) and the test program (Tests), packed by Inno Setup into
# windows\build\MIOX-<version>-setup.exe. Run on Windows with uv, the .NET SDK and Inno Setup 6
# installed. Usage: pwsh windows\build.ps1
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $PSScriptRoot "build"
$app = Join-Path $build "app"
$pythonVersion = "3.12"
$version = (Select-String -Path "$root\miox\__init__.py" -Pattern '^__version__ = "(.*)"'
           ).Matches[0].Groups[1].Value
if (Test-Path $build) { Remove-Item -Recurse -Force $build }
New-Item -ItemType Directory -Force $app | Out-Null

Write-Host "== Python $pythonVersion with MIOX"
uv python install $pythonVersion --install-dir "$build\pythons" | Out-Null
$installed = Get-ChildItem "$build\pythons" -Directory -Filter "cpython-$pythonVersion*" |
    Where-Object { -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) } |
    Select-Object -First 1
Copy-Item -Recurse $installed.FullName "$app\python"
$python = "$app\python\python.exe"
# built from a copy, so that the build leaves nothing in the repository
New-Item -ItemType Directory "$build\source" | Out-Null
foreach ($item in "miox", "pyproject.toml", "README.md", "LICENSE", "THIRD_PARTY_LICENSES",
                  "MANIFEST.in") {
    Copy-Item -Recurse "$root\$item" "$build\source"
}
uv pip install --quiet --python $python --break-system-packages "$build\source"
Remove-Item -Recurse -Force "$build\source", "$build\pythons"
# what a preview never runs: test suites, installers, Tk and IDLE, C headers
$lib = "$app\python\Lib"
Get-ChildItem "$lib\site-packages" -Recurse -Directory |
    Where-Object { $_.Name -in "tests", "test" } | Sort-Object { $_.FullName.Length } -Descending |
    Remove-Item -Recurse -Force
foreach ($path in "$lib\test", "$lib\idlelib", "$lib\tkinter", "$lib\turtledemo",
                  "$lib\ensurepip", "$app\python\tcl", "$app\python\include") {
    if (Test-Path $path) { Remove-Item -Recurse -Force $path }
}
Get-ChildItem "$lib\site-packages" -Directory -Filter "pip*" | Remove-Item -Recurse -Force
& $python -I -m compileall -q -j 0 --invalidation-mode unchecked-hash $lib
# matplotlib's font list, of the fonts it brings itself: handed to matplotlib by the handlers,
# whose first picture would otherwise wait while it lists the fonts of the computer
$env:MPLCONFIGDIR = "$build\fonts"
@'
import glob, json, os, sys
import matplotlib.font_manager
[made] = glob.glob(os.path.join(os.environ["MPLCONFIGDIR"], "fontlist-*.json"))
fonts = json.load(open(made))
for kind in ("ttflist", "afmlist"):
    fonts[kind] = [font for font in fonts[kind] if not os.path.isabs(font["fname"])]
json.dump(fonts, open(os.path.join(sys.argv[1], os.path.basename(made)), "w"))
'@ | & $python -I - "$app\python"
$env:MPLCONFIGDIR = $null
Remove-Item -Recurse -Force "$build\fonts"
# the miox command of a terminal
New-Item -ItemType Directory "$app\bin" | Out-Null
Set-Content "$app\bin\miox.cmd" '@"%~dp0..\python\python.exe" -I -m miox %*'
# the icon of the setup and of MIOX among the installed apps: the logo
@'
import sys
from PIL import Image
Image.open(sys.argv[1]).save(sys.argv[2], sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])
'@ | & $python -I - "$root\assets\logo.png" "$app\miox.ico"

Write-Host "== Preview and thumbnail handlers and their test"
dotnet build "$PSScriptRoot\PreviewHandler" -c Release -o "$app\preview" --nologo -v quiet
dotnet build "$PSScriptRoot\Tests" -c Release -o "$build\tests" --nologo -v quiet

Write-Host "== Installer"
# the file extensions MIOX claims on every system: the list of the macOS build, with the two
# kinds of file macOS has a type of its own for (DICOM, and gzip for compressed NIfTI files)
$list = [regex]::Match((Get-Content -Raw "$root\macos\build.sh"), '(?s)\nEXTENSIONS=\((.*?)\)')
$extensions = @($list.Groups[1].Value -split '\s+' | Where-Object { $_ }) + "dcm", "gz"
$handlers = "{{8895b1c6-b41f-4c1c-a562-0d564250836f}"  # the preview handler of a file type
$thumbnails = "{{e357fccd-a995-4576-b01f-234630154e96}"  # its thumbnail handler
$lines = foreach ($extension in $extensions) {
    $key = "Software\Classes\.$extension"
    "Root: HKA; Subkey: `"$key`"; Flags: uninsdeletekeyifempty"
    "Root: HKA; Subkey: `"$key\shellex`"; Flags: uninsdeletekeyifempty"
    # a handler another program has named for the extension is left in place (Check: Unclaimed)
    "Root: HKA; Subkey: `"$key\shellex\$handlers`"; ValueType: string; " +
        "ValueData: `"{#Clsid}`"; Flags: uninsdeletekey; Check: Unclaimed('$extension', 'preview')"
    "Root: HKA; Subkey: `"$key\shellex\$thumbnails`"; ValueType: string; " +
        "ValueData: `"{#ThumbnailClsid}`"; Flags: uninsdeletekey; " +
        "Check: Unclaimed('$extension', 'thumbnail')"
    "Root: HKA; Subkey: `"$key\OpenWithProgids`"; ValueType: string; ValueName: " +
        "`"MIOX.Preview`"; ValueData: `"`"; Flags: uninsdeletevalue uninsdeletekeyifempty"
}
Set-Content "$build\extensions.iss" $lines
& "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" /Qp "/DVersion=$version" "$PSScriptRoot\miox.iss"
Get-Item "$build\MIOX-$version-setup.exe" | ForEach-Object {
    "{0}  {1:N0} MB" -f $_.FullName, ($_.Length / 1MB)
}
