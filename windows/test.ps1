# Tests the MIOX installer on Windows: installs it silently (for the current user; for everyone
# when run as administrator, whose programs do not see classes registered for one user), has the
# installed Python write sample files, asks the registered preview handler for their previews the
# way Explorer does (Tests\PreviewTest.cs; a picture of each is saved) and Windows for their
# thumbnails (Tests\ThumbnailTest.cs), runs the miox command and the Open with command, then
# uninstalls and checks that the registration and the search path entry are gone. Needs the
# Microsoft Edge WebView2 Runtime and a desktop session.
# Usage: pwsh windows\test.ps1 [folder for pictures]
param([string]$Out = (Join-Path $PSScriptRoot "build\pictures"))
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

$build = Join-Path $PSScriptRoot "build"
$setup = Get-ChildItem "$build\MIOX-*-setup.exe" | Select-Object -First 1
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
         ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$app = if ($admin) { "$env:ProgramFiles\MIOX" } else { "$env:LOCALAPPDATA\Programs\MIOX" }
$classes = if ($admin) { "HKLM:\Software\Classes" } else { "HKCU:\Software\Classes" }
$class = "$classes\CLSID\{bb64d488-3ae1-46f4-badb-be075220336c}"
$handlers = "{8895b1c6-b41f-4c1c-a562-0d564250836f}"
$silent = "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"
$environment = "HKCU:\Environment"  # where the search path is kept
if ($admin) { $environment = "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" }
function SearchPath {  # as stored, variables not expanded
    (Get-Item $environment).GetValue("Path", "", "DoNotExpandEnvironmentNames")
}
$before = SearchPath
New-Item -ItemType Directory -Force $Out | Out-Null

Write-Host "== Install ($(if ($admin) { 'for everyone' } else { 'for the current user' }))"
$mode = if ($admin) { "/ALLUSERS" } else { "/CURRENTUSER" }
Start-Process $setup.FullName -ArgumentList ($silent + $mode) -Wait
$python = "$app\python\python.exe"
& $python -I -m miox --version
if (-not (Test-Path "$class\InprocServer32")) { throw "the preview handler is not registered" }
$named = (Get-ItemProperty "$classes\.rda\shellex\$handlers").'(default)'
if ($named -ne (Split-Path -Leaf $class)) { throw ".rda does not name the handler: $named" }

Write-Host "== The miox command on the search path"
if ((SearchPath) -ne "$before;$app\bin") { throw "search path: $(SearchPath)" }
& "$app\bin\miox.cmd" --version

Write-Host "== Sample files: a spectrum, an image, a file that is no MR data"
$files = Join-Path ([IO.Path]::GetTempPath()) "miox test files"  # a space, as in real folders
New-Item -ItemType Directory -Force $files | Out-Null
@'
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
spectrum.to_filename(f"{folder}/spectrum.nii")
x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in (64, 48, 16)), indexing="ij")
ball = (x ** 2 + y ** 2 + z ** 2 < 0.6).astype(np.float32) * (2 + x)
nib.Nifti1Image(ball, np.diag([2.0, 2.0, 4.0, 1.0])).to_filename(f"{folder}/image.nii")
open(f"{folder}/notes.dat", "wb").write(b"\x00\x01" * 100)
'@ | & $python -I - $files

Write-Host "== Previews by the handler, in Explorer's preview host"
$failed = @()
foreach ($case in @("spectrum.nii", "page"), @("image.nii", "page"), @("notes.dat", "message")) {
    $PSNativeCommandUseErrorActionPreference = $false
    & "$build\tests\PreviewTest.exe" "$files\$($case[0])" "$Out\$($case[0]).png" $case[1]
    if ($LASTEXITCODE -ne 0) { $failed += $case[0] }
    $PSNativeCommandUseErrorActionPreference = $true
}

Write-Host "== Thumbnails, as Explorer's folder views ask for them"
foreach ($case in @("spectrum.nii", "picture"), @("image.nii", "picture"), @("notes.dat", "none")) {
    $PSNativeCommandUseErrorActionPreference = $false
    & "$build\tests\PreviewTest.exe" thumbnail "$files\$($case[0])" `
        "$Out\$($case[0]).thumbnail.png" $case[1]
    if ($LASTEXITCODE -ne 0) { $failed += "$($case[0]) (thumbnail)" }
    $PSNativeCommandUseErrorActionPreference = $true
}

Write-Host "== Open with MIOX Preview (a stand-in browser notes the page it is given)"
$offered = (Get-Item "$classes\.rda\OpenWithProgids").GetValueNames()
if ($offered -notcontains "MIOX.Preview") { throw ".rda does not offer MIOX Preview: $offered" }
$command = (Get-ItemProperty "$classes\MIOX.Preview\shell\open\command").'(default)'
Set-Content "$files\browser.cmd" '@echo %1> "%~dp0opened.txt"'
$env:BROWSER = "$files\browser.cmd"
$line = $command.Replace("%1", "$files\spectrum.nii")
Start-Process cmd -ArgumentList "/c `"$line`"" -Wait -WindowStyle Hidden
$env:BROWSER = $null
if (-not (Test-Path "$files\opened.txt")) { throw "Open with gave the browser no page: $line" }
$opened = Get-Content "$files\opened.txt"
if ($opened -notlike "*spectrum.nii.html*") { throw "Open with opened: $opened" }

$log = "$env:LOCALAPPDATA\MIOX\last-error.log"
if (Test-Path $log) { Write-Host "-- last-error.log"; Get-Content $log }

Write-Host "== Uninstall"
Start-Process "$app\unins000.exe" -ArgumentList $silent -Wait
Start-Sleep -Seconds 5  # the uninstaller ends in a copy of itself
if (Test-Path $class) { throw "the handler's class is still registered" }
if (Test-Path "$classes\.rda\shellex\$handlers") { throw ".rda still names it" }
if (Test-Path $python) { throw "the files are still installed" }
if (Test-Path "$classes\MIOX.Preview") { throw "Open with is still registered" }
if ((SearchPath) -ne $before) { throw "search path after uninstalling: $(SearchPath)" }

if ($failed) { throw "no preview as expected of: $failed (pictures in $Out)" }
Write-Host "All checks passed. Pictures: $Out"
