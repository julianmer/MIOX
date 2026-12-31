# Tests the MIOX installer on Windows: installs it silently (for the current user; for everyone
# when run as administrator, whose programs do not see classes registered for one user), has the
# installed Python write sample files, asks the registered preview handler for their previews the
# way Explorer does (Tests\PreviewTest.cs; a picture of each is saved) and Windows for their
# thumbnails (Tests\ThumbnailTest.cs), runs the miox command and the Open with command, installs
# again over the installation while the preview host still shows a file, then uninstalls in the
# same situation and checks that the files, the registration and the search path entry are gone,
# and that a handler another program had named for an extension is as it was. Needs the Microsoft
# Edge WebView2 Runtime and a desktop session.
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
# the handler of another program, named for one extension: the installer is to leave it alone
$foreign = "$classes\.mha\shellex\$handlers"
$other = "{11111111-2222-3333-4444-555555555555}"
New-Item -Force $foreign -Value $other | Out-Null

Write-Host "== Install ($(if ($admin) { 'for everyone' } else { 'for the current user' }))"
$mode = if ($admin) { "/ALLUSERS" } else { "/CURRENTUSER" }
Start-Process $setup.FullName -ArgumentList ($silent + $mode) -Wait
$python = "$app\python\python.exe"
& $python -I -m miox --version
if (-not (Test-Path "$class\InprocServer32")) { throw "the preview handler is not registered" }
$named = (Get-ItemProperty "$classes\.rda\shellex\$handlers").'(default)'
if ($named -ne (Split-Path -Leaf $class)) { throw ".rda does not name the handler: $named" }
$named = (Get-ItemProperty $foreign).'(default)'
if ($named -ne $other) { throw "the handler of another program was replaced: $named" }

Write-Host "== The icon of the setup and of MIOX among the installed apps"
& "$build\tests\PreviewTest.exe" icon $setup.FullName "$Out\setup-icon.png"
$installed = "Software\Microsoft\Windows\CurrentVersion\Uninstall\" +
             "{308ADB03-85F0-42F3-BC7D-D325D70FED61}_is1"
$icon = (Get-ItemProperty "$(if ($admin) { 'HKLM:' } else { 'HKCU:' })\$installed").DisplayIcon
if ($icon -ne "$app\miox.ico" -or -not (Test-Path $icon)) { throw "the app's icon: $icon" }

Write-Host "== The miox command on the search path"
if ((SearchPath) -ne "$before;$app\bin") { throw "search path: $(SearchPath)" }
& "$app\bin\miox.cmd" --version

Write-Host "== Sample files: a spectrum (also compressed), an image, files that are no MR data"
$files = Join-Path ([IO.Path]::GetTempPath()) "miox test files"  # a space, as in real folders
New-Item -ItemType Directory -Force $files | Out-Null
@'
import gzip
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
spectrum.to_filename(f"{folder}/spectrum.nii.gz")
gzip.open(f"{folder}/archive.gz", "wb").write(b"no MR data")
x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in (64, 48, 16)), indexing="ij")
ball = (x ** 2 + y ** 2 + z ** 2 < 0.6).astype(np.float32) * (2 + x)
nib.Nifti1Image(ball, np.diag([2.0, 2.0, 4.0, 1.0])).to_filename(f"{folder}/image.nii")
open(f"{folder}/notes.dat", "wb").write(b"\x00\x01" * 100)
'@ | & $python -I - $files

Write-Host "== Previews by the handler, in Explorer's preview host"
$failed = @()
foreach ($case in @("spectrum.nii", "page"), @("spectrum.nii.gz", "page"), @("image.nii", "page"),
                  @("notes.dat", "message")) {
    $PSNativeCommandUseErrorActionPreference = $false
    & "$build\tests\PreviewTest.exe" "$files\$($case[0])" "$Out\$($case[0]).png" $case[1]
    if ($LASTEXITCODE -ne 0) { $failed += $case[0] }
    $PSNativeCommandUseErrorActionPreference = $true
}

Write-Host "== The font list the installer brought is the one matplotlib uses"
$shipped = Get-ChildItem "$app\python\fontlist-*.json"
$used = "$env:LOCALAPPDATA\MIOX\matplotlib\$($shipped.Name)"
if ((Get-FileHash $shipped).Hash -ne (Get-FileHash $used).Hash) {
    throw "matplotlib made a font list of its own: $used"
}

Write-Host "== Thumbnails, as Explorer's folder views ask for them"
foreach ($case in @("spectrum.nii", "transparent"), @("spectrum.nii.gz", "transparent"),
                  @("image.nii", "picture"), @("notes.dat", "none"), @("archive.gz", "none")) {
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
# a file MIOX has no page for gets one that says so
foreach ($case in @("spectrum.nii", ">Spectrum</label>"), @("notes.dat", "notes.dat has no page")) {
    Remove-Item -Force -ErrorAction Ignore "$files\opened.txt"
    $line = $command.Replace("%1", "$files\$($case[0])")
    Start-Process cmd -ArgumentList "/c `"$line`"" -Wait -WindowStyle Hidden
    if (-not (Test-Path "$files\opened.txt")) { throw "Open with gave the browser no page: $line" }
    $opened = (Get-Content "$files\opened.txt").Trim().Trim('"')
    if ($opened -notlike "*$($case[0]).html*") { throw "Open with opened: $opened" }
    $page = Get-Content -Raw ([Uri]$opened).LocalPath
    if (-not $page.Contains($case[1])) { throw "the page of $($case[0]) lacks: $($case[1])" }
}
$env:BROWSER = $null

$log = "$env:LOCALAPPDATA\MIOX\last-error.log"
if (Test-Path $log) { Write-Host "-- last-error.log"; Get-Content $log }

# A preview that stays, as in an Explorer window left open: the preview host then has the
# handlers' library loaded. Gives the test program that keeps it, to be ended afterwards.
function Hold([string]$picture) {
    $held = Start-Process "$build\tests\PreviewTest.exe" -PassThru -ArgumentList `
        "`"$files\spectrum.nii`"", "`"$Out\$picture`"", "hold"
    for ($turn = 0; $turn -lt 240 -and -not (Test-Path "$Out\$picture"); $turn++) {
        Start-Sleep -Milliseconds 500
    }
    if (-not (Test-Path "$Out\$picture")) { throw "the preview to hold did not come" }
    $library = "$app\preview\MioxPreviewHandler.dll"
    $free = $true
    try { [IO.File]::Open($library, "Open", "ReadWrite", "None").Close() } catch { $free = $false }
    if ($free) { throw "the preview host does not hold $library" }
    $held
}

Write-Host "== Install over the installation, while the preview host still shows a file"
$held = Hold "held-install.png"
$again = Start-Process $setup.FullName -Wait -PassThru -ArgumentList `
    ($silent + $mode + "/LOG=`"$files\setup.log`"")
Stop-Process -Id $held.Id -Force
Select-String -Path "$files\setup.log" -Pattern "application", "in use" | ForEach-Object Line
if ($again.ExitCode -ne 0) {
    Get-Content "$files\setup.log" | Select-Object -Last 20
    throw "installing over the installation: status $($again.ExitCode)"
}
if ((SearchPath) -ne "$before;$app\bin") { throw "search path after it: $(SearchPath)" }
$PSNativeCommandUseErrorActionPreference = $false
& "$build\tests\PreviewTest.exe" "$files\spectrum.nii" "$Out\again.png" page
if ($LASTEXITCODE -ne 0) { $failed += "spectrum.nii (installed again)" }
$PSNativeCommandUseErrorActionPreference = $true

Write-Host "== Uninstall, while the preview host still shows a file"
$held = Hold "held-uninstall.png"
Start-Process "$app\unins000.exe" -ArgumentList $silent -Wait
Start-Sleep -Seconds 5  # the uninstaller ends in a copy of itself
Stop-Process -Id $held.Id -Force
if (Test-Path $class) { throw "the handler's class is still registered" }
if (Test-Path "$classes\.rda\shellex\$handlers") { throw ".rda still names it" }
if (Test-Path $app) {
    throw "files are still installed: $(Get-ChildItem -Recurse -File $app | Select-Object -First 5)"
}
if (Test-Path "$classes\MIOX.Preview") { throw "Open with is still registered" }
if ((SearchPath) -ne $before) { throw "search path after uninstalling: $(SearchPath)" }
if ((Get-ItemProperty $foreign).'(default)' -ne $other) {
    throw "the handler of another program is gone"
}
Remove-Item -Force $foreign
if (Test-Path "$env:LOCALAPPDATA\MIOX\matplotlib") { throw "the font list is still there" }

if ($failed) { throw "no preview as expected of: $failed (pictures in $Out)" }
Write-Host "All checks passed. Pictures: $Out"
