; The installer of MIOX for Windows (Inno Setup), made by windows/build.ps1: a standalone Python
; with MIOX, the preview handler that shows MR data in Explorer's preview pane, the thumbnail
; handler of its folder views, "MIOX Preview" in Open with (the page in the web browser) and the
; miox command on the search path, for the user who installs it (no administrator rights;
; /ALLUSERS on the command line installs for everyone, which programs run as administrator need:
; they do not see classes registered for one user). The handlers are .NET Framework classes: they
; are registered here the way regasm /codebase would, the preview handler to run in Explorer's
; preview host, and named for every claimed file extension that has no handler of another program
; (build\extensions.iss, written by build.ps1 from the list of the macOS build).

#define Clsid "{{bb64d488-3ae1-46f4-badb-be075220336c}"
#define ClassKey "Software\Classes\CLSID\" + Clsid
#define HandlerAssembly "MioxPreviewHandler, Version=1.0.0.0, Culture=neutral, PublicKeyToken=null"
#define ThumbnailClsid "{{3a0000e8-cc57-422c-b9d6-5b0d13848a3f}"
#define ThumbnailKey "Software\Classes\CLSID\" + ThumbnailClsid
#define OpenWith "Software\Classes\MIOX.Preview"

[Setup]
AppId={{308ADB03-85F0-42F3-BC7D-D325D70FED61}
AppName=MIOX
AppVersion={#Version}
AppPublisher=J. P. Merkofer
AppPublisherURL=https://github.com/julianmer/MIOX
DefaultDirName={autopf}\MIOX
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
DisableDirPage=yes
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesAssociations=yes
ChangesEnvironment=yes
; installing over an installation: Explorer's hosts of the handlers do not answer a request to
; close, and while they have the old library loaded it cannot be replaced
CloseApplications=force
Compression=lzma2
SolidCompression=yes
OutputDir=build
OutputBaseFilename=MIOX-{#Version}-setup
UninstallDisplayName=MIOX
UninstallDisplayIcon={app}\miox.ico
SetupIconFile=build\app\miox.ico
WizardStyle=modern

[Messages]
FinishedLabelNoIcons=MIOX is installed. In Explorer, switch on the preview pane (View, Preview pane, or Alt+P) and select an MR data file.

[Files]
Source: "build\app\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[UninstallDelete]
; what the handlers keep: the font list, the browser control's data, the last error
Type: filesandordirs; Name: "{localappdata}\MIOX"

[Registry]
Root: HKA; Subkey: "{#ClassKey}"; ValueType: string; ValueData: "MIOX preview"; Flags: uninsdeletekey
Root: HKA; Subkey: "{#ClassKey}"; ValueType: string; ValueName: "DisplayName"; ValueData: "MIOX preview"
; Explorer's preview host for 64-bit handlers
Root: HKA; Subkey: "{#ClassKey}"; ValueType: string; ValueName: "AppID"; ValueData: "{{6d2b5079-2f0b-48dd-ab7f-97cec514d30b}"
; the host otherwise runs at low integrity, where Python and the browser control cannot write
Root: HKA; Subkey: "{#ClassKey}"; ValueType: dword; ValueName: "DisableLowILProcessIsolation"; ValueData: 1
Root: HKA; Subkey: "{#ClassKey}\InprocServer32"; ValueType: string; ValueData: "mscoree.dll"
Root: HKA; Subkey: "{#ClassKey}\InprocServer32"; ValueType: string; ValueName: "ThreadingModel"; ValueData: "Apartment"
Root: HKA; Subkey: "{#ClassKey}\InprocServer32"; ValueType: string; ValueName: "Class"; ValueData: "Miox.PreviewHandler"
Root: HKA; Subkey: "{#ClassKey}\InprocServer32"; ValueType: string; ValueName: "Assembly"; ValueData: "{#HandlerAssembly}"
Root: HKA; Subkey: "{#ClassKey}\InprocServer32"; ValueType: string; ValueName: "RuntimeVersion"; ValueData: "v4.0.30319"
Root: HKA; Subkey: "{#ClassKey}\InprocServer32"; ValueType: string; ValueName: "CodeBase"; ValueData: "{code:HandlerUrl}"
Root: HKA; Subkey: "{#ClassKey}\InprocServer32\1.0.0.0"; ValueType: string; ValueName: "Class"; ValueData: "Miox.PreviewHandler"
Root: HKA; Subkey: "{#ClassKey}\InprocServer32\1.0.0.0"; ValueType: string; ValueName: "Assembly"; ValueData: "{#HandlerAssembly}"
Root: HKA; Subkey: "{#ClassKey}\InprocServer32\1.0.0.0"; ValueType: string; ValueName: "RuntimeVersion"; ValueData: "v4.0.30319"
Root: HKA; Subkey: "{#ClassKey}\InprocServer32\1.0.0.0"; ValueType: string; ValueName: "CodeBase"; ValueData: "{code:HandlerUrl}"
; the category of .NET classes
Root: HKA; Subkey: "{#ClassKey}\Implemented Categories\{{62C8FE65-4EBB-45e7-B440-6E39B2CDBF29}"
Root: HKA; Subkey: "Software\Microsoft\Windows\CurrentVersion\PreviewHandlers"; ValueType: string; ValueName: "{#Clsid}"; ValueData: "MIOX preview"; Flags: uninsdeletevalue
; the thumbnail handler: the same kind of class, in the host Explorer keeps for thumbnails
Root: HKA; Subkey: "{#ThumbnailKey}"; ValueType: string; ValueData: "MIOX thumbnail"; Flags: uninsdeletekey
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32"; ValueType: string; ValueData: "mscoree.dll"
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32"; ValueType: string; ValueName: "ThreadingModel"; ValueData: "Apartment"
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32"; ValueType: string; ValueName: "Class"; ValueData: "Miox.ThumbnailProvider"
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32"; ValueType: string; ValueName: "Assembly"; ValueData: "{#HandlerAssembly}"
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32"; ValueType: string; ValueName: "RuntimeVersion"; ValueData: "v4.0.30319"
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32"; ValueType: string; ValueName: "CodeBase"; ValueData: "{code:HandlerUrl}"
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32\1.0.0.0"; ValueType: string; ValueName: "Class"; ValueData: "Miox.ThumbnailProvider"
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32\1.0.0.0"; ValueType: string; ValueName: "Assembly"; ValueData: "{#HandlerAssembly}"
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32\1.0.0.0"; ValueType: string; ValueName: "RuntimeVersion"; ValueData: "v4.0.30319"
Root: HKA; Subkey: "{#ThumbnailKey}\InprocServer32\1.0.0.0"; ValueType: string; ValueName: "CodeBase"; ValueData: "{code:HandlerUrl}"
Root: HKA; Subkey: "{#ThumbnailKey}\Implemented Categories\{{62C8FE65-4EBB-45e7-B440-6E39B2CDBF29}"
; "MIOX Preview" in Open with: the page of the file in the web browser, without a console window
Root: HKA; Subkey: "{#OpenWith}"; ValueType: string; ValueData: "MR data"; Flags: uninsdeletekey
Root: HKA; Subkey: "{#OpenWith}\shell\open"; ValueType: string; ValueName: "FriendlyAppName"; ValueData: "MIOX Preview"
Root: HKA; Subkey: "{#OpenWith}\shell\open\command"; ValueType: string; ValueData: """{app}\python\pythonw.exe"" -I -m miox preview --browser ""%1"""
; the miox command (bin\miox.cmd) on the search path, behind what is there
Root: HKA; Subkey: "{code:EnvironmentKey}"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}\bin"; Check: NotOnPath
#include "build\extensions.iss"

[Code]
// The handler's library as the file URL the .NET runtime loads it from.
function HandlerUrl(Param: String): String;
begin
  Result := ExpandConstant('{app}\preview\MioxPreviewHandler.dll');
  StringChangeEx(Result, '\', '/', True);
  Result := 'file:///' + Result;
end;

// Whether MIOX may name its handler (Kind: preview or thumbnail) for the extension: when no
// handler is named for it yet, or MIOX's own of an earlier installation.
function Unclaimed(Extension, Kind: String): Boolean;
var
  Key, Named, Own: String;
begin
  if Kind = 'preview' then
  begin
    Key := '{8895b1c6-b41f-4c1c-a562-0d564250836f}';
    Own := '{bb64d488-3ae1-46f4-badb-be075220336c}';
  end
  else
  begin
    Key := '{e357fccd-a995-4576-b01f-234630154e96}';
    Own := '{3a0000e8-cc57-422c-b9d6-5b0d13848a3f}';
  end;
  Result := not RegQueryStringValue(HKEY_CLASSES_ROOT, '.' + Extension + '\shellex\' + Key, '', Named)
    or (Named = '') or (CompareText(Named, Own) = 0);
end;

// Where the search path is kept: of everyone, or of the user who installs.
function EnvironmentRoot: Integer;
begin
  if IsAdminInstallMode then
    Result := HKEY_LOCAL_MACHINE
  else
    Result := HKEY_CURRENT_USER;
end;

function EnvironmentKey(Param: String): String;
begin
  if IsAdminInstallMode then
    Result := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment'
  else
    Result := 'Environment';
end;

function NotOnPath: Boolean;
var
  Path: String;
begin
  Result := not RegQueryStringValue(EnvironmentRoot, EnvironmentKey(''), 'Path', Path)
    or (Pos(';' + Lowercase(ExpandConstant('{app}\bin')) + ';', ';' + Lowercase(Path) + ';') = 0);
end;

// The Restart Manager of Windows ends the programs that have a file open. Setup asks it by itself
// about the files it replaces; the uninstaller does not.
function RmStartSession(var Session: DWORD; Flags: DWORD; Key: String): DWORD;
  external 'RmStartSession@rstrtmgr.dll stdcall uninstallonly';
function RmRegisterResources(Session: DWORD; Files: UINT; var Name: String; Processes: UINT;
  Process: DWORD; Services: UINT; Service: DWORD): DWORD;
  external 'RmRegisterResources@rstrtmgr.dll stdcall uninstallonly';
function RmShutdown(Session: DWORD; Flags: DWORD; Callback: DWORD): DWORD;
  external 'RmShutdown@rstrtmgr.dll stdcall uninstallonly';
function RmEndSession(Session: DWORD): DWORD;
  external 'RmEndSession@rstrtmgr.dll stdcall uninstallonly';

// Ends the hosts in which Explorer still keeps the handlers: while one has their library loaded,
// the library cannot be removed. Explorer starts a host again when it next needs one.
procedure EndHandlerHosts;
var
  Session: DWORD;
  Key, Library: String;
begin
  SetLength(Key, 33);  // the session's name is written here (CCH_RM_SESSION_KEY and its end)
  if RmStartSession(Session, 0, Key) <> 0 then
    Exit;
  Library := ExpandConstant('{app}\preview\MioxPreviewHandler.dll');
  if RmRegisterResources(Session, 1, Library, 0, 0, 0, 0) = 0 then
    RmShutdown(Session, 1, 0);  // 1: a host that does not answer is ended too
  RmEndSession(Session);
end;

// Uninstalling first ends the hosts of the handlers; afterwards it takes the entry off the
// search path again and leaves the rest as it is.
procedure CurUninstallStepChanged(Step: TUninstallStep);
var
  Path, Entry: String;
  At: Integer;
begin
  if Step = usUninstall then
    EndHandlerHosts;
  if Step <> usPostUninstall then
    Exit;
  if not RegQueryStringValue(EnvironmentRoot, EnvironmentKey(''), 'Path', Path) then
    Exit;
  Entry := ';' + ExpandConstant('{app}\bin');
  At := Pos(Lowercase(Entry), Lowercase(Path));
  if At = 0 then
    Exit;
  Delete(Path, At, Length(Entry));
  RegWriteExpandStringValue(EnvironmentRoot, EnvironmentKey(''), 'Path', Path);
end;
