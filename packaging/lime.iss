; Inno Setup script of the Windows installer (issue #60): installs dist\LIME (packaging\lime.spec)
; for the current user, without administrator rights. Build with
; `packaging\build.ps1 -Setup`, which passes the version:
;   ISCC /DAppVersion=0.15.0.dev0 /DAppVersionNumeric=0.15.0 packaging\lime.iss
;
; Per user: %LOCALAPPDATA%\Programs\LIME, a Start menu entry, a desktop shortcut if chosen,
; uninstalled from Settings -> Apps. Settings (registry, HKCU\Software\lime-apt) and logs
; (%LOCALAPPDATA%\lime-apt) lie outside the program folder: the uninstaller leaves them.

#ifndef AppVersion
  #error Pass the version: ISCC /DAppVersion=... /DAppVersionNumeric=...
#endif
#ifndef AppVersionNumeric
  #error Pass the numeric version for the file properties: /DAppVersionNumeric=x.y.z
#endif

[Setup]
; Never change the AppId: it is how a new setup finds and replaces an installed LIME.
AppId={{DBF471ED-94A1-45F0-9EBA-39622A868A29}
AppName=LIME
AppVersion={#AppVersion}
AppVerName=LIME {#AppVersion}
AppPublisher=RWTH Aachen University, I. Institute of Physics (IA)
AppCopyright=Copyright (C) 2018–2026 RWTH Aachen University, I. Institute of Physics (IA). Authors: Jan Köttgen, Jens Keutgen.
AppPublisherURL=https://github.com/jankoettgen/lime_apt
AppSupportURL=https://github.com/jankoettgen/lime_apt/issues
VersionInfoVersion={#AppVersionNumeric}
PrivilegesRequired=lowest
; With PrivilegesRequired=lowest {autopf} is %LOCALAPPDATA%\Programs.
DefaultDirName={autopf}\LIME
DisableDirPage=auto
DefaultGroupName=LIME
DisableProgramGroupPage=yes
; Windows 10 1809 (10.0.17763) at least: Qt 6.11, which PySide6 6.11 is built for, supports
; "Windows 10 (1809 or later)" (https://doc.qt.io/qt-6.11/supported-platforms.html). The program
; also ships no Universal C Runtime of its own (packaging/lime.spec); Windows 10 has it.
MinVersion=10.0.17763
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\LIME.exe
UninstallDisplayName=LIME {#AppVersion}
; A running LIME is closed (Restart Manager) before its files are replaced.
CloseApplications=yes
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
OutputDir=..\dist
OutputBaseFilename=LIME-{#AppVersion}-setup

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "german"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; The files of an older version: a library it had and this one no longer has would otherwise
; stay and could be loaded instead of the new one.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\licenses"

[Files]
Source: "..\dist\LIME\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; THIRD_PARTY_LICENSES.txt and the folder licenses (the components' licenses) are part of
; dist\LIME, above; LIME's own license is the file LICENSE, and NOTICE.txt says it in one
; sentence and where feedback goes.
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\NOTICE.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\LIME"; Filename: "{app}\LIME.exe"
Name: "{autodesktop}\LIME"; Filename: "{app}\LIME.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\LIME.exe"; Description: "{cm:LaunchProgram,LIME}"; Flags: nowait postinstall skipifsilent
