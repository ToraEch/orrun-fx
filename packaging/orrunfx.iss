; SPDX-License-Identifier: GPL-3.0-or-later
; Inno Setup script for the orrun-fx Windows installer.
;   iscc /DAppVersion=0.1.0 /DSourceDir=dist\orrunfx /DOutputDir=dist packaging\orrunfx.iss

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\orrunfx"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

[Setup]
AppId={{6E3B2E1A-5C4F-4F7B-9B1D-0A7C2B9F4E21}
AppName=orrun-fx
AppVersion={#AppVersion}
AppVerName=orrun-fx {#AppVersion}
AppPublisher=orrun-fx contributors
AppPublisherURL=https://github.com/ToraEch/orrun-fx
DefaultDirName={autopf}\orrun-fx
DefaultGroupName=orrun-fx
UninstallDisplayIcon={app}\orrunfx.exe
LicenseFile=..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename=orrunfx-{#AppVersion}-setup
SetupIconFile=build\orrunfx.ico
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
; per-user install by default (no admin prompt); the dialog offers all-users
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesAssociations=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "assoc"; Description: "Open .orrun scene files with orrun-fx"; GroupDescription: "Files:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\orrun-fx"; Filename: "{app}\orrunfx.exe"
Name: "{group}\Uninstall orrun-fx"; Filename: "{uninstallexe}"
Name: "{autodesktop}\orrun-fx"; Filename: "{app}\orrunfx.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.orrun"; ValueType: string; ValueName: ""; ValueData: "orrunfx.scene"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\orrunfx.scene"; ValueType: string; ValueName: ""; ValueData: "orrun-fx scene"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\orrunfx.scene\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\orrunfx.exe,0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\orrunfx.scene\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\orrunfx.exe"" ""%1"""; Tasks: assoc

[Run]
; the cloth solver and the optional AI models are too big (or not ours) to ship inside setup.exe: this opens
; the components window, which downloads them with a progress bar per tool (docs/COMPONENTS.md)
Filename: "{app}\orrunfx.exe"; Parameters: "--components --then-start"; Description: "Download the cloth solver and other tools, then start orrun-fx"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; what the components window downloaded (models put into your ComfyUI folder are left alone)
Type: filesandordirs; Name: "{localappdata}\orrun-fx\components"
