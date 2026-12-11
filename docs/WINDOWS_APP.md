# The Windows app

orrun-fx installs like any Windows program. Every PR and every merge to main builds it in CI (`.github/workflows/windows-app.yml`):

1. **orrunfx.exe**: PyInstaller freezes the app into one folder with its own Python, Warp, Newton and Qt (`packaging/orrunfx.spec`). No separate Python install is needed. Warp compiles kernels from Python source, so the packages that define kernels ship as `.py` files, and Warp's native runtime (`warp/bin`) is copied as it is.
2. **Self-test**: the built app runs `orrunfx.exe --self-test report.json`. That checks Warp, simulates two frames of the gate scene on the CPU, and opens and closes the window.
3. **Installer**: Inno Setup (`packaging/orrunfx.iss`) makes `orrunfx-<version>-setup.exe`. It installs per user without an admin prompt (all users is offered), and adds a Start menu entry, an optional desktop shortcut, the `.orrun` scene file association and an uninstaller.
4. **Installed check**: CI installs it silently, checks the file association, runs the installed app's self-test, then uninstalls and checks nothing is left.
5. The installer is attached to the workflow run as an artifact for 30 days.

The icon is drawn by `packaging/make_icon.py` (orrun-fx's own mark: a ringed planet).

## Using it

- Download the latest installer from the **windows-app** workflow run on GitHub (Actions → windows-app → the newest run on main → Artifacts), unzip it and run the setup.
- Double-click a `.orrun` file to open it, or run `orrunfx.exe path\to\scene.orrun`.
- `orrunfx.exe --version` prints the version.

## Later

- Code signing, so Windows SmartScreen does not warn.
- Nuitka build for faster start-up.
- Releases page with an in-app "new version available" check.
- A clear first-run message when no NVIDIA GPU is found (the app already falls back to the CPU).
