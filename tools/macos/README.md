# macOS build (not yet working; needs a Mac)

Status 2026-11-28: **VisualDeck does not run on macOS yet.** The scripts here are
a starting point, written without a Mac; none of it has been run.

## Why it does not run yet

On macOS, windows can only be created and their events handled on the main
thread (Cocoa). VisualDeck runs Tk's window on the main thread and opens the
output window (SDL, OpenGL) on its render thread
(`control_interface.RenderThread` calls `render_engine._init_pygame_and_gl`,
which calls `pygame.display.set_mode`, and pumps SDL's events there). That is
allowed on Windows and Linux; on macOS SDL refuses or the program stops. The
port therefore needs the output in a process of its own (the render loop as
that process's main thread, commands and preview frames passed between the
processes), which is a large change to test on a Mac.

Already prepared in the core: a forward-compatible OpenGL 3.3 core context on
macOS (macOS gives core profiles only that way), SIGTERM/SIGHUP handling, font
and folder paths for macOS in `text_media`, `autostart` (a LaunchAgent) and
`ui_theme`.

## What is needed

1. A Mac (Apple silicon and Intel, or a CI runner with macOS) to build and test on.
2. The render process change above, tested on that Mac.
3. An Apple Developer ID (paid membership) to sign and notarize; without it
   Gatekeeper blocks the app until the user allows it in System Settings.

## Building (once the above is done)

`build_macos.sh` makes `dist/VisualDeck.app` with PyInstaller
(`VisualDeck-macos.spec`), runs its self-test, and, given a Developer ID
identity and a notarytool profile, signs (hardened runtime), notarizes and
staples it, then makes a `.zip` with `ditto`.
