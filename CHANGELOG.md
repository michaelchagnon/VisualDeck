# Changelog

## 1.1.0 (2026-11-30)

### Unattended shows
- **Start with the computer**: Preferences › Startup › *Start VisualDeck when you sign in to Windows* adds VisualDeck to your account's startup programs (no administrator rights; uninstalling removes it). Started that way it asks nothing that would wait for an answer: unsaved changes from before a crash or power cut are kept for the next time you open the show, and the show runs as saved.
- **Presentation Mode resumes after a restart**: when VisualDeck starts at sign-in and the show has Presentation Mode on, the run starts by itself (*When it starts this way, run Presentation Mode…*, on by default). Started by hand, VisualDeck still waits for GO. Help › *Starting with the computer* covers the computer's own settings (signing in by itself, turning on when power returns, Windows Update's active hours).

### Show reliability
- **One layer on several displays**: with Output set to Multiple, a layer's display menu has *Also on*, to show the same layer on more displays (a projector and a confidence monitor, or two projectors). Each display keeps its own corner pin, mesh, edge blend and effects.
- **Backup machine** (Window › Backup…): a second computer with the same show follows the main one cue for cue (transitions, Blackout, joining a running cue at the same point); if the main one fails, switch the video and press Take Over (Ctrl+Shift+T) on the backup. Output Health reports when the main computer goes quiet.
- **Text and surtitle cues**: Insert › Add Text… makes a title, credit or announcement with font, size, color, outline, box and position; Insert › Surtitles… turns a pasted script into one cue per title on a layer. Right-click a text › Edit Text… changes it everywhere it is used.
- **Projector control (PJLink)**, a plugin that comes with VisualDeck: cue actions turn projectors on and off, close and open their shutter and choose their input; Window › Plugin Tools › Projectors shows their state. Works with PJLink class 1 projectors, with or without a password.
- **HAP on the graphics card**: in Performance Mode, HAP and HAP Alpha frames go to the graphics card as they are, without being unpacked on the processor.

### Transitions and animation
- **New transitions**: Wipe, Push, Iris and Image Wipe (uncovers the next cue in the order of a picture's brightness), with the side or point they come from and a soft edge under Options… next to the transition. Every render mode.
- **Layer animation** (position editor › Animation): an entrance and an exit for each layer (fade, fly in from an edge or a point, slide, push, zoom, spin, wipe, iris) with easing and a delay, and keyframes for position, size, rotation and opacity, with Loop. Entrances and exits can also be played from OSC or the HTTP API.

### Projection mapping
- **Mask pictures** for each display (Corner Pin window › Mask picture, with Invert): the white parts of a picture show and the black parts are hidden, to keep light off a proscenium, a doorway or the audience.
- **Surfaces**: send parts of one display's picture to their own places on the output, each with its own corner pin and mesh, so one projector can cover several set pieces.
- **Bézier handles** on mesh points, for smooth curves with few points.
- **Slices turned by any angle** in Span Displays.

### Live visuals
- **Tempo**: tap it (Ctrl+Shift+M), type it, or follow MIDI clock or Ableton Link (through Carabiner).
- **Effects that follow the sound or the beat**: any effect setting can move with the level, bass, mid or treble of an audio input, or with the beat or bar of the tempo.
- **Effect presets**: save a layer's or a display's effects under a name and apply them in any show.
- **Generators** (Insert › Add Generator…): color, gradient, moving noise and live text (with the time or date, or a scrolling ticker), with no media file.
- **Clip launch mode** (Show › Clip Launch Mode): click a cell to play it on its layer, at once or on the next beat or bar; click a cue's header to launch the whole cue.
- **MIDI pad controllers** (Window › MIDI Grid…): the pads are the grid, and their lights show which cells are empty, have media, are playing or are waiting (settings for an APC mini or a generic 8 × 8 grid; set them for other controllers from their manual).

### Video in and out
- **Video outputs** (Window › Video Outputs…): send a display's picture, exactly as it is shown (with corner pin, mesh, blend and output effects), to other programs and devices, at the display's size or a smaller one and at every frame or a set frame rate. Works in all three render modes; in Performance Mode the copy is taken on the graphics card and read back without waiting for it. A still picture is sent again once a second for receivers that connect later. Output Health shows each output's frame rate and errors.
- **Spout** in and out on Windows (a plugin that comes with VisualDeck): `spout://<sender name>` live sources from other programs on the computer, and Spout as a video output.
- **Blackmagic DeckLink output** on Windows (a plugin that comes with VisualDeck): a display's picture out of a DeckLink or UltraStudio card's SDI or HDMI output, in the card mode matching the output's size and frame rate, locked to the card's reference input when one is connected (the status shows the lock). DeckLink input works through the card's Windows capture device (Find Devices). Needs Blackmagic Desktop Video.
- **Frame lock** (Preferences › Rendering, Performance Mode): the output joins NVIDIA's swap group and, with a Quadro Sync card, its swap barrier, so frames change together across displays and computers and follow house sync. Needs an NVIDIA professional GPU; Output Health says whether it locked.
- **NDI®** in and out (a plugin that comes with VisualDeck): `ndi://<source name>` live sources, with Find Devices listing the NDI sources on the network, and NDI as a video output. Needs the NDI Runtime on the computer (NDI Tools or the NDI Runtime from ndi.video); VisualDeck does not include it. NDI® is a registered trademark of Vizrt NDI AB.

### Plugins
- **Plugins**: VisualDeck can be extended with plugins: live sources (a new URL scheme such as `ndi://`), actions a cue runs when it starts (Cue Settings › *Actions*), controls, effect folders and tools. **Window › Plugins…** lists them with what each adds and its status, turns them on and off, edits their settings and installs one from a `.zip`. A plugin that fails is shown there and in Output Health; it never stops the output. How to write one: `docs/PLUGINS.md` (plugin API 1.1), with an example plugin.
- **Help › License…** shows this computer's edition. VisualDeck is free (the Community edition) and everything listed here is part of it. A future Professional edition will add plugins for larger shows through a license file installed there; Professional licenses are not available yet.

### Building cues
- **A file dropped on a cell is sized to fit its display**, centered and whole with its shape kept (the position editor's Fit), instead of at its own pixel size, so a 4K clip on a 1080p display no longer shows only its middle. Shows saved before keep their sizes.

### Fixes
- **The program preview follows output changes on a still picture**: after a Blackout set to cut, or a change to a display's effects, mask picture, surfaces, corner pin, mesh, edge blend, span or output preset while a still cue was live, the preview kept showing the old picture although the output had changed (1.0 too).
- **Performance Mode keeps its OpenGL 3.3 core context when the output window is made again** (after opening a show with another output setup, or after the output had nothing to show). Such a window used to get the graphics driver's default context instead (1.0 too); the picture was the same, but the output did not run on the context it was tested with.

### Tested
- The 1.1 release ran an 8-hour soak on the PC it was tested on (an integrated AMD GPU, Performance Mode, a cue change every 20 seconds): 1,439 cue changes, no render errors, no frozen video, no sound underruns, memory level, and 0.49 % late frames.

## 1.0.0 (2026-11-21)

VisualDeck 1.0 is the first stable release. It is free and open source under the **Mozilla Public License 2.0**, which replaces 1.0b's Source-Available License and EULA.

### Install
- A Windows installer with everything included: Python, the libraries and an LGPL build of FFmpeg. It installs per user without administrator rights and has a Start menu entry and an uninstaller.

### Running a show
- Cue numbers, names and notes; GO, BACK and Blackout; click a cue to cut to it.
- Transitions for each cue (cut, fade, smooth fade, dip to black), and follows after a time or at a video's end.
- Seamless cuts with preloading, and Keep Ready for any cue.
- Blind editing with a preview of the edited cue and Update Output; undo and redo.
- Start Cue From for rehearsals, Lock Editing, Preshow Check, a schedule, and Presentation Mode with Loop.
- Autosave with crash recovery, missing-media relinking, and Collect Show.

### Video, sound and effects
- Sound from video files, with an output device choice, volume and delay.
- Speed, reverse, ping-pong, and in and out points for each clip; Make Playback Copy.
- Correct colors in every render mode, transparency for ProRes 4444, HAP Alpha and PNG, and crossfades that keep their brightness.
- Opacity, blend modes, color correction and masks for each layer.
- Real-time ISF shader effects (nine built in, up to four on each layer and on each display), controllable by OSC, the browser remote or MIDI faders.

### Outputs and projection mapping
- Corner pin, mesh warp, edge blending, Span Displays (rows and grids), slices, and warp points for each layer.
- Test patterns, output presets, and detection of displays that are plugged in or removed.

### Live sources and show control
- USB cameras, capture cards and network streams, with sound and automatic reconnection.
- OSC, a browser remote with an HTTP API, MIDI (notes, Program Change, faders, learn), MIDI Show Control, MIDI timecode, SMPTE LTC, and Art-Net/sACN in and out.

### Reliability
- Output Health with frame timing, decoder and sound status, a frozen-video watchdog, and logs.
- A built-in Soak Test. The 1.0 release candidates passed an 8-hour run and a 72-hour unattended run with no render errors.
- Fixed: leaks of memory and Windows GDI objects in long shows, a crash when a USB camera was unplugged during its cue, a hang when the sound output stopped, and black frames on cuts.

### Help
- Built-in help (F1) that covers every window and menu, with a quick start for show operators.

## 1.0b (2025-08-19)

The original beta: a cue and layer grid, multi-display output, fades, the position editor, Presentation Mode, and OpenGL and CPU rendering. Its source is kept on the `archive/1.0b` branch and the `v1.0b` tag.
