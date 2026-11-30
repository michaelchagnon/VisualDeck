# SPDX-License-Identifier: MPL-2.0
"""In-app Help (Help > VisualDeck Help, F1) and docs/USER_GUIDE.md, from one source.

Each topic is (title, blocks); a block is ("p", text), ("list", [items]) or
("keys", group) which expands to that group's rows of shortcuts.SHORTCUTS.
Regenerate the guide with:  python src/help_content.py > docs/USER_GUIDE.md
"""
from __future__ import annotations

import shortcuts
import version

TOPICS = [
    ("Quick start: running a show", [
        ("p", "For the operator of a show someone else programmed (a theater performance, an event). The stage "
              "manager calls the cues; you press GO."),
        ("list", [
            "Before the house opens (30 minutes or more): open the show (File \u203a Open Project\u2026 or File "
            "\u203a Recent Projects). Check that Output (above the preview) is the projector or screen the "
            "audience sees, and that the projector shows the first cue.",
            "Run Show \u203a Preshow Check\u2026: fix everything marked \u2715 (missing media, no output, a "
            "camera that cannot be opened, a remote control that is not listening), look at what is marked !, "
            "then press Check Again until it says Ready for the show.",
            "Turn on Show \u203a Lock Editing (Ctrl+L): nothing in the cue grid can be changed by accident; GO, "
            "BACK, Blackout and remote controls still work. The title bar shows [LOCKED].",
            "During the show: press GO (Space) on the stage manager's call. The preview on the right is what "
            "the audience sees; the highlighted cue header is the cue on the output. A countdown above the "
            "preview means the cue will continue by itself (Cue Settings); GO, BACK or Blackout cancel it.",
            "A wrong GO: BACK (Shift+Space) goes to the previous cue; clicking a cue header cuts straight to it.",
            "Something goes wrong on the output: Blackout (Ctrl+B) fades to black at once; GO continues with the "
            "next cue. A frozen or black picture: click its cue header to start the cue again. The status line "
            "under the preview turns WARN or ERROR and says why; click it for Output Health.",
            "After the show: Blackout, then File \u203a Exit. Write down anything odd for the stage manager; "
            "Help \u203a Open Log Folder has the log of the evening if someone asks for it.",
        ]),
    ]),
    ("Getting started", [
        ("p", "VisualDeck plays video and still images on one or more displays, cue by cue. The grid in the "
              "middle of the window is the show: each column is a cue, each row is a layer. Layers lower in the "
              "grid are drawn on top of the ones above them."),
        ("list", [
            "Add media: Insert › Add Media to Project… (Ctrl+I). Files appear in the media list on the left.",
            "Build cues: drag a file from the media list onto a cell of the grid. It starts centered and sized to "
            "fit its display, whole and with its shape kept (the position editor's Fit).",
            "Choose the output: Output (above the preview) › the display the audience sees.",
            "Run the show: GO (Space) goes to the next cue; click a cue header to cut straight to that cue.",
            "Save: File › Save (Ctrl+S). Saves are atomic and the previous version is kept as .bak. Unsaved "
            "changes are also autosaved every 2 minutes to a separate file (never into the show); if VisualDeck "
            "closes unexpectedly, opening the show again offers to recover them.",
        ]),
        ("p", "Supported media: video .mp4, .mov, .avi, .mkv; images .jpg, .jpeg, .png, .bmp, .gif "
              "(PNG transparency is kept)."),
    ]),
    ("Shows and files", [
        ("list", [
            "File \u203a New Project (Ctrl+N): an empty show. If the open show has unsaved changes, VisualDeck asks "
            "first.",
            "File \u203a Open Project\u2026 (Ctrl+O) opens a show file (.vjdeck); File \u203a Recent Projects lists "
            "the last ones opened. The last show opened is opened again when VisualDeck starts. Opening a show "
            "puts its cue on the output as it was saved.",
            "File \u203a Save (Ctrl+S) and File \u203a Save As\u2026 (Ctrl+Shift+S): the show file holds the cue "
            "grid, every cell's settings, cue settings, the output setup (display, corner pins, meshes, edge blends, "
            "span, display effects) and the schedule. Media files are not inside it; they are found by their "
            "paths (also relative to the show, so a show folder can move). Saving is atomic and keeps the previous "
            "version as .bak. Unsaved changes are autosaved every 2 minutes to a separate file.",
            "File \u203a Exit closes VisualDeck (asking to save unsaved changes). Closing the main window does the "
            "same.",
            "File \u203a Relink Missing Media\u2026 and File \u203a Collect Show\u2026: see Missing media and "
            "Collect Show. File \u203a Preferences\u2026 (Ctrl+comma): see Preferences.",
        ]),
    ]),
    ("Cues and layers", [
        ("list", [
            "Click a cue header to cut straight to that cue (no transition). Ctrl+1 \u2026 Ctrl+9 go to cues 1\u20139 "
            "with their transition.",
            "Drag a cue header left or right to reorder cues; drag a layer header to reorder layers. An amber "
            "bar shows where it will land and the dragged label says \u201cafter\u201d or \u201cbefore\u201d which cue "
            "or layer. Drop on a header. The cue on the output keeps playing.",
            "Right-click a cue header: Cue Settings…, Rename, Duplicate Cue (a copy right after it, with its media, "
            "cell settings and cue settings but no cue number), Clear Cue, Delete Cue.",
            "Right-click a layer header: Rename, Clear Layer, Delete Layer. With Output set to Multiple, the "
            "\u2699 button under a layer header chooses the display that layer goes to, and Also on adds more "
            "displays (see Outputs and test patterns).",
            "Drag a cell onto another cell to swap them; hold Ctrl while dropping to copy instead.",
            "Double-click a cell, or right-click › Edit, to open the position editor. Right-click › Loop "
            "turns looping on or off for a video; Clear empties the cell.",
            "Insert › Cue (Ctrl+Shift+C) and Insert › Layer (Ctrl+Shift+L) add a column or row. Adding or "
            "deleting a layer does not interrupt the cue on the output.",
            "Edit › Undo (Ctrl+Z) and Redo (Ctrl+Shift+Z or Ctrl+Y) step back and forward through changes to the "
            "grid: media in cells and their position-editor settings, cue and layer names, cue settings, cues "
            "and layers added, deleted or moved, layer displays, the media list, and the schedule. Up to 100 "
            "steps; changes less than 0.6 s apart count as one. Output settings (the display, corner "
            "pins, edge blends) are not undone. An undo is an edit like any other: with blind editing, a change "
            "to the live cue waits for Update Output, and the cue on the output never restarts.",
        ]),
        ("p", "Header marks: • the cue has its own transition, → it continues by itself, * it has notes."),
    ]),
    ("Text and surtitles", [
        ("p", "Insert \u203a Add Text\u2026 makes a picture of text to use like any image: a title, a "
              "credit, an announcement, a slide. Type the text, choose the font (Sans, Sans Bold, Serif or Mono, "
              "or the full path of a font file), its size in pixels, color, outline and its outline color, where "
              "it goes (Across: left, center or right; Up and down: top, middle or bottom), the margin from the "
              "edge, how wide the lines may be before they wrap, and a box behind it with its opacity. The "
              "preview shows it on the display's size. Add puts it in the media list; drag it onto cells."),
        ("p", "Insert \u203a Surtitles\u2026 makes one cue per title from a script: paste the text with a blank "
              "line between titles, choose the layer and the cue to start from, and the style (a box at the "
              "bottom to begin with). Make Cues puts each title on that layer in the next cue, adding cues at "
              "the end when there are not enough, and names each cue after its first words. GO then steps "
              "through the titles; Edit \u203a Undo removes them all at once."),
        ("list", [
            "Right-click a text item in the media list \u203a Edit Text\u2026 to change it: the new picture "
            "replaces the old one in every cell (with blind editing, the cue on the output waits for Update "
            "Output).",
            "The pictures are PNG files with transparency, drawn at the display's size, in a folder named "
            "after the show (\u201c<show> text\u201d next to the show file; before the show is saved, in "
            "~/.visualdeck/text). The show remembers how each was made, so a show opened where a picture is "
            "missing draws it again, and Collect Show copies them like other media.",
            "Text is drawn once, so it costs no more than any still image while the show runs.",
        ]),
    ]),
    ("Sound", [
        ("p", "Preferences \u203a Audio \u203a \u201cPlay the sound of videos on\u201d: Off (the default), the system "
              "default output, or a specific device. Then the videos on the output play their first audio track."),
        ("list", [
            "Test Sound (next to the delay) plays a one-second 440 Hz tone on the chosen output, even before you "
            "save, so you can check the device and the speakers.",
            "Each video's Volume is in the position editor (100 % = as recorded, up to 200 %).",
            "Delay the sound by \u2026 ms (Preferences \u203a Audio, 0\u20131000): projectors and TVs show the "
            "picture a little late, often 30\u2013100 ms; delay the sound by the same amount so they match. Film a "
            "clap, or play a clip with a flash and a beep, to find the value.",
            "Fades fade the sound with the picture; a crossfade crossfades it. Blackout fades it out.",
            "The sound starts with the picture and starts again when the video loops. The next cue's sound is "
            "prepared before GO.",
            "A video at a speed other than 1\u00d7 plays silent. A live source with sound (a stream or camera "
            "that sends audio) plays it as it arrives, at the layer's Volume, about a tenth of a second behind; "
            "the sound delay setting does not apply to it.",
            "Output Health shows the output, how many videos are sounding, the level and any underruns "
            "(gaps when sound could not be decoded in time).",
        ]),
    ]),
    ("Live sources", [
        ("p", "Insert \u203a Add Live Source\u2026 adds a network stream or a camera to the media list (right-click "
              "it there \u203a Test Live Source\u2026 to check it again later); drag it onto "
              "cells like any media. Type its address and press Test: VisualDeck connects and shows the picture "
              "size, frame rate, codec, whether it has sound and a still of what it sends (half a second in, "
              "after a camera's exposure settles), or why it got no picture."),
        ("list", [
            "udp://0.0.0.0:5000 receives MPEG-TS sent to this computer on port 5000 (a multicast address joins "
            "the group). rtsp://, srt://, rtmp://, http(s):// (HLS) and tcp:// addresses are opened the same "
            "way. RTSP uses TCP.",
            "Cameras: dshow://video=<name> on Windows, v4l2:///dev/video0 on Linux, avfoundation://<index> on "
            "macOS, if the FFmpeg inside VisualDeck has camera support (the Add Live Source window says when it "
            "has none). Find Devices lists the cameras and capture cards FFmpeg can see; click one to put its "
            "address in, then Test. A camera used in any cue stays connected while the show uses it (opening "
            "one takes longer than a cut waits), so cutting to it is immediate.",
            "A source is opened once and shared by every cue that uses it, so a fade between two cues with the "
            "same camera works. The next cue's sources are connected before GO, so the picture is there at once.",
            "If the signal stops, the last picture stays on the output and VisualDeck reconnects by itself; "
            "Output Health shows the source as retrying (an error while it is on the output).",
            "Position, size, rotation, opacity, color and masks work as for videos. A live source has no "
            "length: \u201cContinue when its videos end\u201d ignores it.",
            "NDI\u00ae: ndi://<source name>, for example ndi://STUDIO-PC (Camera 1). Find Devices also lists "
            "the NDI sources on the network. NDI needs the NDI Runtime on this computer: install NDI Tools or "
            "the NDI Runtime from ndi.video. To send VisualDeck's picture as an NDI source, see Video outputs. "
            "NDI\u00ae is a registered trademark of Vizrt NDI AB.",
            "Blackmagic DeckLink and UltraStudio inputs: on Windows, Desktop Video's capture driver makes the "
            "card a capture device, so Find Devices lists it (dshow://video=<its name>).",
            "Spout (Windows): spout://<sender name>, or spout:// for the active sender, receives the picture of "
            "another program on this computer (Resolume, TouchDesigner and others that send Spout); Find Devices "
            "lists the senders. To send VisualDeck's picture to them, see Video outputs.",
            "Plugins can add other kinds of live source with their own addresses (Window \u203a Plugins); the "
            "examples in the Add Live Source window list them.",
        ]),
    ]),
    ("Running the show", [
        ("list", [
            "GO (Space): next cue (an empty cue shows black). After the last cue GO returns to the first. To "
            "make GO stay on the last cue that has media instead, untick Show \u203a GO After the Last Cue "
            "Returns to the First (saved with the show).",
            "Show \u203a Preshow Check\u2026: before the house opens, one list of what to fix (\u2715) and what to look "
            "at (!), then what is fine (\u2713): the output display, missing media, output errors and late frames, "
            "cameras and streams that cannot be opened, effects that cannot be drawn or need Performance Mode, "
            "remote controls that are on but not listening, the sound output, free disk space, a test pattern "
            "left on, unsaved changes and whether editing is locked. It changes nothing; fix what it lists and "
            "press Check Again. Copy puts the list on the clipboard.",
            "Show \u203a Lock Editing (Ctrl+L): during a show, nothing in the cue grid or the media list can be "
            "changed by accident (drops, deletes, edits, renames, cue settings, undo); an attempt shows a notice "
            "above the preview. GO, BACK, selecting cues, Blackout, remotes and output settings still work. The "
            "title bar shows [LOCKED]. The lock lasts until you turn it off or close VisualDeck.",
            "BACK (Shift+Space): previous cue that has media. The next and the previous cue are prepared in the "
            "background, so GO and BACK start their videos at once.",
            "Blackout (Ctrl+B): fades the output to black with the show's transition; the button turns red "
            "(OUTPUT BLACK). GO then continues with the next cue.",
            "Go to cue 1\u20139 with its transition: Ctrl+1 \u2026 Ctrl+9. Clicking a cue header cuts to it.",
            "Show \u203a Start Cue From\u2026 (rehearsals): choose a cue and a time into it (12.5 or 1:02.5); "
            "Start cuts to the cue with its videos and their sound at that point, as if it had been playing "
            "that long, allowing for each video's speed, in and out points, direction and loop. The cue clock "
            "and the cue's follow count from there. On the browser remote: type the time in \u201cStart a cue "
            "from\u2026\u201d, then tap the cue (the field clears after one use).",
            "Transition and Timing (under the preview) are the show default; a cue can override them in Cue "
            "Settings. Fade is a straight crossfade, Smooth Fade eases in and out, Dip to Black fades the old cue "
            "to black and then the new one up (each half takes half the time). Wipe uncovers the new cue from a "
            "side, Push slides it in from a side while the old one goes out the other, Iris opens it as a "
            "circle from the middle, and Image Wipe uncovers it in the order of a picture's brightness (dark "
            "parts first: a gradient, a shape, a texture). Options\u2026 next to the transition (the Transition "
            "options window) sets the side "
            "they come from, the soft edge (0\u201350 % of the way; not for Push) and the Image Wipe's picture "
            "for the show; a cue's own (Cue Settings) has the same options. An Image Wipe whose picture is "
            "missing is drawn as a fade, and Preshow Check says so; Collect Show copies the pictures. "
            "Transition None cuts; the next cue's videos are prepared before the cut, so a cut never "
            "shows black.",
            "Presentation Mode (under the preview; Show \u203a Presentation Mode On/Off, Ctrl+P) makes the show "
            "run by itself: see the Presentation Mode topic.",
            "Show \u203a Cue Settings (live cue)\u2026 (Ctrl+E) opens the settings of the cue on the output; Show "
            "\u203a Go to Cue 1 \u2026 9 is a reminder of Ctrl+1 \u2026 Ctrl+9.",
        ]),
        ("p", "The cue after the live one is preloaded, so it starts at once on GO."),
        ("p", "While VisualDeck is open, Windows does not go to sleep or turn its displays off. No power "
              "setting is changed: when VisualDeck closes, the computer's own settings apply again."),
        ("p", "Show \u203a Schedule\u2026 runs cues at set times of day (for installations and opening hours): add "
              "events with a time (24 h), days, and Go to cue / GO / Blackout, then tick Run this schedule. Each "
              "event runs in its minute, once a day, on this computer's clock; events missed while VisualDeck was "
              "closed are not caught up. The next event is shown under the cue clock. The schedule is saved with "
              "the show."),
        ("p", "Under Output and Cue, the cue clock shows how far the live cue's longest video has got (at its "
              "speed): \u201cVideo 00:12 / 01:30  -01:18\u201d, or \u201cloop 2\u201d while it loops; \u201cCue 00:12\u201d for "
              "cues without video. It counts from the cut or the start of the fade, so it can run a fraction of a "
              "second ahead of the picture, and it is also shown on the browser remote."),
    ]),
    ("Presentation Mode", [
        ("p", "Presentation Mode plays the cue list by itself, like a slideshow: one GO starts it, and VisualDeck "
              "then goes to the next cue every few seconds without anyone pressing GO. Use it for a looping "
              "foyer or exhibition display, a rehearsal run-through, or any show that should advance on a fixed "
              "beat. It is off unless you tick Enable."),
        ("list", [
            "Turn it on: under the preview, Presentation Mode \u203a tick Enable (Ctrl+P switches it on and off). "
            "Set Seconds (how long each cue stays) and tick Loop to start again from the first cue after the "
            "last one. These are saved with the show.",
            "Start: press GO (Space, the GO button, OSC /visualdeck/go or the browser remote's GO). It goes to the "
            "next cue at once, with that cue's transition, and then on to the next one every Seconds. The GO "
            "button turns red and reads STOP while it runs.",
            "Stop: press STOP (the same button, Space or /visualdeck/go). The cue on the output stays up; nothing "
            "is cut. Unticking Enable also stops it.",
            "Empty cues are skipped. At the end of the cue list it stops on the last cue with media, or with "
            "Loop goes on with the first one.",
            "Seconds counts from the start of each cue's transition, so it includes the fade: with a 2 s fade "
            "and 5 s, each cue is fully up for about 3 s. Keep Seconds longer than the longest fade.",
            "While it runs, each cue's own follow (Cue Settings \u203a Then: Continue \u2026) is not used; the "
            "Seconds timer decides. Videos keep playing (and looping) for as long as their cue is up.",
            "BACK and a click on a cue header work while it runs; the next step still comes when the timer "
            "runs out, and goes on from the cue then on the output. To hold on a cue, press STOP.",
        ]),
        ("p", "To have some cues continue by themselves and others wait for GO, leave Presentation Mode off and "
              "use Cue Settings \u203a Then: Continue to the next cue after a number of seconds, or when its "
              "videos end, on the cues that should continue."),
    ]),
    ("Starting with the computer", [
        ("p", "For a show that runs by itself (a foyer screen, an exhibition, a shop window), VisualDeck can come "
              "back on its own after a restart or a power cut. File \u203a Preferences\u2026 \u203a Startup:"),
        ("list", [
            "Start VisualDeck when you sign in to Windows: adds VisualDeck to the programs your account starts "
            "when you sign in (Task Manager \u203a Startup apps lists it; if it shows Disabled there, Windows "
            "does not start it). Untick it to remove it; uninstalling VisualDeck removes it too.",
            "When it starts this way, run Presentation Mode if the show has it on (on by default): the show's "
            "Presentation Mode starts by itself, as if GO were pressed, so it goes to the next cue at once and "
            "then on every Seconds. Started by hand, VisualDeck always waits for GO.",
        ]),
        ("p", "Every start, by hand or at sign-in, opens the last show (the first one under File \u203a Recent "
              "Projects), opens its output on the displays it uses and puts up the cue that was live when the show "
              "was saved. Save the show on the cue it should start on. A show schedule (Show \u203a "
              "Schedule\u2026) runs as usual."),
        ("p", "Started at sign-in, VisualDeck asks nothing that would wait for an answer. Unsaved changes found "
              "from before (after a crash or a power cut) are not loaded: the show runs as it was saved, and the "
              "changes are offered the next time you open the show. A show from a newer version opens without "
              "the warning, and a show that cannot be opened leaves an empty show. The log (Help \u203a Open "
              "Log Folder) records each of these."),
        ("p", "Three settings are the computer's, not VisualDeck's. Windows must sign in by itself: Microsoft's "
              "Autologon tool (Sysinternals) does that, and keeps the password encrypted in the registry, where "
              "anyone with administrator rights can read it, so use an account made for the show. To start again "
              "after a power cut, set the computer's firmware (BIOS or UEFI) to turn on when power returns; the "
              "setting's name depends on the maker. And set Windows Update's active hours, so it does not restart "
              "the computer during the show. While VisualDeck is open, Windows does not sleep or turn the "
              "displays off."),
    ]),
    ("Cue settings and follow", [
        ("p", "Right-click a cue header › Cue Settings… (Ctrl+E for the live cue):"),
        ("list", [
            "Name.",
            "Transition: Show default, None (cut), Fade, Smooth Fade, Dip to Black, Wipe, Push, Iris or Image "
            "Wipe, and its time (blank uses the show default). For Wipe, Push, Iris and Image Wipe: the side the "
            "new cue comes from, the soft edge and the picture (see Running the show).",
            "Then: Wait for GO, Continue to the next cue after a number of seconds, or Continue when its videos "
            "end (the longest video). The time counts from the cut or from the start of the cue's fade. A "
            "countdown appears above the preview; GO, BACK or Blackout cancel it. \u201cWhen its videos end\u201d "
            "waits for the video itself to reach its end (or its out point) rather than a computed time, "
            "so a slow start does not cut off its last frames; if the video is stuck it continues 2 s late.",
            "Notes: shown above the preview while the cue is live (and on the browser remote).",
            "Number (next to Name): an optional cue number such as 12 or 12.5, shown on the header. OSC "
            "/visualdeck/cue 12.5 and MIDI Program Change use it before the cue's position, so inserting a cue "
            "does not change what a remote calls up. Ctrl+1 \u2026 Ctrl+9 and the browser remote's list stay "
            "positional.",
            "Timecode: HH:MM:SS:FF. With MIDI Setup \u203a Follow MIDI timecode or LTC Setup \u203a Follow LTC "
            "on, VisualDeck goes to the cue (with its transition) when the running timecode reaches that time. "
            "Jumping the timecode "
            "(locate, rewind) changes nothing; the next time reached while running does. A time reached during "
            "a fade runs when the fade ends.",
            "Keep ready: the cue's videos stay loaded and paused on their first frame, like the next cue's, so "
            "jumping to it out of order (a standby, an encore) is as quick as GO. At most four cues are kept "
            "ready this way; each keeps a decoder busy. While following timecode, the cue the timecode reaches "
            "next is kept ready by itself, and so is a scheduled cue in the minute before it runs.",
            "Actions (Edit\u2026): things the cue does when it starts, in order, added by plugins: for example "
            "Projector power, Projector shutter and Projector input (PJLink, below). They run beside the "
            "output and never hold it up; one that fails is logged and shown in Output Health. They run when "
            "the cue starts (GO, a click, a follow, a remote, Start From), not when a show is opened. A show "
            "keeps the actions of a plugin this computer does not have, and skips them.",
        ]),
        ("p", "While Presentation Mode runs, its timer is used instead of per-cue follows."),
        ("p", "Projectors (PJLink, a plugin that comes with VisualDeck): in Window \u203a Plugins \u203a PJLink "
              "projector control \u203a Settings\u2026, list the projectors as Name=address, separated by commas "
              "(Main=192.168.1.50, Side=192.168.1.51; add :port if not 4352), and the PJLink password if they "
              "use one. Cue actions then turn them on or off, close or open the shutter (A/V mute) and choose "
              "the input (31 is usually HDMI 1); Projector names one, or All. Window \u203a Plugin Tools \u203a "
              "Projectors (PJLink)\u2026 shows each one's power, shutter, input, lamp hours and errors. "
              "Projectors take 30 s or more to warm up and to cool down."),
    ]),
    ("Blind editing", [
        ("p", "By default, editing the cue that is on the output does not change the output. Your changes are "
              "saved in the show, the button next to GO turns amber (Update Output – live cue edited) and a "
              "second preview, EDITED CUE, shows the cue as edited (each video as a still: its first frame, or a "
              "later one when it starts black, as in a fade-in)."),
        ("list", [
            "Update Output (Ctrl+U) puts the edits on the output. Unchanged videos keep playing; new videos "
            "are prepared first, so there is no black frame.",
            "Triggering the cue again, or going to another cue, also uses the edited version.",
            "Changing the output display or a layer's display applies at once and never reveals pending edits.",
            "Preferences › Editing the live cue › Apply immediately switches to live editing.",
        ]),
    ]),
    ("Position editor", [
        ("p", "Double-click a cell (or right-click \u203a Edit). The canvas on the left shows the layer on its "
              "output. The settings are on the right, in sections: Position and size, Opacity and blend, Color, "
              "Playback (videos only), Mask, Warp points, Effects and Animation (see Animation). Click a section's name to open or close it; a closed "
              "section shows what is set in it (for example \u201c50 %, Add\u201d or the effects' names), and "
              "the sections you leave open are open again for the next layer. Drag the picture to move it, drag a "
              "corner to resize it (hold Ctrl to keep its shape), then Save (Enter) or Cancel (Esc)."),
        ("list", [
            "Opacity (0–100 %) multiplies with fades.",
            "Blend: Normal, Add, Multiply or Screen. Blend modes need Performance Mode; the other render modes "
            "draw them as Normal.",
            "Color: Brightness, Contrast and Saturation (Reset color puts them back). They work in every "
            "render mode; in Balanced and Compatibility Mode they cost some CPU time per video frame.",
            "Speed (videos only): 0.25\u00d7 to 4\u00d7, applied at once to a playing video. \u201cContinue when "
            "its videos end\u201d allows for the speed. Fast speeds need the decoder to keep up; Output Health "
            "shows if it does not.",
            "Direction (videos only): Forward, Reverse (from the last frame to the first) or Ping-pong (forward, "
            "then back, and so on). Changing it starts the video again from its first frame in that direction; "
            "the old picture stays up until then. Backwards videos play silent. Long-GOP files (most H.264 "
            "and HEVC) cost more to play backwards; files with only key frames (MJPEG, ProRes) cost the same "
            "as forward. A ping-pong video counts twice its length for \u201cContinue when its videos end\u201d.",
            "In and out (videos only): play only part of a clip, from In to Out, in seconds from the clip's "
            "start (12.5, or 1:02.5 for minutes). Empty In is the start, empty Out the end. Loops, Reverse, "
            "Ping-pong, the sound, the cue clock and \u201cContinue when its videos end\u201d all use the part "
            "between them. Changing them starts the video again at In.",
            "Volume (videos only): 0\u2013200 % of the clip's sound, when Preferences \u203a Audio plays the sound "
            "of videos (off until you choose an output).",
            "Warp points: bend the layer's picture onto a surface \u2014 a set piece, a column, a screen at an "
            "angle. Open Warp points and dots appear on the picture: drag a corner dot for a keystone, or set "
            "Points to more than 2 \u00d7 2 (up to 9 \u00d7 9) to bend it along a curve; the picture follows a "
            "smooth surface through every dot. Click a dot and use the arrow keys for 1 px steps (Shift: 10 px). "
            "Changing the number of points keeps the shape; a position that would fold the picture over itself is "
            "refused; Reset warp makes it flat again. The warp moves, turns and scales with the layer, works in "
            "every render mode, and the mask, color, opacity and effects follow the bent picture. A display's "
            "corner pin and mesh (Window \u203a Corner Pin, Mesh and Edge Blend) bend everything on that display; "
            "warp points bend one layer.",
            "Mask: show only part of the layer. Rectangle (a crop) or Ellipse (fits the rectangle); Left, Right, "
            "Top and Bottom move each side in (as a percentage of the media); Soft edge fades the edge over a "
            "width given as a percentage of the media's shorter side; Invert shows only what is outside. The "
            "mask moves, scales and turns with the layer, and the dashed outline on the canvas shows it. None "
            "removes it. Reset (under Presets) resets position, size and rotation only.",
            "Effects (Performance mode only): shader effects on the layer's picture \u2014 Blur, Invert, "
            "Kaleidoscope, Mirror, Pixelate, RGB Split, Tint, Trails (fading trails behind what moves) or "
            "Wave \u2014 each with its own controls. Add effect\u2026 "
            "adds one (up to four, applied in order: each works on the result of the one above it); \u25b2 "
            "\u25bc change the order and \u2715 removes one. Effects are "
            "drawn before position, opacity, color, mask and blend. The editor's canvas shows them as the "
            "output draws them (moving ones move) while the output window is open in Performance Mode; the "
            "line under the canvas says when it cannot. Wave moves by itself, so a still image with Wave is "
            "redrawn every frame. Balanced and Compatibility mode draw the layer without its effect. Each "
            "effect is described in the Shader effects topic.",
            "Your own effects: put ISF filter files (.fs, the Interactive Shader Format: a GLSL shader with "
            "a JSON header, with an image input named inputImage) in the folder .visualdeck\\effects in your "
            "user folder. They are listed, and changes to them used, the next time you open a layer's "
            "editor; a file with the name of a built-in effect replaces it. File \u203a Collect Show copies "
            "the show's own effects into an effects folder next to the collected show, and a show finds the "
            "effects in the effects folder next to its file first. Filters with float, bool, long, color and "
            "point2D inputs work, also with several passes and buffers (PASSES with TARGET, PERSISTENT, "
            "FLOAT, WIDTH and HEIGHT); extra images, audio inputs and imported images do not (the editor "
            "says why). If the output cannot compile an effect, the layer is drawn without it and the editor "
            "shows the compiler's message with the file's line number.",
            "With live editing, changes reach the output while you drag; with blind editing they wait for "
            "Update Output.",
        ]),
    ]),
    ("Animation", [
        ("p", "Position editor \u203a Animation moves a layer while its cue plays: an entrance, an exit and "
              "keyframes. They play in every render mode, on the output and in the preview. Preview plays them "
              "on the editor's canvas (an exit set for leaving the cue or for a remote control is played "
              "half a second after the rest); clicking the canvas stops it."),
        ("list", [
            "Entrance: Fade (a dissolve), Fly (from just outside an edge, or from a point given in percent of "
            "the display), Slide (a short move with a fade), Push (from one whole display away), Zoom (from "
            "nothing), Spin (a turn while growing), Wipe (revealed from a side) or Iris (a circle opening from "
            "the middle), with its Time, Delay and Easing (Linear, Ease in, Ease out, Ease in and out, "
            "Overshoot, Bounce). When: when the cue starts, or by remote control (the layer stays hidden until "
            "then).",
            "Exit: the same kinds, moving out. When: when the cue is left (the layer stays on top of the next "
            "cue until its exit has played, whatever the next cue's transition; a video keeps playing until "
            "then), after a time (At, seconds after the cue starts; the layer then stays out for the rest of "
            "the cue), or by remote control.",
            "Keyframes: set the position, size, rotation and opacity the layer has at a time (seconds from the "
            "cue's start): type the time in At, place the layer on the canvas (or set opacity), and press Set "
            "key. Between two keys the layer moves with ease in and out. Click a key in the list to see and "
            "change it (press Set key again), Delete removes it. Before the first key the layer holds it, after "
            "the last it holds the last, or starts again from the first with Loop the keyframes. An entrance "
            "or exit moves the keyframed layer in or out.",
            "Presets: Save as\u2026 keeps the animation under a name in the show; Apply gives it to the layer "
            "you are editing.",
            "Remote control: /visualdeck/layer_in and /visualdeck/layer_out over OSC (or POST "
            "/api/layer/<n>/in and /out) play a layer's entrance or exit now; see Remote control. A layer "
            "without an exit fades out in half a second.",
            "Start Cue From starts the animations as far in as the videos. Update Output does not start an "
            "entrance again (the cue keeps running); GO to the cue does.",
            "A wipe or an iris works with a mask: while it runs, it replaces a layer's own ellipse mask (a "
            "rectangle mask is kept). A Fly starts outside the display by the layer's own size; Push and Slide "
            "do not depend on it.",
        ]),
    ]),
    ("Live visuals", [
        ("p", "For VJ sets, concerts and club nights: a beat clock, clips launched on the beat, generated "
              "pictures, effects that follow the music, and controller lights."),
        ("list", [
            "Tempo (under the preview): the show's tempo in beats a minute and four dots for the beats of a bar. "
            "Tap (Show \u203a Tap Tempo, Ctrl+Shift+M, OSC /visualdeck/tap) on each beat: the tempo follows "
            "the last taps and the beat falls on the taps; a pause of more than 2 s starts a new count. Type a "
            "tempo and press Enter to set it (OSC /visualdeck/bpm). The tempo is saved with the show.",
            "Preferences \u203a Tempo takes the beat from MIDI clock instead (the MIDI input of Remote control; "
            "Start puts the beat at 1, Stop holds it, Continue goes on) or from an Ableton Link session "
            "through Carabiner, a free program from Deep Symmetry that runs beside VisualDeck and joins the "
            "session (VisualDeck reads its tempo and beat on TCP port 17000 and tries again every 2 s when it "
            "is not running). The row under the preview then shows the source (\u201cLink, 2 peers\u201d, "
            "\u201cMIDI clock: no clock\u201d), and taps change nothing.",
            "Clip launch mode (Show \u203a Clip Launch Mode, saved with the show): the grid becomes a clip "
            "launcher, as in VJ programs. Click a cell to play it on its layer in place of what that layer "
            "plays (from any cue); click the playing cell again, or an empty cell of that layer, to stop the "
            "layer. Click a cue's header to launch the whole column as a scene: every layer plays its cell "
            "there, and layers with no cell there stop. GO launches the next scene, BACK the one before; "
            "Presentation Mode and remotes that go to a cue launch scenes too. Show \u203a Launch Clips "
            "sets when a launch takes effect: At Once, On the Next Beat or On the Next Bar of the tempo "
            "(the tempo's row then ends in \u201c\u00b7 beat\u201d or \u201c\u00b7 bar\u201d). A launched cell has a green border, a cell waiting for its beat a blinking amber one, a layer about to stop a "
            "blinking red one. Launches are cuts (no fades), and a cell's edits reach the output the next "
            "time it is launched. OSC /visualdeck/launch and /visualdeck/stop_layer, HTTP /api/launch and "
            "/api/stop_layer. Clicks launch while editing is locked; moving cells does not.",
            "A pad controller as the grid (Window \u203a MIDI Grid\u2026): its pads are the cells (rows are "
            "layers, the top row layer 1; columns are cues from First cue shown on). A pad press launches its "
            "cell in clip launch mode (an empty pad stops its layer), or goes to its cue otherwise; notes "
            "learned for GO, BACK, Blackout or Update Output keep their meaning. The pads come in on the MIDI "
            "input (Preferences \u203a Remote control \u203a MIDI, set to the controller); the lights go out "
            "on the output port chosen in MIDI Grid, one Note On per pad whose velocity sets its color: Empty "
            "pad, Has media, Playing, Waiting to start, Waiting to stop. Controller fills these in for an APC "
            "mini (taken from a description of the controller, not tried on one) or a generic 8 \u00d7 8 pad "
            "grid; set them for yours from its manual. Only changes are sent; Preshow Check says whether the "
            "lights are on.",
            "Effects that follow the music: in an effect's controls (Position editor \u203a Effects, or Window "
            "\u203a Output Effects), open Follow sound or beat and choose, for any slider, list or on/off "
            "input, what moves it: Level (the whole sound), Bass, Mid or Treble, Beat (a pulse on every beat "
            "of the tempo, falling away before the next) or Bar (a ramp over each bar of four beats). By sets "
            "how far: +100% moves it across its whole range at full signal, \u221250% half way the other "
            "way; the slider sets where it rests. A list steps through its choices; an on/off input turns the "
            "other way while the signal is past half. Colors and points do not follow.",
            "The sound comes from an audio input: Preferences \u203a Tempo \u203a Sound for effects (Off by "
            "default). Use a line from the sound desk, a microphone, or a loopback device for what this "
            "computer plays. Each of Level, Bass, Mid and Treble has its own automatic gain (quiet and loud "
            "rooms both move effects across their range); very quiet sound (below about \u221240 dBFS) counts "
            "as silence. With the input off, inputs that follow the sound rest where their sliders are, and "
            "Preshow Check says so. Like all effects, this needs Performance Mode.",
            "Generators (Insert \u203a Add Generator\u2026): pictures VisualDeck makes itself, with no media "
            "file. Color; Gradient (two colors, linear at an angle or radial from the middle); Noise (soft "
            "clouds moving between two colors: Size of a cloud, Speed, and a pattern number for another "
            "pattern); Live text (drawn like Add Text, with {time}, {hm} and {date} from this computer's "
            "clock, and Scroll to run it across as a ticker). The preview moves as the output will. They are "
            "added to the media list like a live source (drag one to a cell) and take position, opacity, "
            "masks, effects and animation like any layer, in every render mode. Edit Generator\u2026 (right-"
            "click it in the media list) changes it everywhere the show uses it; the output shows the change "
            "the next time its cue starts. They are played by the Generators plugin that comes with "
            "VisualDeck (Window \u203a Plugins); with it off they are not drawn, and Preshow Check says so.",
        ]),
    ]),
    ("Shader effects", [
        ("p", "Effects change a layer's picture (Position editor \u203a Effects) or everything a display shows "
              "(Window \u203a Output Effects). They need Performance Mode (Preferences \u203a Rendering); "
              "Balanced and Compatibility Mode draw the picture without them. Up to four on one layer or display, "
              "applied in order: each works on the result of the one above it."),
        ("defs", [
            ("Blur", "Softens the picture. Radius in pixels (0\u201350)."),
            ("Invert", "Turns the picture into its negative. Amount blends from the picture (0) to the negative (1)."),
            ("Kaleidoscope", "Repeats a wedge of the picture around a center, like a kaleidoscope. Sides (2\u201316) "
                             "is how many times; Turn rotates the wedge (animate it from a fader or OSC for a "
                             "turning kaleidoscope); Center is the point it turns around (0.5, 0.5 is the middle). "
                             "On a picture with large plain areas the result can look plain too: move Center onto "
                             "the detail."),
            ("Mirror", "Mirrors one half onto the other. Keep chooses the half that stays: left, right, top or bottom."),
            ("Pixelate", "Large square pixels. Size is their width as a share of the picture's width."),
            ("RGB Split", "Shifts the red and blue channels apart. Distance and Angle (direction)."),
            ("Tint", "Colors the picture with one color, keeping its light and dark. Amount blends it in."),
            ("Trails", "Leaves fading trails behind what moves: each frame keeps part of the frame before (Keep, "
                       "0\u20130.98; higher = longer trails). Only something that moves leaves a trail: on a "
                       "still image, or a layer that does not move, Trails shows no change. Use it on video, on "
                       "a live camera, or on a layer that a fade or another effect (Wave, Kaleidoscope turning) "
                       "is moving."),
            ("Wave", "A moving ripple across the picture. Strength is how far it bends (0 to 0.08, a share of the "
                     "picture; 0.01 is subtle, 0.05 strong), Waves how many ripples across it, Speed how fast "
                     "they travel, Up and down turns them vertical. It moves by itself, so a still image with "
                     "Wave is redrawn every frame."),
        ]),
        ("list", [
            "Seeing the result: the position editor's canvas shows the layer with its effects in Performance "
            "Mode; the output shows them when the cue is on it (with blind editing, after Save and Update Output).",
            "Effects run at the size the layer is drawn on the output (a 4K clip shown at 1920 wide runs its "
            "effects at 1920), so they cost no more than the picture the audience sees.",
            "Inputs can also follow the sound or the beat (Follow sound or beat, under the inputs): see Live "
            "visuals.",
            "Presets on this computer (under the effects): Save as\u2026 keeps the effects with all their "
            "settings (and what their inputs follow) under a name, for any show on this computer; Apply puts a "
            "preset's effects in place of the ones there (in Window \u203a Output Effects it asks first, as "
            "that reaches the output at once); Delete removes it. They are kept in effect_presets.json in the "
            ".visualdeck folder of your user folder; an effect missing on this computer is named "
            "\u201c(missing)\u201d.",
            "Remote control: every input can be set by OSC (/visualdeck/effect), the browser remote (Effects on "
            "the output) and MIDI faders (MIDI Setup); see the OSC commands topic.",
            "Your own effects: ISF filter files (.fs) in the folder .visualdeck\\effects in your user folder "
            "(see Position editor).",
            "If the graphics card cannot compile an effect, the layer is shown without it, the editor shows the "
            "compiler's message, and Output Health turns to WARN.",
        ]),
    ]),
    ("Outputs and test patterns", [
        ("list", [
            "Output: None (no output window), a single display, or Multiple: then the \u2699 button under "
            "each layer header chooses that layer's display, and Also on puts the same layer on more displays "
            "(for example the same picture on a projector and a confidence monitor, or on two projectors). "
            "Each display keeps its own corner pin, mesh, edge blend and output effects; the layer's position "
            "is the same on each, relative to that display's size.",
            "Window \u203a Corner Pin, Mesh and Edge Blend\u2026: drag the four corners of a display's picture so "
            "it lines up with a screen a projector hits at an angle (keystone). Click a corner and use the arrow "
            "keys for 1 px steps (Shift: 10 px); Reset Corners puts them back.",
            "Mesh warp (same window, Edit mesh points): for a curved screen or a surface four corners cannot fit. "
            "Choose how many points (Columns and Rows, 2 to 9; changing them keeps the shape), then drag a point "
            "or click it and use the arrow keys. The picture bends smoothly through every point, inside the corner "
            "pin (moving a corner moves the whole mesh). A shape that would fold the picture over itself is "
            "refused. Reset Mesh makes it flat again. In Balanced and Compatibility Mode a change takes a moment "
            "(about a tenth of a second at 1080p) to reach the output.",
            "Bézier handles (same window): tick B\u00e9zier handles and click a mesh point: four handles show the "
            "curve through it, across and down. Drag a handle to change how the picture bends at that point "
            "(the opposite handle follows, so the curve stays smooth); Smooth Point gives it back its own "
            "smooth curve. A point with handles keeps them when it is moved. Changing the number of points "
            "keeps the shape but drops the handles.",
            "Surfaces (same window): Add Surface sends a part of the display's picture to its own place on the "
            "output, so one projector can cover several set pieces. Each surface has a name, its part of the "
            "picture (left, top, right, bottom in pixels of the picture the display is given: its own layout, "
            "or the whole canvas in Span mode), a turn (degrees), and its own corner pin and mesh: choose it in "
            "Edit and drag as for the whole display. The first surface takes over the display's corner pin and "
            "mesh; with surfaces those of the whole display are not used, and outside the surfaces the output "
            "is black. Later surfaces are drawn over earlier ones. Edge blend and mask cover the whole "
            "display. Delete removes the chosen surface. Window \u203a Test Pattern \u203a Grid per Surface "
            "draws a grid with its name in each surface's part, to line them up.",
            "Mask picture (same window): a picture (PNG, JPEG, \u2026, any size: it is stretched to the display) "
            "whose white parts show and black parts are hidden, grays in between; Invert swaps them. It is "
            "applied last, in the projector's own coordinates, so it stays put whatever the picture does: "
            "paint it to keep light off a proscenium, a doorway or the audience. Preshow Check warns when a "
            "mask picture is missing; Collect Show copies them.",
            "Edge blend (same window): where two projectors overlap, give each the overlap in pixels on that side "
            "(Left, Right, Top, Bottom). The picture fades out across it so the overlap is not brighter. Gamma "
            "matches the projector (2.2 is typical); Curve sets how quickly the fade rises. Both apply at once, in "
            "every render mode, and are saved with the show. The output preview shows the result.",
            "Window \u203a Span Displays\u2026: one picture across displays side by side, e.g. two projectors "
            "whose edges overlap. Tick the displays (left to right), give the overlap in pixels, keep Blend the "
            "overlaps on, and Apply: Output becomes Span, every layer goes to every display in the span, and "
            "the position editor lays layers out on the whole picture (its size is shown in the window). Each "
            "display shows its part at full resolution; corner pins, meshes and edge blends still work per "
            "display for fine alignment. The preview shows the whole picture. Remove Span goes back to the "
            "first display; the edge blends Apply set stay on the displays, so remove them in Corner Pin, Mesh "
            "and Edge Blend\u2026 if a display is used alone.",
            "A span can also be a grid (a video wall, four projectors): set Displays per row and a Vertical "
            "overlap; the displays fill the rows top to bottom, left to right, in their screen order.",
            "Slices: tick Set each display's part by hand to give the picture's size and, for each display, "
            "the rectangle of the picture it shows (x, y, width, height in pixels; it starts from the layout "
            "above). A part of another size than its display is scaled to fill it, so one display can show a "
            "zoomed part of the picture, or an LED processor can take its input from any part. Parts may "
            "overlap or leave gaps; blends are not set for them (set them in Corner Pin, Mesh and Edge Blend). "
            "Turned \u00b0 turns a part on the picture (clockwise): its display shows that turned rectangle "
            "upright, for a projector or LED panel mounted on its side.",
            "Window \u203a Output Effects\u2026 (Performance mode only): shader effects on everything a display "
            "shows \u2014 the same effects as a layer's (Invert, Tint, Mirror, Kaleidoscope, Wave, \u2026), "
            "up to four in order \u2014 after its layers and before its corner pin, mesh and edge blend. It "
            "changes the output at once, also with blind editing, and is saved with the show (not in output "
            "presets). Parts of the display no layer covers stay black whatever the effect does to black, so a "
            "fade to black or Blackout still ends in black.",
            "Window \u203a Output Presets\u2026: save the output setup (the output, each layer's display and "
            "the displays it is also on, corner pins, meshes with their handles, edge blends, mask pictures, "
            "surfaces and a span with its slices) under a name, and apply it to any show later, e.g. one "
            "preset per venue or rig. Presets are kept on this computer. Apply asks first, changes the output at once, and warns "
            "when the preset was made for other displays.",
            "Window › Test Pattern (Ctrl+T toggles the grid): Grid (edges, aspect circle, center), Color bars "
            "with a gray ramp, White, or Grid per Surface (a grid in each surface's part), drawn at each "
            "display's resolution. It asks before replacing a live "
            "output; Off puts the previous output back (its videos restart).",
        ]),
    ]),
    ("Video outputs", [
        ("p", "Window \u203a Video Outputs\u2026 sends a display's picture to other programs and devices: NDI on "
              "the network, Spout to programs on the same computer, and others that plugins add. What is sent is "
              "exactly what the display shows, with its corner pin, mesh, edge blend and output effects."),
        ("list", [
            "Add\u2026: Name; Send with (the kinds of output the running plugins offer); Picture of (the "
            "display to send); Size (blank sends the display's own size, or type e.g. 1280x720 for a smaller "
            "copy); Frames per second (blank sends every frame drawn); and the settings of that kind of output "
            "(such as the name receivers see).",
            "Edit\u2026, Turn On/Off and Remove change an output at once; the list shows each one's status "
            "and frames per second.",
            "The display must be in use: chosen under Output (above the preview), or in Multiple with layers "
            "on it, or part of a span. Without a picture an output waits.",
            "A picture that does not change (a still cue) is sent again once a second, so a receiver that "
            "connects later still gets it.",
            "Each output copies its display from the graphics card every frame: in Performance Mode one frame "
            "after it is shown, without waiting for the card. If Output Health shows late frames, give the "
            "output a smaller size or fewer frames per second.",
            "An output that fails (its receiver, network or device) is shown with the error here and in Output "
            "Health, and is opened again after 1 s, then up to every 5 s. It never holds up the display.",
            "Blackmagic DeckLink (Send with Blackmagic DeckLink, Windows): the picture plays out of a DeckLink "
            "or UltraStudio card's SDI or HDMI output. Set Size and Frames per second to a mode the card has "
            "(for example 1920x1080 at 50 or 59.94); Device is the card's name in Desktop Video Setup, or blank "
            "for the first card. With a reference signal (black burst or tri-level) on the card's reference "
            "input, the card locks its output to it; the status says reference locked or no reference. It "
            "needs Blackmagic Desktop Video.",
            "Spout (Send with Spout, Windows): the picture becomes a Spout sender with the Sender name you "
            "give it, for other programs on this computer. If one shows it upside down, tick Flip vertically.",
            "NDI\u00ae (Send with NDI): the picture becomes an NDI source named <this computer> (<NDI "
            "name>) on the network; Groups limits who sees it. It needs the NDI Runtime (NDI Tools, ndi.video).",
            "Video outputs are saved for this computer, not in the show.",
        ]),
    ]),
    ("Backup machine", [
        ("p", "A second computer with the same show and the same media can follow this one cue for cue, so its "
              "picture is ready if the main computer fails. Connect both computers' outputs to a video router, "
              "a switcher or the projectors' second inputs, and set them up in Window \u203a Backup\u2026:"),
        ("list", [
            "On the main computer: This is the main computer, and the backup computer's address (for example "
            "192.168.1.21). Apply.",
            "On the backup: This is the backup computer, and the main computer's address (or blank: the first "
            "main computer heard). Apply. Both use UDP port 47900 unless you change it on both; a firewall "
            "must let it through.",
            "The backup then does what the main one does: each cue with the same transition, Blackout, and a "
            "cue started on the main computer before the backup joined is joined at the same point (Start "
            "From). Edits are not copied: copy the saved show to the backup (Collect Show) after changes.",
            "If the main computer fails: switch the video to the backup, then press Take Over (Ctrl+Shift+T, "
            "or Show \u203a Take Over From Main) on the backup. It stops following and runs the show with its "
            "own GO. Follow Main Again goes back to following.",
            "Window \u203a Backup shows the state (sending, following and when the main computer was last "
            "heard, or IN CONTROL), and so does Output Health; when the backup has not heard the main computer "
            "for 2 s, Output Health reports an error.",
            "Automatic takeover (the backup takes over by itself when the main computer goes quiet) is part of "
            "the Professional edition.",
        ]),
    ]),
    ("Output Health", [
        ("p", "The line under the preview shows OK, WARN or ERROR with the output frame rate, late frames and "
              "errors. Click it, or Window › Output Health… (Ctrl+H), for details:"),
        ("list", [
            "Late frame: a gap longer than 1.5 output frames while video or a fade is on screen.",
            "Render cost, errors by type with the last message, how long cuts waited for videos, missing media, "
            "and which GPU draws the output.",
            "One row per video: on the output or preloaded, playing or held, hardware (HW) or software (SW) "
            "decoding, clip and decode frame rate, frames decoded, shown and dropped. In every render mode a "
            "video larger than 1920 \u00d7 1080 that is drawn at half its size or less (a 4K clip at Fit on a "
            "1080p display) is scaled to that size as it is decoded, which costs the output much less; its row "
            "then says, for example, \u201cscaled to 1920\u00d71080\u201d. Warp points on the layer keep its "
            "full size. A HAP or HAP Alpha clip played forward in Performance Mode is not decoded at all: its "
            "frames are already graphics-card textures (DXT) and go to the card as they are; its row says "
            "HAP to GPU. Hap Q, DXV and HAP played backward are decoded by FFmpeg as before.",
            "Copy Report puts everything on the clipboard (useful for support); Open Log Folder opens the logs. "
            "The Process line shows the app's memory (now and the highest so far), threads and how long it "
            "has been running; on Windows also the GDI objects it holds (Windows stops drawing for a program "
            "at 10,000, so a number that keeps rising is a fault to report). The Python line shows how many "
            "objects the app holds and its garbage "
            "collector's pauses: while it collects, everything waits, so a pause longer than a frame "
            "(16.7 ms at 60 fps) is a late frame. The Effects line counts the shader effects on the output; "
            "one the graphics card could not compile turns the status to WARN with the compiler's message "
            "(the layer or display is shown without it).",
            "Displays: if a display or projector is plugged in or out while VisualDeck runs, the status turns "
            "WARN. Nothing moves by itself; Rescan Displays restarts the output with the displays connected now "
            "(a short black frame, videos start again).",
        ]),
    ]),
    ("Missing media and Collect Show", [
        ("list", [
            "Missing files are marked [MISSING]. Files that moved together with the show are found again "
            "automatically when it opens.",
            "File › Relink Missing Media… (Ctrl+Shift+R): Search Folder… matches by file name and size and "
            "prefers the most similar folder; duplicates are left for you to choose with Locate Selected… "
            "(other missing files in the same folder are found too).",
            "File › Collect Show… copies the show and all its media into one new folder that can be moved to "
            "another computer, with the shader effects it uses that are not built in (in an effects folder "
            "next to the show). It never overwrites anything and can be canceled.",
            "Media list right-click: Remove from Project (the file stays on disk). For a missing file: Locate "
            "Missing File… and Relink Missing Media….",
            "Make Playback Copy… (right-click a video): a new file next to it with a key frame every half "
            "second (or every frame), and smaller if you choose (1920 \u00d7 1080 or 1280 \u00d7 720 at most). "
            "Camera and download files often have a key frame only every few seconds, so starting them "
            "anywhere else than at the start (Start Cue From, in points, reverse) means decoding everything "
            "since the last one; a copy starts at once and a smaller one is lighter to decode. With Use the "
            "copy in the cues, every cue that used the video uses the copy, at the same size on the output. "
            "The original file is not changed.",
        ]),
    ]),
    ("Remote control", [
        ("p", "Preferences › Remote control. All are off by default; OSC and the browser remote only accept "
              "commands from this computer unless you allow the network. There is no password: only allow the network on one you "
              "control."),
        ("list", [
            "OSC (UDP, default port 7700): /visualdeck/go, /back, /blackout, /update, /cue <cue number, position "
            "or name>, "
            "/ping (replies with the live cue), /effect <layer, input, value> and /display_effect <display, "
            "input, value> (an input of a shader effect on the output, also with blind editing; see "
            "docs/REMOTE_CONTROL.md).",
            "Browser remote (default port 7701): open http://<this computer>:7701/ on a phone or tablet for GO, "
            "BACK, Blackout, Update Output and a tappable cue list; Effects on the output (fold-out) has a "
            "slider, list or on/off for the inputs of the effects on the output.",
            "MIDI: Preferences \u203a Remote control \u203a MIDI Setup\u2026 \u2013 choose the input port, let Program "
            "Change select cues (program 1 = cue 1), and Learn a key or button for GO, BACK, Blackout and "
            "Update Output. Save applies it at once. Follow MIDI timecode (same window) runs cues at their "
            "Timecode (Cue Settings); the window shows the timecode coming in. Faders for effect inputs (same "
            "window): Add fader, choose a layer of the live cue or a display and the effect input (its name, "
            "or 2:amount for the second effect's), Learn, and the fader moves that input on the output.",
            "MIDI Show Control (MSC), for a lighting or sound desk or QLab: in MIDI Setup tick MIDI Show Control and "
            "set the device ID the desk sends to (0\u2013111; messages to 127, everyone, are also taken). GO with a "
            "cue number goes to that cue (a cue number set in Cue Settings first, then the position), GO without "
            "one is GO, STOP and ALL_OFF fade to black (VisualDeck has no pause); other commands are ignored. "
            "It answers the Video, Projection and All types command formats (a Sound or Lighting cue is not for "
            "it). MIDI Setup and Output Health show the last MSC message.",
            "SMPTE LTC (timecode as audio, e.g. a track from the show playback or a timecode generator): "
            "Preferences \u203a Remote control \u203a LTC Setup\u2026 \u2013 tick Follow LTC, choose the audio input "
            "and the channel that carries it (Left, Right, or Mix). 24, 25, 29.97 drop and 30 fps are recognized. "
            "Cues run at their Timecode as with MIDI timecode, which is not followed while LTC is on. The window "
            "and Output Health show the timecode and the input level. On Windows, the Microphone privacy "
            "setting may have to allow desktop apps to use audio inputs.",
            "DMX from a lighting console: Preferences \u203a Remote control \u203a DMX Setup\u2026 \u2013 Art-Net or sACN, "
            "universe and start channel of a 3-channel fixture: cue select (value n goes to cue n), GO and "
            "Blackout (each fires when it rises to 128 or more). Values already being sent when listening starts "
            "do nothing.",
            "DMX to a lighting console: in the same window, Also send the live cue \u2013 the chosen channel "
            "carries the live cue's number (0 when nothing is on the output) and the next one 255 while "
            "something is on the output, so the console can follow the video.",
        ]),
        ("p", "Details: docs/REMOTE_CONTROL.md."),
    ]),
    ("OSC commands", [
        ("p", "OSC (Open Sound Control) is how show-control software (QLab, Companion and a Stream Deck, "
              "TouchOSC, a lighting console, Chataigne, a script) tells VisualDeck what to do over the network. "
              "Turn it on in Preferences \u203a Remote control \u203a Listen for OSC on port (UDP, default 7700). "
              "It accepts messages from this computer only, unless you tick Accept commands from other computers "
              "on the network. There is no password: anyone who can reach the port can run the show."),
        ("defs", "osc"),
        ("list", [
            "Addresses are not case sensitive. A message VisualDeck does not understand (a wrong address, a "
            "cue that does not exist, the wrong arguments) is ignored and written to the log; the live show is "
            "not affected.",
            "Output Health shows whether VisualDeck is listening, on which port, and how many messages it has "
            "received; a port another program already uses shows as a warning there.",
            "Test from QLab: a Network cue with destination this computer's address, port 7700, and the "
            "message /visualdeck/go. From Companion: the generic OSC module with the same address and port.",
        ]),
    ]),
    ("Browser remote and HTTP API", [
        ("p", "Preferences \u203a Remote control \u203a Serve a browser remote page on port (default 7701). Open "
              "http://localhost:7701/ on this computer, or tick Allow phones and other computers on the network "
              "and open http://<this computer's address>:7701/ on a phone or tablet (Output Health shows the "
              "address). The page has GO, BACK, Blackout, Update Output, the cue list, the live cue, a running "
              "follow countdown and, in a fold-out, the inputs of the effects on the output."),
        ("p", "Scripts and show-control systems can use the same commands over HTTP. Every command is a POST with "
              "the header X-VisualDeck: 1 (other web pages cannot add it, so they cannot trigger cues):"),
        ("defs", "http"),
        ("p", "Example: curl -X POST -H \"X-VisualDeck: 1\" http://localhost:7701/api/go"),
    ]),
    ("Plugins", [
        ("p", "Plugins add to VisualDeck: live sources (such as NDI or Spout), video outputs, actions a cue "
              "runs when it starts, ways to control VisualDeck, effects and tools. Window \u203a Plugins\u2026 "
              "lists the plugins this computer has, what each adds, and whether it is running."),
        ("list", [
            "Turn Off / Turn On: plugins are turned on and off when VisualDeck starts, so restart it to apply. "
            "A plugin that is off adds nothing.",
            "Settings\u2026: a plugin's own settings (an address, a name, a password), saved for this computer.",
            "Install from .zip\u2026: installs a plugin from the .zip it comes in; it starts the next time "
            "VisualDeck starts. Open Plugins Folder shows where installed plugins are (~/.visualdeck/plugins); "
            "a plugin's folder can also be copied there by hand. Plugins that come with VisualDeck are in the "
            "plugins folder of the installation.",
            "A plugin runs inside VisualDeck with the same rights as VisualDeck itself: it can read and change "
            "files and use the network. Install plugins only from people you trust.",
            "Window \u203a Plugin Tools lists the windows and commands that plugins add (shown only when a "
            "plugin adds one).",
            "A plugin that fails to start, or reports an error while running, is listed with the error in "
            "Window \u203a Plugins and in Output Health (the Plugins line, and a warning). It never stops the "
            "output: its source shows its last picture, and the rest of the show runs as usual.",
            "Professional plugins (automatic backup takeover, several machines in sync, timeline mode, remote "
            "management) run only with a Professional license; without one they are listed as needing it. "
            "Help \u203a License\u2026 shows this computer's edition and installs a license file.",
        ]),
        ("p", "Writing a plugin: docs/PLUGINS.md in the source code describes the plugin API (version 1.0), "
              "with an example."),
    ]),
    ("Preferences", [
        ("p", "File \u203a Preferences\u2026 (Ctrl+comma) lists its pages on the left: click one, or use the "
              "arrow keys, to see its settings on the right. Save and Apply saves the settings of every page; "
              "Cancel or Esc discards them."),
        ("list", [
            "Editing the live cue: wait for Update Output (recommended) or apply immediately.",
            "Remote control: OSC, the browser remote, MIDI, LTC and DMX (see Remote control).",
            "Audio: where the sound of videos plays, the sound delay and Test Sound (see Sound).",
            "Rendering: Performance Mode (OpenGL; best quality, blend modes, GPU preview), Balanced Mode "
            "(labeled Recommended) or Compatibility Mode (safe mode, CPU only). Advanced Performance Options "
            "(Performance Mode only): asynchronous PBO uploads, VSync (off by default: the steadiest frame timing "
            "measured; turn it on if the output tears), frame lock, multi-threaded decoding.",
            "Frame lock (NVIDIA swap group, Quadro Sync): the output joins NVIDIA's swap group, so its frames "
            "change together with the other displays in the group; with a Quadro Sync card, also with other "
            "computers and with house sync (genlock). It needs an NVIDIA professional GPU (and the sync card "
            "for more than one computer); Output Health's Frame lock line says whether it locked, and warns "
            "when it is on but not available. Other GPUs ignore it.",
            "Find Best Setting For Me (Rendering) runs a short drawing test (Performance Test) in Performance and "
            "in Balanced Mode, each in its own process, and offers the faster one (Compatibility Mode if neither "
            "runs). It measures drawing speed only: effects, blend modes and warp points on the GPU need "
            "Performance Mode whatever it suggests.",
            "Video decoding: GPU Hardware Acceleration, Software decoding (default) or a hardware decoder; the "
            "Health window shows whether hardware decoding really engaged. Compatibility Mode always decodes in "
            "software.",
            "Video decoding \u203a Test with a Video\u2026: decodes a video you choose in software and "
            "with each hardware decoder this computer offers (for example D3D11VA on Windows) and shows the frames "
            "per second of each in the Decoding Test window, marking decoders that were not really used. Use it "
            "picks the fastest; then Save and Apply. A video that decodes below its own frame rate stutters.",
            "Startup: start VisualDeck when you sign in, and run Presentation Mode when it starts that way "
            "(see Starting with the computer).",
        ]),
        ("p", "Save and Apply restarts the output only when a setting on the Rendering or Video decoding page "
              "changed: the output redraws and the live cue starts again, so change those before the show. The "
              "other pages never touch the output or mark the show changed."),
        ("p", "Preferences are saved for this computer (~/.visualdeck/config.json), not in the show."),
    ]),
    ("Keyboard shortcuts", [
        ("p", "Shortcuts are ignored while you type in a text field (except F1)."),
        ("keys", "Show"), ("keys", "Output"), ("keys", "File"), ("keys", "Edit"), ("keys", "Insert"), ("keys", "Help"),
    ]),
    ("Troubleshooting", [
        ("list", [
            "Black output: check Output (above the preview), that the cue has media, and the Health window "
            "(missing media, errors).",
            "Stutter: look at late frames and the decoder rows in Output Health; try Performance Mode, a "
            "hardware decoder, or Make Playback Copy\u2026 (right-click the video in the media list; a 1080p copy of a 4K clip). Very heavy files (for example 4K at a high bit rate) may need converting to a "
            "lighter format beforehand with a tool such as FFmpeg or HandBrake; HAP is the lightest to play in "
            "Performance Mode (see Output Health).",
            "On laptops with two GPUs, the Health window shows which one draws the output.",
            "Logs: Help › Open Log Folder (~/.visualdeck/app.log). Times include the UTC offset.",
            "Help › Soak Test…: before a long show or an installation, let VisualDeck play the open "
            "show by itself (GO every few seconds, each cue with its own transition) for as long as you choose, "
            "and record memory, threads, decoders, GPU textures, frame rate, late frames, errors, sound "
            "underruns, Python objects and garbage collector pauses (and which kinds of objects grew). At the "
            "end it says in plain words whether "
            "anything kept growing or went wrong (memory is compared at the same cue, since cues differ, and only "
            "in runs of 11 minutes or more: before that it is still warming up), and "
            "leaves a CSV and a summary in ~/.visualdeck/soak/. It plays on the output; nothing in the show is "
            "changed or saved. If the show stops after its last cue, the run starts again from the first. "
            "Closing the window does not stop a run; Stop does.",
        ]),
    ]),
    ("Help menu", [
        ("list", [
            "Help \u203a VisualDeck Help (F1): this window. Type in the box above the topics to find a word in "
            "every topic; the topic list shows only the topics that contain it, with the word highlighted. A ? "
            "next to a setting opens the topic about it.",
            "Help \u203a Keyboard Shortcuts: the Keyboard shortcuts topic.",
            "Help \u203a Open Log Folder: the folder with app.log (what VisualDeck did and any errors, with times).",
            "Help \u203a Soak Test\u2026: see Troubleshooting. Help \u203a About VisualDeck: the version and the "
            "license.",
            "Help \u203a License\u2026: this computer's edition (Community, or Professional with the name it "
            "is licensed to) and Install License File\u2026 for a Professional license (see Plugins).",
        ]),
    ]),
    ("About VisualDeck", [
        ("p", f"VisualDeck {version.LABEL} (version {version.VERSION}) is a live-visuals and media-server application, free software under "
              "the Mozilla Public License 2.0 (MPL-2.0): see LICENSE in the installation folder, and "
              "THIRD_PARTY_NOTICES.md for the libraries it includes and their licenses."),
        ("p", "Without a license VisualDeck is the Community edition. The Professional edition is the same "
              "program with a Professional license, which lets the Professional plugins run; Help \u203a "
              "License\u2026 shows which edition this computer has."),
        ("p", "Built with Python, Tk, pygame/SDL, PyOpenGL, PyAV (FFmpeg), NumPy, OpenCV, Pillow and python-osc."),
        ("p", "NDI\u00ae is a registered trademark of Vizrt NDI AB (ndi.video). VisualDeck uses the NDI Runtime "
              "installed on the computer and does not include it."),
    ]),
]


def key_rows(group):
    return [(s.label, s.description) for s in shortcuts.SHORTCUTS if s.group == group
            and not (s.action.startswith("goto_") and s.action != "goto_1")]


def _rows_for(group):
    rows = key_rows(group)
    return [("Ctrl+1 … Ctrl+9", "Go to cue 1–9") if lbl == "Ctrl+1" else (lbl, d) for lbl, d in rows]


def topic_titles():
    return [t for t, _ in TOPICS]


def defs_rows(val):
    """Rows of a ("defs", ...) block: a list of (term, text), or the name of a reference table."""
    if val == "osc":
        import remote_control
        return [(f"{addr}  ({args})", f"{does} Example: {ex}") for addr, args, does, ex in remote_control.OSC_REFERENCE]
    if val == "http":
        import web_remote
        return list(web_remote.HTTP_REFERENCE)
    return list(val)


def topic_text(blocks):
    """All the words of a topic, for Help's search."""
    out = []
    for kind, val in blocks:
        if kind in ("p",):
            out.append(val)
        elif kind == "list":
            out += list(val)
        elif kind == "defs":
            out += [t + " " + d for t, d in defs_rows(val)]
        elif kind == "keys":
            out += [k + " " + d for k, d in _rows_for(val)]
    return " ".join(out)


def to_markdown():
    out = ["# VisualDeck user guide", "",
           "This guide is the same text as Help › VisualDeck Help (F1) in the app.", ""]
    for title, blocks in TOPICS:
        out += [f"## {title}", ""]
        for kind, val in blocks:
            if kind == "p":
                out += [val, ""]
            elif kind == "list":
                out += [f"- {item}" for item in val] + [""]
            elif kind == "keys":
                out += [f"**{val}**", "", "| Key | Does |", "|---|---|"]
                out += [f"| {k} | {d} |" for k, d in _rows_for(val)] + [""]
            elif kind == "defs":
                out += [f"- **{t}**: {d}" for t, d in defs_rows(val)] + [""]
    return "\n".join(out).rstrip() + "\n"


if __name__ == "__main__":
    import sys
    sys.stdout.write(to_markdown())
