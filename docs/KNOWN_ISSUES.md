# Known issues and limitations (VisualDeck 1.1)

## Not yet tested with real equipment

- **Show-control hardware.** OSC, MIDI (notes, Program Change, MIDI Show Control, MIDI timecode), SMPTE LTC and Art-Net/sACN were tested with simulated input only: messages built to each standard and sent on the same computer. Please report anything that a real console, desk or MIDI device does differently.
- **Projectors.** Corner pin, mesh warp, edge blending and spans were checked on monitors and a second display output, not yet on real projectors. Check edge blends on your own screen and adjust the blend gamma if the overlap looks brighter.
- **New in 1.1, tested without the real equipment.** These work in tests with stand-ins written to each product's published interface, but have not yet met the real thing. Please report what you find.
  - **NDI**: tested with a stand-in for the NDI Runtime, not with real NDI sources or receivers.
  - **Spout**: tested with a stand-in for SpoutGL, not with other Spout programs.
  - **Blackmagic DeckLink**: tested with stand-ins for the card's driver objects, not with a DeckLink or UltraStudio card.
  - **Frame lock**: tested with stand-ins; no NVIDIA professional GPU or Quadro Sync card was available.
  - **PJLink**: tested with a PJLink emulator, not with a projector.
  - **MIDI clock, Ableton Link and MIDI pad controllers**: tested with stand-ins. The APC mini light settings come from a description of the controller.
  - **Backup machine**: tested with two copies of VisualDeck on one computer, not across a network between two computers.
  - **Start with the computer** was tested on Linux; on Windows it adds the usual per-user startup entry, which has not yet been tried through a sign-out and sign-in.
- **Hardware decoding** (Preferences › GPU Hardware Acceleration) is off by default. On the integrated GPU it was tried on, D3D11VA was slower than software decoding.

## Render modes and performance

- **Shader effects and blend modes** (Add, Multiply, Screen) need **Performance Mode**. Balanced and Compatibility Mode draw those layers without them, and Output Health says so.
- **VSync is off by default.** If the output tears on your projector or LED wall, turn on Preferences › Rendering › Enable VSync and check Output Health: on the PC it was tested on (a 144 Hz laptop panel), VSync made about 3 % of frames late instead of under 0.5 %.
- **4K video with an effect** on an integrated GPU runs at about 1 % late frames. For heavy clips, use **Make Playback Copy** at 1920 × 1080; the copy with an effect stayed under 1 %.
- **Balanced Mode** with a 4K video at full size, or with a corner pin, may not hold 60 frames a second. The output then steps down to 45 or 30 automatically. Performance Mode is the fastest.
- Color correction and masks in Balanced and Compatibility Mode run on the CPU for every video frame (a few milliseconds per 1080p frame).
- **The Noise generator** at 1920 × 1080 in Performance Mode made about 0.7 % of the output's frames late on the integrated GPU it was tested on, about the same as a 4K video. A smaller noise generator costs less.
- **Wipe, Push, Iris and Image Wipe** in Balanced and Compatibility Mode may run below 60 frames a second during the transition at 1080p. Performance Mode draws them on the graphics card.
- **Memory** can rise once by about 90 MB a few hours into a long run, then stays level. In the 72-hour test the overall growth was 0.1 MB an hour.

## Sound

- Sound is lined up with the picture when a cue starts and at every loop. There is no continuous shared clock.
- At playback speeds other than 1×, the video plays without sound.
- Sound from live sources plays as it arrives, about 60–250 ms behind the picture. The sound delay setting doesn't apply to it.
- Plugging in an HDMI display can change Windows' default sound device. Check **Preferences › Audio** after connecting displays.

## Cues and editing

- Only the next and previous cues are preloaded, plus cues marked **Keep Ready**. Jumping to any other cue starts its videos from cold, which takes up to about 350 ms without a black frame.
- **Relink** searches by file name. A renamed file has to be located by hand.
- Undo doesn't cover output settings (displays, corner pins, meshes, edge blends) or the show-wide transition and Presentation Mode settings.
- Turning a test pattern off restarts the videos of the cue it covered.
- Grid thumbnails don't show warp points.
- The control window needs about 700 pixels of height; on shorter windows some settings below GO are cut off.

## Outputs

- Corner-pinned edges aren't anti-aliased, so a strongly angled edge shows small steps.
- The schedule uses the computer's clock while VisualDeck is open. It doesn't wake a sleeping computer or start VisualDeck.

## Security

- OSC and the browser remote have **no password**. They listen only on this computer unless you allow network access. Allow it only on a show network you trust.
- A show file connects to its live-source addresses (cameras, streams) when their cue is live or next. Check shows you receive from others before opening them on a networked show computer.

## Not included in 1.1

- Syphon (macOS); 3D projection mapping; a timeline mode.
- macOS and Linux releases. The source runs on Linux, and a Linux build can be made from it; macOS needs more work (the output window has to move to its own process).
