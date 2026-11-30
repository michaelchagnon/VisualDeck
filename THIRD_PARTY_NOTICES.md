# Third-party software in VisualDeck builds

This lists what the Windows build (`tools/windows/build_windows.ps1`, PyInstaller) and its installer bundle besides VisualDeck's own code, with each component's license. It is not legal advice.

**Source of each license.** *Metadata* means the package's own metadata in the Windows build environment (read 2026-11-15). *File* means a license file or library file found in that environment. *Recalled* means not checked against the component's own license file. *Checked 2026-11-30* means read on that day from the license file in the 1.1.0 build environment or from the source named in the row.

**License texts.** From 1.1.0 the installer's `licenses\third-party` folder holds the license files these components ship with (NumPy's includes those of OpenBLAS, LAPACK and the GCC runtime library it bundles), so they go with every copy.

## Python packages

| Component | Version | License | Source |
|---|---|---|---|
| Python (runtime, `python312.dll` and standard library) | 3.12.10 | Python Software Foundation License Version 2 | Checked 2026-11-30: docs.python.org/3.12/license.html |
| PyAV (`av`) | 15.0.0 | BSD-3-Clause | Metadata |
| FFmpeg libraries (`av.libs`), an LGPL build in place of the wheel's own | 7.1.5 | LGPL-3.0-or-later; see *FFmpeg* below | File |
| NumPy | 2.1.2 | BSD-3-Clause; bundles OpenBLAS (BSD-3-Clause) with LAPACK (BSD-3-Clause-Attribution) and the GCC runtime library (GPL-3.0 with the GCC Runtime Library Exception) | Checked 2026-11-30: NumPy's `LICENSE.txt` |
| opencv-python (`cv2`) | 4.12.0.88 | Apache-2.0; its bundled FFmpeg (`opencv_videoio_ffmpeg4120_64.dll`) is LGPL-2.1 | Metadata; `cv2/LICENSE-3RD-PARTY.txt` |
| pygame | 2.6.1 | LGPL-2.1 | Metadata ("LGPL") |
| SDL2, SDL2_image, SDL2_mixer, SDL2_ttf (in pygame) | 2.28.4 (SDL) | zlib | SDL: checked 2026-11-30 (libsdl.org/license.php: "SDL 2.0 and newer are available under the zlib license"); SDL_image, SDL_mixer and SDL_ttf recalled |
| FreeType, libjpeg, libpng, libtiff, libwebp, libmodplug, libogg, Opus, opusfile, PortMidi, zlib (in pygame) | | FreeType License, IJG, libpng, libtiff, BSD-3-Clause, public domain, BSD-3-Clause, BSD-3-Clause, BSD-3-Clause, MIT-style, zlib | Files present; licenses recalled |
| Pillow | 11.3.0 | MIT-CMU | Metadata |
| PyOpenGL, PyOpenGL-accelerate | 3.1.9 | BSD | Metadata |
| python-osc | 1.9.3 | Unlicense (public domain) | Metadata |
| python-rtmidi (includes RtMidi) | 1.5.8 | MIT; RtMidi under a modified MIT license | Checked 2026-11-30: python-rtmidi's `LICENSE.md` |
| screeninfo | 0.8.1 | MIT | Metadata |
| watchdog | 6.0.0 | Apache-2.0 | Metadata |
| pywin32 | 306 | PSF | Metadata |
| SpoutGL (Python bindings for Spout, from 1.1; includes Spout 2 as `Spout.dll`) | 0.1.2 | SpoutGL: BSD-3-Clause; Spout 2: BSD-2-Clause | Checked 2026-11-30: SpoutGL's `LICENSE` (Copyright 2021 Google LLC); Spout 2's `LICENSE` on GitHub (leadedge/Spout2, Copyright 2020-2024 Lynn Jarvis) |
| cramjam (Snappy for HAP frames; Rust crates built in) | 2.14.0 | MIT; the built-in crates (snap, brotli, bzip2, lz4, xz, zstd and their helpers) are under MIT, Apache-2.0, BSD-3-Clause, Zlib or Unicode-3.0, several as a choice | Metadata; the wheel's SBOM (`sboms/cramjam-python.cyclonedx.json`), read 2026-11-28 |
| PyInstaller bootloader | 6.11.1 | GPL-2.0-or-later with the Bootloader Exception (allows any program to ship it) | Checked 2026-11-30: PyInstaller's `COPYING.txt` |
| OpenSSL 3 (`libcrypto-3.dll`, `libssl-3.dll`, part of Python) | 3.x | Apache-2.0 | Checked 2026-11-30: docs.python.org/3.12/license.html ("For the OpenSSL 3.0 release, and later releases derived from that, the Apache License v2 applies") |
| libffi (`libffi-8.dll`, part of Python) | | MIT | Checked 2026-11-30: docs.python.org/3.12/license.html |
| Tcl/Tk (`tcl86t.dll`, `tk86t.dll`, part of Python) | 8.6 | Tcl/Tk License (BSD-style) | Checked 2026-11-30: `_tk_data\license.terms` in the build |
| Microsoft Visual C++ runtime (`MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`) | | Microsoft Software License Terms (Visual Studio, "Distributable Code") | Checked 2026-11-30: learn.microsoft.com, Redistributing Visual C++ files: distribution "is limited to licensed Visual Studio users and is subject to Microsoft Software License Terms". The copies come with Python's Windows distribution; whether the project's own Visual Studio license covers shipping them is for a lawyer to confirm |

Development tools (pytest, pluggy, iniconfig, colorama, packaging, Pygments, pip) are in the environment but are not imported by VisualDeck, so the build does not include them.

## FFmpeg

`python src/ffmpeg_license.py` reports what the installed FFmpeg is; the build's self-test prints it too (check `ffmpeg`), and the build stops unless it is LGPL.

**What the build ships (since 2026-11-16):** the LGPL Windows build of FFmpeg 7.1.5 by the FFmpeg-Builds project (`ffmpeg-n7.1.5-12-g1fdbca85aa-win64-lgpl-shared-7.1.zip`, release `autobuild-2026-07-31-14-10`, SHA-256 `0f376f96…c5d0`), as seven DLLs in `_internal\av.libs`. It is configured without `--enable-gpl` and with `--disable-libx264 --disable-libx265` (configure line read from its `avcodec-61.dll`), and reports itself as "LGPL version 3 or later". `tools/windows/lgpl_ffmpeg.py` puts it in place of the FFmpeg that the PyAV wheel bundles. The installation folder's `licenses\` holds its license (`FFmpeg-LICENSE.txt`, the LGPL version 3), the GPL version 3 that the LGPL version 3 builds on (`GPL-3.0.txt`), and where its source is (`FFmpeg-SOURCE.txt`). The libraries are separate DLLs that a user can replace with another build of the same versions, as the LGPL requires.

Libraries built into those DLLs, from the configure line (licenses recalled, to confirm): dav1d, libaom, OpenH264, openjpeg, libvpx, libwebp, libjxl, rav1e, kvazaar, uavs3d, Theora, Vorbis and Opus (BSD-style); SVT-AV1 and VVenC (BSD-3-Clause-Clear); LAME, TwoLAME, libsoxr, libbluray, libssh, libgme, OpenAL Soft, libplacebo, FriBidi, aribb24, zvbi and GMP (LGPL); libass, LV2 (ISC); HarfBuzz, AMF headers, nv-codec-headers, oneVPL, libaribcaption (MIT); FreeType (FreeType License); SDL2 (zlib); SRT and ZeroMQ (MPL-2.0); opencore-amr (Apache-2.0); libvmaf (BSD-2-Clause-Patent); libxml2 (MIT); snappy (BSD-3-Clause); zimg (WTFPL); xz (public domain/0BSD); zlib (zlib). TLS goes through Windows (Schannel), not OpenSSL.

**What the PyAV wheel bundles otherwise** (not shipped by the build any more): FFmpeg 7.1.1 with libx264 and libx265 (GPL-2.0-or-later), OpenSSL 1.1.1's `libcrypto`, and the MinGW runtime (checked in the Windows and Linux wheels). The development environment still uses it: the automated tests make their clips with x264. That copy is not distributed.

H.264, HEVC and some other formats are patent-licensed whichever FFmpeg is used; whether the official installer needs a patent license is a question for a lawyer.

## Media and assets

The built-in effects (`src/effects/*.fs`), the icon and the test patterns are VisualDeck's own. The test media used by the automated tests is generated by the tests themselves and is not shipped.

## Used, not included

- **NDI®** (plugin `plugins/ndi`, from 1.1): VisualDeck loads the NDI Runtime that NDI Tools or the NDI Runtime installer put on the computer; it ships no NDI file. The plugin's structures follow the NDI SDK documentation (docs.ndi.video). NDI® is a registered trademark of Vizrt NDI AB; ndi.video.
