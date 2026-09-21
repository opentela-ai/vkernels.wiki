# Wiki animations

Manim (Community Edition) sources for the animated figures embedded in the wiki pages.
Each scene maps to one page and one lesson; every number in a scene is a measured repo number,
same contract as the prose.

| Scene | Wiki page | Lesson |
|---|---|---|
| `Roofline` | [[The-Roofline-Method]] | two roofs, ridge point, 45% real bandwidth roof, peak-based projection = 2.2× optimistic |
| `BankConflicts` | [[LDS-and-Data-Layout]] | stride 1 vs stride 8 vs XOR-swizzle: the cycle count is a layout property |
| `OccupancyVsPipelining` | [[Occupancy-Latency-and-the-Grid]] | narrowing tiles multiplies blocks and fills CUs (1.5–2.7×) |
| `FP8Dialects` | [[Numerics-and-Oracle-Contracts]] | e4m3fn vs e4m3fnuz: same bytes, different numbers; never memcpy fp8 across vendors |

## Rendered artifacts (committed)

- `media/<Scene>.mp4` — 720p30, click-through from the wiki pages.
- `media/<Scene>.png` — last-frame poster used for static embedding.

## Re-rendering

```sh
./render.sh                      # all four scenes at 720p30 + posters
manim -qm scenes.py Roofline     # one scene
manim -qh scenes.py Roofline     # 1080p60 for a talk
```

Requires manim ≥ 0.19 with a working `ffmpeg` on PATH. If you have root, this is just
`pip install manim` plus your distro's `ffmpeg`/pango packages. Without root (conda user
envs, no sudo), the recipe that worked here:

```sh
# micromamba from https://github.com/mamba-org/mamba (pick linux-aarch64 or linux-64)
export MAMBA_ROOT_PREFIX=/tmp/mamba-root
micromamba create -y -n manim -c conda-forge python=3.11 pango cairo pkg-config ffmpeg pycairo glib harfbuzz fribidi fontconfig xorg-libx11 xorg-xproto
export PREFIX=$MAMBA_ROOT_PREFIX/envs/manim
export PATH=$PREFIX/bin:$PATH
export LD_LIBRARY_PATH=$PREFIX/lib:$LD_LIBRARY_PATH
# conda ships cairo headers in a subdir and lacks a few .pc files:
mkdir -p $PREFIX/share/pkgconfig-shim   # zlib.pc + expat.pc shims, see scenes history
export PKG_CONFIG_PATH=$PREFIX/share/pkgconfig-shim:$PREFIX/lib/pkgconfig
export CFLAGS="-I$PREFIX/include -I$PREFIX/include/cairo -I$PREFIX/include/pango-1.0 -I$PREFIX/include/harfbuzz -I$PREFIX/include/fribidi -I$PREFIX/include/glib-2.0 -I$PREFIX/lib/glib-2.0/include"
export CPPFLAGS="$CFLAGS" LDFLAGS="-L$PREFIX/lib" LIBRARY_PATH=$PREFIX/lib
pip install manim
```

## Editing a scene

Keep the discipline of the prose: **every number shown must trace to a measured repo result**
(45% effective bandwidth, 36%-of-roof GEMM, 1.5–2.7× tile-narrowing win, 2.7× branchy-decode
loss, 448/240/0x7F/0x80 format constants). Schematic visuals (CU grid, banks) are labeled as
schematic. If a scene and a wiki page disagree, fix both or fix neither.
