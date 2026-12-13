# 10 · Matrix Corridor

[Watch on Instagram](https://www.instagram.com/reel/Dg0t65YtM8R/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/10-matrix/) · [Explore the model](https://sapozhkov.github.io/ascii-lab-public/10-matrix/model.html)

Three figures and a hotel corridor turn into falling glyphs. The renderer reproduces the procedural corridor segment of the Instagram reel. The 12-second export starts where the reel cuts to the corridor. The reel-only opening portrait and soundtrack are outside this source release.

![Three agents stand in a corridor lit by green streams of glyphs](preview.webp)

| File | What it does |
| --- | --- |
| [matrix.py](matrix.py) | Command-line entry point and the corridor edit. |
| [Scene modules](scenes/matrix/) | Room geometry, motion capture, lighting, and the reveal shader. |
| [Model page](model.html) | Shaded geometry and ASCII output sampled on the same timeline. |

## Run the renderer

Run from this release folder. Use Python 3.9+ with NumPy and Pillow. FFmpeg is needed for MP4 output. Tested on Python 3.9.25, NumPy 2.0.2 and Pillow 11.3.0.

```sh
python3 -m pip install -r requirements.txt
```

The reference render uses the system Menlo and Hiragino Kaku Gothic W5 fonts on macOS. The bundle does not include fonts. On other systems supply a kana font and a monospaced Latin font with `--kana-font` and `--mono-font`. Substitute fonts change the letter shapes.

### Play in the terminal

```sh
python3 matrix.py terminal
```

### Export a PNG frame

```sh
python3 matrix.py png --at 9.50 --output matrix.png
```

### Render an MP4

```sh
python3 matrix.py mp4 --output matrix.mp4
```

The PNG and MP4 are written to this folder. The MP4 is 540 × 960 at 24 fps without an audio stream. The terminal view uses the same illumination and geometry with a character palette suited to the terminal grid. For a short MP4 sample add `--start 9.50 --duration 0.50`. The cover frame is at 9.50 s.

## Attribution

Original source code uses the [MIT License](../LICENSE). The preview images use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), credit ASCII Lab.

The adapted MakeHuman base mesh uses [CC0 1.0](scenes/matrix/MAKEHUMAN-LICENSE.md).

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. The marker recording retains the [CMU database terms](https://mocap.cs.cmu.edu/) and [redistribution conditions](https://mocap.cs.cmu.edu/faqs.php), including the restriction on reselling the motion data itself or converted copies.
