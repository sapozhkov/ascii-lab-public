# 15 · Castle Lake

[Watch on Instagram](https://www.instagram.com/reel/DhVebo7hh1v/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/15-castle-lake/)

Six lanterns cross the lake. A wave rocks the nearest boat and sends a ripple through the blue light. Watch the dock as the castle comes into view.

![Six boats approaching a castle under a blue moonlit sky](preview.webp)

| File | What it does |
| --- | --- |
| [render.py](render.py) | Prints the saved cells, lights the strokes and exports the crossing. |
| [crossing_motion.py](crossing_motion.py) | Integrates six hulls at 120 Hz, including the six seconds of roll warm-up. |
| [panel.py](panel.py) | Prints the opening code and the live roll angle. |
| [lake.xz](lake.xz) | Holds 276 grids of ASCII characters and paired ink and background colours. |

## Run the renderer

Run all commands from `15-castle-lake/`. Tested on macOS with Python 3.9.25, NumPy 2.0.2, Pillow 11.3.0, opencv-python-headless 4.13.0.92 and FFmpeg 9.0.2 with libx264 on PATH. Python needs its lzma module.

```sh
python3 -m pip install -r requirements.txt
```

For image output, the original uses the system Menlo collection at `/System/Library/Fonts/Menlo.ttc`. On other systems set `LAKE_FONT` to a local monospace TTF, for example `export LAKE_FONT=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf`. The letter shapes and spacing will differ. The terminal only needs true colour and a dark background.

### Play in the terminal

```sh
python3 render.py --terminal
```

### Export a PNG frame

```sh
python3 render.py --png lake.png --time 6.25
```

### Render an MP4

```sh
python3 render.py --mp4 lake.mp4
```

The terminal plays once, fitting the brightest letters to the available rows. It omits the source overlay. The PNG is a full 1080 × 1920 frame in the working directory. Choose any time from 0 up to 11.5 s, excluding the endpoint. The silent MP4 in the same directory defaults to 540 × 960 at 24 fps. Add `--width 1080` for full size. FFmpeg leaves an existing file untouched.

## Inside the print

This is the full 0.00–11.50 s crossing, including the owl launch at 7.25 s. The printable input comes from the lighting pass before rasterization of letters. The first 1536 decompressed bytes contain 256 pairs of RGB colours in square-root encoding. Two 276 × 160 × 135 byte arrays follow in frame order, first ASCII codes and then palette indices. One palette covers the whole sequence. Colours and video compression introduce small differences from the master.

The renderer rebuilds the type, soft highlight limit and shadow exposure. Run `python3 crossing_motion.py` for a CSV of the first hull’s angle by frame. The opening readout uses this calculation. The underlying views are fixed. Changing the solver changes the readout, while camera, geometry and lighting remain baked into the cells.

No scene GLBs, texture plates, font files, film frames, recordings or Instagram audio are needed. The original 3D engine and camera editor are outside this release.

## Scene credits

ASCII Lab built the shore and tower procedurally. The original passengers use three CC0 figures from Innerscene based on MakeHuman assets: [Owen](https://www.innerscene.com/tools/library/3d-parts/seated-leaning-forward-3d-person-seated-54eefd12), [Sage](https://www.innerscene.com/tools/library/3d-parts/seated-holding-a-cup-3d-person-seated-0d6b7ac6) and [Nora](https://www.innerscene.com/tools/library/3d-parts/seated-conversation-3d-person-seated-c5931842). The lake crossing in *Harry Potter and the Philosopher’s Stone* inspired the composition.
