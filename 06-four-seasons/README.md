# 06 · Four Seasons

[Scene page](https://sapozhkov.github.io/ascii-lab-public/06-four-seasons/) · [Watch on Instagram](https://www.instagram.com/reel/DgYFPZOov1_/) · [Explore the model](https://sapozhkov.github.io/ascii-lab-public/06-four-seasons/model.html)

A year in a lakeside orchard, drawn in colored characters. In this 42-second loop, the pond freezes and thaws and the same apple tree sheds its leaves and blooms again.

![A summer apple tree, a cottage, and a boat on the pond above a Python listing.](preview.webp)

| File | What it does |
| --- | --- |
| [four_seasons.py](four_seasons.py) | Plays the scene in a terminal and exports PNG or MP4. |
| [runtime/scenes/seasons/](runtime/scenes/seasons/) | Orchard geometry, seasonal timeline, camera, and ASCII rendering. |
| [model.html](model.html) | The orchard plan and seasonal model alongside the clip on a shared 42-second timeline. |
| [requirements.txt](requirements.txt) | Python dependencies. |

## Run the renderer

Run these commands from the `06-four-seasons` directory. Use Python 3.9 or later, a C compiler (`cc`), and FFmpeg with `libx264` for MP4 export. The renderer uses Menlo on macOS and can use DejaVu Sans Mono on Linux.

Tested on macOS with Python 3.9.25, NumPy 2.0.2, OpenCV 4.13.0.92, Pillow 11.3.0, and FFmpeg 9.0.2.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Play in the terminal

```sh
python four_seasons.py terminal
```

Use a terminal with ANSI true color. Playback follows the loop clock and can skip frames if rendering takes longer than a frame.

### Export a PNG frame

```sh
python four_seasons.py png still.png --time 24.5
```

### Render an MP4

```sh
python four_seasons.py mp4 seasons.mp4 --jobs 8
```

The complete loop is 42 seconds. The video export is 1080 × 1920 at 24 frames per second. PNG and MP4 include the scene and a source excerpt labeled for the current season. Set `--jobs 1` to use less memory. The audio for the Instagram reel is added in Instagram.
