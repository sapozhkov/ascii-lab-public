# 20 · Your Window

[Watch on Instagram](https://www.instagram.com/reel/DhlPDvVgxlS/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/20-your-window/)

One window stays lit. Its neighbours light up in a chain that spells out 2027.

![Golden apartment windows spelling 2027 against a snowy blue courtyard](preview.webp)

| File | What it does |
| --- | --- |
| [render.py](render.py) | Renders the 9.5-second New Year scene in a terminal, PNG or silent MP4. |
| [launch.py](launch.py) | Connects the scene to the command line and the terminal player. |
| [scenes/_shared/terminal_player.py](scenes/_shared/terminal_player.py) | Fits the colour grid to an ANSI terminal. |
| [scenes/_shared/channel.py](scenes/_shared/channel.py) | Supplies the name in the header. |
| [scenes/your_window/snow.py](scenes/your_window/snow.py) | Times the window relay and advances the snow with wind, drag and gravity. |
| [scenes/your_window/window.py](scenes/your_window/window.py) | Prints the windows, lantern, lettering and drifting snow. |

## Run the renderer

Tested on macOS with Python 3.9.25, NumPy 2.0.2, Pillow 11.3.0 and opencv-python-headless 4.13.0.92. The renderer reads the system Menlo font. MP4 export uses FFmpeg with libx264 (tested with FFmpeg 9.0.2). All scenery is drawn in code.

Each frame, `light_step` closes part of the gap between the current brightness and the switch setting. A window takes about 65 ms to cover the first 63% of that gap. The bottom-right window stays on through the entire loop.

From the repository root, run these commands.

```sh
cd 20-your-window
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Play in the terminal

```sh
python render.py --terminal
```

### Export a PNG frame

```sh
python render.py --png frame.png --time 6.333
```

### Render an MP4

```sh
python render.py --mp4 scene.mp4
```

For a quick check, export just the moment the windows start going dark.

```sh
python render.py --mp4 fade.mp4 --time 7 --duration 2
```

The examples write `frame.png`, `scene.mp4` and `fade.mp4` inside `20-your-window/`. Choose a fresh filename for each video export.

The 9.5-second cut has 285 frames at 30 fps. PNG and MP4 are 1080 × 1920. Use a true-colour terminal with at least 109 columns and 82 rows for the full facade. Smaller terminals show a reduced grid at the same playback speed. Individual snow stamps and the source panel appear in the image and video exports.

Original ASCII Lab code and visuals. The public renderer exports silent video.
