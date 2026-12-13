# 11 · Heart Matrix

[Watch on Instagram](https://www.instagram.com/reel/Dg4_vF0Nqoc/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/11-heart-matrix/)

A heart fills with falling code. The first L falls back in. On the second try, seven bursts of gold turn into letters in midair.

![A green ASCII heart with a gold rim next to the words LOVE YOU in falling green code](preview.webp)

| File | What it does |
| --- | --- |
| [render.py](render.py) | Plays the terminal animation and exports frames and movies. |
| [sparks.py](sparks.py) | Pulls the sparks into letter shapes in flight. |
| [story.py](story.py) | Times the two attempts and the splash when the first L falls. |
| [jet.py](jet.py#L53-L58) | Tracks the liquid level and pressure and calculates each arc. The scene page shows how `release` sets the initial velocity. |
| [spark_type.py](spark_type.py) | Matches characters to the outlines and shading of the letters. |
| [material.py](material.py) | Draws edges, highlights and the heart outline. |
| [stage.py](stage.py) | Draws the rain, colored grid and editor. |
| [requirements.txt](requirements.txt) | Lists the Python packages used for the render. |

## Run the renderer

Use macOS with Menlo and Georgia Bold installed. The scripts read `/System/Library/Fonts/Menlo.ttc` and `/System/Library/Fonts/Supplemental/Georgia Bold.ttf`. The MP4 export also needs FFmpeg with libx264 on your PATH. The reference environment uses Python 3.9.25, NumPy 2.0.2, OpenCV 4.13.0 and Pillow 11.3.0 with FFmpeg 9.0.2.

From the repository root, run these commands in one shell.

```sh
cd 11-heart-matrix
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

### Play in the terminal

```sh
python3 render.py --terminal
```

Use a truecolor terminal at least 90 columns wide and 67 rows high for the full grid. Smaller windows show a reduced grid. The terminal simplifies the editor and lighting.

### Export a PNG frame

```sh
python3 render.py --png heart.png --time 13.5
```

### Render an MP4

```sh
python3 render.py --mp4 heart.mp4
```

Both files appear in `11-heart-matrix/` at 1080 × 1920. The full movie runs for 16.1 seconds at 30 fps. Add `--time 9.3 --duration 3.8` to the terminal or MP4 command to isolate the second attempt.

The public renderer exports silent video. The Reel uses a separate string score and two synthesized notes. Fonts and audio are not included.
