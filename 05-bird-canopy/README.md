# 05 · Bird in the Canopy

[Watch on Instagram](https://www.instagram.com/p/DgSvRL2IqWI/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/05-bird-canopy/) · [Explore the model](model.html)

A bird glides through a forest canopy and crosses the sun. Its wing throws a shadow through the mist, and slender gaps between the crowns let light through.

![An ASCII bird crosses a bright forest opening, above a listing of the light tracer](preview.webp)

| File | What it does |
| --- | --- |
| [render.py](render.py) | Render the ASCII frame, wing shadow, and code panels. |
| [flight.py](flight.py) | Gliding dynamics, bird geometry, and camera orbit. |
| [forest.py](forest.py) | Static trees, crown spacing, and light apertures. |
| [light.cpp](light.cpp) | C++17 ray tracer for surfaces, mist, and directional shadows. |

## Run the renderer

> **Heads-up.** This renderer is unoptimized and CPU-intensive. Running it locally? Good luck to your CPU.

Tested on macOS with Python 3.9. Use a C++17 compiler as `c++` and FFmpeg with libx264 for video. Install the Python dependencies with `python3 -m pip install -r requirements.txt`. Run commands from this directory. The raster output uses Menlo on macOS or DejaVu Sans Mono when available. Pass `--font /path/to/mono.ttf` to select a font.

### Play in the terminal

```sh
python3 render.py --terminal
```

### Export a PNG frame

```sh
python3 render.py --png 1.75
```

### Render an MP4

```sh
python3 render.py --mp4
```

The PNG and video are saved as `bird-canopy.png` and `bird-canopy.mp4` unless you pass `--output`. The PNG and MP4 include the upper readout and code panel. The panel uses line numbers from this package. The terminal plays the forest scene in an ANSI true-color terminal.

Made for [ASCII Lab](https://www.instagram.com/ascii.lab/). See the [scientific reference](model.html#scientific-references) for the canopy geometry.
