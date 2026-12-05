# 08 · Basalt Arch

[Scene page](https://sapozhkov.github.io/ascii-lab-public/08-basalt-arch/) · [Explore the model](https://sapozhkov.github.io/ascii-lab-public/08-basalt-arch/model.html) · [Watch on Instagram](https://www.instagram.com/p/DglGclsOgLl/)

An amber bathyscaphe descends under a basalt arch, sweeping its lamps across a dark cavern rendered in ASCII.

![An amber ASCII bathyscaphe lights blue basalt ribs in an underwater cavern](preview.webp)

| File | What it does |
| --- | --- |
| [bathyscaphe.py](bathyscaphe.py) | Plays the scene in a terminal and exports PNG or MP4. |
| [basalt_scene/render.py](basalt_scene/render.py) | Advances the bathyscaphe and camera, traces the lamp rays, and renders the scene as colored glyphs. |
| [basalt_scene/burrow.py](basalt_scene/burrow.py) | Models the crevice and blends its surfaces with the basalt. |
| [basalt_scene/eel_motion.py](basalt_scene/eel_motion.py) | Drives the moray along the crevice and carries a bend through its body. |
| [basalt_scene/silt.py](basalt_scene/silt.py) | Projects the early rockfall and drifting particles through the release camera. |
| [basalt_scene/cavern_eye.py](basalt_scene/cavern_eye.py) | Models the opening in the rock, the horizontal pupil, and the shift in gaze. |
| [basalt_scene/composition.py](basalt_scene/composition.py) | Places the code panel and applies the final fade. |

## Run the renderer

From the `08-basalt-arch` directory, set up a virtual environment. The renderer was checked with Python 3.9.25, NumPy 2.0.2, Pillow 11.3.0, and FFmpeg with `libx264`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Use an ANSI true-color terminal for playback. Put FFmpeg with `libx264` on your PATH for MP4 export. The renderer uses Menlo when available, then searches for an installed monospace font. Set `ASCII_MONO_FONT` to a font file to choose one.

### Play in the terminal

```sh
python3 bathyscaphe.py play
```

Playback shows the scene grid and fade. Both image exports include the separate silt layer, status line, and source code panel.

### Export a PNG frame

```sh
python3 bathyscaphe.py frame --at 2.5 --output basalt-arch-frame.png
```

### Render an MP4

```sh
python3 bathyscaphe.py render --output basalt-arch.mp4
```

The 20-second export is silent H.264 at 720 × 1280 and 24 frames per second. Python generates each frame from the model. Font and encoder versions can affect the exported pixels. The browser model plays the scene area from the release master on the same timeline.

The [model page](model.html#scientific-references) lists the references for underwater light, eel motion, and pupil shape.
