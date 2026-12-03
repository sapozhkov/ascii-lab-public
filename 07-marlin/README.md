# 07 · Marlin and Sardines

[Scene page](https://sapozhkov.github.io/ascii-lab-public/07-marlin/) · [Explore the model](https://sapozhkov.github.io/ascii-lab-public/07-marlin/model.html) · [Watch on Instagram](https://www.instagram.com/reel/DgfZ-_EOYVn/)

A marlin splits a school of sardines rendered in ASCII. One flutters at the tip of its bill before the marlin turns, catches it, and swims into deep water.

![A blue ASCII marlin with a sardine at the tip of its bill, beneath sunlight and a silver school](preview.webp)

| File | What it does |
| --- | --- |
| [marlin.py](marlin.py) | Plays the scene in a terminal and exports PNG or MP4. |
| [marlin_scene/model.py](marlin_scene/model.py) | Advances the fish and the school. |
| [marlin_scene/reconstruct.py](marlin_scene/reconstruct.py) | Rebuilds the poses and camera from the bundled measurements. |
| [marlin_scene/body.py](marlin_scene/body.py) | Builds the articulated marlin, fins, and jaw. |
| [marlin_scene/spine.py](marlin_scene/spine.py) | Carries a travelling bend from the body to the tail. |
| [marlin_scene/prey_flutter.py](marlin_scene/prey_flutter.py) | Bends the sardine around its contact with the bill. |
| [marlin_scene/departure.py](marlin_scene/departure.py) | Continues the marlin motion and camera drift after the catch. |
| [marlin_scene/surface.py](marlin_scene/surface.py) | Describes the waves on the underside of the sea. |
| [marlin_scene/print_view.py](marlin_scene/print_view.py) | Refracts sunlight, shades both fish species, and fits ASCII glyphs to their silhouettes. |
| [marlin_scene/tracking/](marlin_scene/tracking/) | Measurements of the marlin and sardines in the reference footage. |
| [marlin_scene/VGA-FONT-NOTICE.txt](marlin_scene/VGA-FONT-NOTICE.txt) | Attribution for the bundled SeaBIOS VGA glyphs. |

## Run the renderer

From the `07-marlin` directory, set up a virtual environment. These commands were checked with Python 3.9.25.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Use a terminal with ANSI true-color support for playback. MP4 export requires FFmpeg with `libx264` on your PATH. With the dependencies installed, the three commands run offline. The scene glyphs and measurements are included.

### Play in the terminal

```sh
python3 marlin.py play
```

Playback prepares the frames first, then shows the scene at 12 frames per second in a grid that fits the terminal.

### Export a PNG frame

```sh
python3 marlin.py frame --at 6.5 --output marlin-frame.png
```

### Render an MP4

```sh
python3 marlin.py render --output marlin.mp4
```

The PNG and MP4 use a 720 × 1280 raster and an English code panel. The MP4 is silent and runs for 9.75 seconds at 24 frames per second. The panel uses Menlo when available and falls back to an installed or bundled font. Different fonts or encoder versions can change the exported pixels or file bytes.

Each command rebuilds the model from the measurements. Allow time for this step before playback or export.

The motion study uses [underwater footage from Magdalena Bay](https://www.instagram.com/reel/Df2uhOCoJ7y/) as a visual reference. The model page lists the [scientific references](https://sapozhkov.github.io/ascii-lab-public/07-marlin/model.html#scientific-references).
