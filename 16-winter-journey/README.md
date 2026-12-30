# 16 · Winter Journey

[Watch on Instagram](https://www.instagram.com/reel/DhX8X46hVv3/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/16-winter-journey/)

From the viaduct to the station, one steam train pulls seven coaches. The camera swings from the wheels to the headlamp in a single shot.

![A red steam engine rounds a snowy bend at night, its headlamp glowing above the rails](preview.webp)

| File | What it does |
| --- | --- |
| [render.py](render.py) | Renders the full 25-second cut in a terminal, PNG or silent MP4. |
| [launch.py](launch.py) | Compiles the train and arrival engines and prepares the generated textures. |
| [shots.py](shots.py) | Selects the cameras. [arrival](shots.py#L21-L26) uses the braking distance in metres to ease the camera back at the station. |
| [scenes/winter_journey/arc/moving.h](scenes/winter_journey/arc/moving.h) | Moves the camera along the side of the bridge and out to the snowbank. |
| [scenes/winter_journey/src/proof.py](scenes/winter_journey/src/proof.py) | Builds the character grid from local light and colour. |
| [scenes/winter_journey/src/train.cpp](scenes/winter_journey/src/train.cpp) | Places the engine and seven coaches on the curved track and renders the train. |
| [scenes/winter_journey/src/express.py](scenes/winter_journey/src/express.py) | Simulates chunks of packed snow and adjusts exposure as the windows pass. |
| [scenes/winter_journey/station/arrival.cpp](scenes/winter_journey/station/arrival.cpp) | Brakes the train from 14 to 4 km/h over five seconds. |
| [assets/](assets/) | Six generated image plates, stored as lossless WebP. |

## Run the renderer

Tested on macOS with Python 3.9.25, Apple Clang (C++17), `patch`, Menlo and FFmpeg with libx264. Install the Xcode Command Line Tools and FFmpeg first. See [requirements.txt](requirements.txt) for the tested Python package versions. The launcher builds the C++ engines in a temporary directory and verifies the camera path.

From the repository root:

```sh
cd 16-winter-journey
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Play in the terminal

```sh
python render.py --terminal
```

Each run compiles the renderer before playback. Use a true-colour terminal. Playback skips late frames to stay on time.

### Export a PNG frame

```sh
python render.py --png frame.png --time 11.9583333333
```

### Render an MP4

```sh
python render.py --mp4 scene.mp4
```

The 25-second cut has 600 frames at 24 fps. PNG and MP4 are 1080 × 1920, including the on-screen source panel. The terminal prints just the coloured scene grid. The full video takes longer than real time to render. For a six-frame test, use a new output path.

```sh
python render.py --mp4 sample.mp4 --time 11.9583333333 --duration 0.25
```

This ASCII Lab scene uses original procedural models and generated image plates. It was inspired by the Hogwarts Express. The renderer exports silent video. Fonts and audio are outside this package.
