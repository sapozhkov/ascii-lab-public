# 09 · Whale Breach

[Watch on Instagram](https://www.instagram.com/reel/DgsRoYuuG1D/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/09-whale/) · [Explore the model](https://sapozhkov.github.io/ascii-lab-public/09-whale/model.html)

A humpback whale breaches, rolls, and throws a fan of white water as it lands. Its tail briefly rises through the foam. The interactive model pairs the ASCII clip with the underlying simulation and sampled motion.

![An ASCII humpback whale rolling above the sea](preview.webp)

| File | What it does |
| --- | --- |
| [whale.py](whale.py) | Plays the scene in a terminal and exports PNG or MP4. |
| [whale_scene/model.py](whale_scene/model.py) | Simulates the whale's body, fins, and tail. |
| [whale_scene/water.py](whale_scene/water.py) | Simulates waves, foam, and spray. The scene page shows the [free-flight step for spray droplets](whale_scene/water.py#L1781-L1786). |
| [whale_scene/camera.json](whale_scene/camera.json) | Stores the fitted camera trajectory and playback clock. |
| [whale_scene/sequence.py](whale_scene/sequence.py) | Advances the simulation, water, and camera on the same timeline. |
| [whale_scene/render.py](whale_scene/render.py) | Fits colored ASCII glyphs to the whale and the water. |

## Run the renderer

From the `09-whale` directory, use Python 3.9–3.12 to create a virtual environment and install the dependencies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Use a C compiler available as `cc` and either Menlo or DejaVu Sans Mono (Regular and Bold). MP4 export requires FFmpeg with `libx264` and AAC encoding on your PATH. The three modes run offline with the installed dependencies and bundled camera and sound files.

### Play in the terminal

```sh
python3 whale.py terminal
```

The scene prepares its frames and plays at 12 frames per second in an ANSI true-color terminal. Its grid fits the terminal window.

### Export a PNG frame

```sh
python3 whale.py frame --at 4.08 --output whale-frame.png
```

This writes `whale-frame.png` in the current directory. The timestamp selects the nearest frame in the 13-second cut.

### Render an MP4

```sh
python3 whale.py render --output whale.mp4
```

This writes `whale.mp4` in the current directory. The rendered scene runs for 13 seconds at 24 frames per second, with a 1080 × 1920 canvas and a stereo impact sound. The PNG and MP4 include the source-code panel. The 24.875-second making-of edit uses this scene for its final replay. It adds narration, a wireframe walkthrough and reference inserts.

Renders were checked on macOS with Python 3.9.25, NumPy 2.0.2, OpenCV 4.13.0.92, Pillow 11.3.0, FFmpeg 9.0.2, and Menlo. Other fonts and toolchain versions can change the exported pixels or file bytes.

## Credits

Charlie Pingree filmed the reference used to study the movement and fit the camera. [Original breach footage](https://www.instagram.com/reel/DexbUPmJLfu/)

The making-of compares the model with two additional references. Sébastien Vincon filmed the underwater swimming clip. Ed Lyman / NOAA photographed the humpback under NOAA Permit #14682. The making-of uses trimmed and cropped footage and a cropped photo. [Swimming clip on Pexels](https://www.pexels.com/video/big-animal-swimming-underwater-10377082/) · [NOAA photo on Flickr](https://www.flickr.com/photos/onms/49530678743/) · [Photo license, CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)

The impact sound adapts blaukreuz's [`130723_Brela_HarborJump_F_4824.wav`](https://freesound.org/people/blaukreuz/sounds/195877/), released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
