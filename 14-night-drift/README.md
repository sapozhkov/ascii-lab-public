# 14 · Night Drift

[Watch on Instagram](https://www.instagram.com/reel/DhS5k7AB7M9/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/14-night-drift/) · [Photos](#photos)

A yellow RX-7 slides through a wet bend. As the camera swings behind it, two red lines of punctuation trace the path of the tail lights.

![A yellow ASCII Mazda RX-7 sliding through a wet bend, with twin red trails behind it and steering code below.](preview.webp)

## Photos

<p>
  <a href="photos/drift.jpg"><img src="photos/drift.webp" width="18%" alt="Two red trails curve across wet asphalt behind a yellow RX-7."></a>
  <a href="photos/wheel.jpg"><img src="photos/wheel.webp" width="18%" alt="Gold and white characters pick out the spokes of a wheel beneath a yellow fender."></a>
  <a href="photos/brake-lights.jpg"><img src="photos/brake-lights.webp" width="18%" alt="Four red brake lights reflect in the road behind the car."></a>
  <a href="photos/streetlight.jpg"><img src="photos/streetlight.webp" width="18%" alt="A yellow RX-7 in profile, lit by a single amber streetlight."></a>
  <a href="photos/headlights.jpg"><img src="photos/headlights.webp" width="18%" alt="A yellow Mazda RX-7 turns toward the viewer, its raised headlights reflected in two gold streaks on wet asphalt."></a>
</p>

Select a photo to open the 1080 × 1440 JPEG. The first four prints appeared in the [Night Drift photo post](https://www.instagram.com/p/DheM22wCJ9T/). The fifth, *Headlights*, is an ASCII print of an AI-assisted illustration based on the front view at 7.27 seconds. [Browse all five prints](https://sapozhkov.github.io/ascii-lab-public/14-night-drift/#photos).

## Source code

| File | What it does |
| --- | --- |
| [render.py](render.py) | Plays the opening shot in a terminal or exports it to PNG or MP4. |
| [scene/dynamics.py](scene/dynamics.py) and [controller.py](scene/controller.py) | Solve tyre forces and the driver’s response at 500 Hz. The on-screen listing comes from the steering controller. |
| [scene/suspension.py](scene/suspension.py) and [camera.py](scene/camera.py#L130-L135) | Sample the car, camera and lights. The code card shows how old lamp positions fade. |
| [scene/coupe.py](scene/coupe.py), [body.py](scene/body.py) and [road.py](scene/road.py) | Build the body, wheels, road and passing lights in 3D. |
| [scene/picture.py](scene/picture.py) and [ink.py](scene/ink.py) | Choose a character for each cell and fit strokes to the light paths. |
| [scene/layout.py](scene/layout.py) and [channel.py](scene/channel.py) | Add the speed, channel name and code panel, then produce the vertical frame. |


## Run the renderer

Run these commands inside `14-night-drift/`. The renderer covers **shot 03, 0.00–2.70 s** of the Reel. It builds the scene from local code. It needs no photos, recorded video or audio.

Tested on macOS with Python 3.9.25, uv 0.11.29, Menlo and FFmpeg 9.0.2. Install [uv](https://docs.astral.sh/uv/) and, for MP4, [FFmpeg](https://ffmpeg.org/) with the `libx264` encoder on your PATH. The [requirements](requirements.txt) pin NumPy 2.0.2, OpenCV Headless 4.13.0.92, Pillow 11.3.0 and Pygments 2.20.0.

```sh
uv venv --python 3.9 .venv
uv pip install -r requirements.txt
```

The renderer looks for Menlo, DejaVu Sans Mono or Consolas. Set `DRIFT_FONT` to a local monospace TTF path to override the choice. The shape of a glyph affects which mark the renderer chooses for a curve.

### Play in the terminal

```sh
.venv/bin/python render.py --terminal
```

### Export a PNG frame

```sh
.venv/bin/python render.py --png out/drift.png --time 1.27
```

### Render an MP4

```sh
.venv/bin/python render.py --mp4 out/drift.mp4
```

The terminal buffers 81 frames, then plays them once. Allow at least 73 columns and 55 rows for the full 72 × 54 grid. Smaller windows show a reduced grid. Use `--loop` to repeat or `--no-color` for plain text. The terminal shows only the scene.

The PNG at `out/drift.png` shows frame 38, the frame used for both previews. Choose a time from 0 up to, but excluding, 2.70 seconds. The silent H.264 video at `out/drift.mp4` runs at 30 fps for 2.70 seconds. Both exports include the speed and code at 720 × 1280. Use new filenames for each run. Add `--jobs 1` to reduce memory use.


The renderer reproduces the opening shot only. The other shots, the full fluid solver and the soundtrack are outside this package. The two preview images come from the published master. Font and video compression can change individual pixels.

Scene, simulation and ASCII rendering by [ASCII Lab](https://www.instagram.com/ascii.lab/).
