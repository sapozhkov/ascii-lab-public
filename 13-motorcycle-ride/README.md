# 13 · Motorcycle Ride

[Watch on Instagram](https://www.instagram.com/reel/DhNv-a6hcOM/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/13-motorcycle-ride/)

A cruiser crosses a canyon at 100 km/h. A bump shortens the strip of chrome on the fork. At the rear tyre, slashes break into tiny rings of spray.

![A bearded rider on a red cruiser passes sandstone cliffs in warm light](preview.webp)

| File | What it does |
| --- | --- |
| [render.py](render.py) | Builds the C++ kernel and prints both wheel shots. |
| [front.py](front.py#L27) and [wheel.cpp](wheel.cpp) | Convert axle rise into fork travel, move the lower sleeve, rotate spokes and reflect the canyon in the chrome. The scene page shows the function from front.py. |
| [rear.py](rear.py) | Projects a tyre from cross sections and sends droplets along the tangent of the tread. |
| [glyphs.py](glyphs.py) and [printout.py](printout.py) | Match edges to font strokes and print a 72 × 80 grid of ASCII characters. |
| [front.png](front.png) and [rear.png](rear.png) | Original generated surface textures. The rear plate is sampled at the working resolution. |
| [drive.npz](drive.npz) and [side.npz](side.npz) | Saved motion of the bike and rider, plus a sample of simulated water velocities. |
| [solve.py](solve.py) and [suspension.py](suspension.py) | Optional verification of the suspension data using MuJoCo. |

## Run the renderer

This release recreates **shots 9 and 10** of the 30.55 s Reel. The gallery still shows the rider earlier in the film. The renderer starts at the front wheel and ends just before the sunset. There is no soundtrack. The other nine shots are outside this extract.

From the repository root on macOS, use Python 3.9.25, a C++17 compiler and FFmpeg with libx264. Tested with Apple Clang and FFmpeg 9.0.2. Install the Xcode Command Line Tools and put ffmpeg on your PATH. The three commands below use the same working directory and virtual environment.

```sh
cd 13-motorcycle-ride
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
```

[requirements.txt](requirements.txt) pins NumPy 2.0.2, OpenCV Headless 4.13.0.92 and Pillow 11.3.0. The renderer builds a temporary shared library on each run. Set CXX to your compiler path if needed. The original print uses the Mac system font Menlo Bold at 22 px. On a machine without Menlo, install DejaVu Sans Mono Bold or set RIDE_FONT to a local monospaced TTF file. A different font changes the stroke matches. Only the macOS configuration was tested.

### Play in the terminal

```sh
python render.py --terminal
```

### Export a PNG frame

```sh
python render.py --png fork.png --time 1.10
```

### Render an MP4

```sh
python render.py --mp4 wheels.mp4
```

The terminal prepares 72 text frames, then plays them at 15 fps. Allow time for preparation. Use an ANSI terminal at least 73 columns wide and 81 rows tall for the full grid. Smaller windows sample the grid. PNG and MP4 use the full colour print at 1080 × 1920. The files fork.png and wheels.mp4 appear in the current folder. Choose unused filenames. The video runs for 4.80 s at 60 fps.

## Frame guide

The extract starts at frame 1270 of the master. Frame numbers start at zero. The Reel column follows the local master video timestamps, including the first frame offset of 0.02324 s. Instagram may shift playback slightly.

| Extract | Reel | What to watch |
| --- | --- | --- |
| 0.00 s | 21.19 s | Front wheel on dry asphalt |
| 1.10 s | 22.29 s | The fork compresses 17.51 mm |
| 1.33 s | 22.52 s | Rebound reaches −11.28 mm |
| 2.40 s | 23.59 s | Cut to the rear wheel |
| 2.45 s | 23.64 s | First spray |
| 4.05 s | 25.24 s | Rear axle rises 8.93 mm relative to the frame |
| 4.80 s | 25.99 s | End of the extract, exclusive |

## What is calculated

The renderer reads the same vertical motion samples used for the Reel. The front mask separates the wheel, fork and fender. The rear profile uses measured sections of our cruiser model. Spokes turn through distance divided by a 0.33 m radius. The film of water leaves the tyre along its tangent. A subset of sideways velocities comes from a saved DFSPH run in SPlisHSPlasH 3.0.0. The package does not rebuild the original fluid simulation or the entire motorcycle. The glyphs, reflections, tread, camera and spray are rendered locally. Earlier video encoding passes in the master introduce small differences in colour and sharpness.

To check the optional mechanical calculation, run `python solve.py` in a separate Python 3.12 environment with NumPy and MuJoCo 4.1.0. It reruns the model at 80 and 160 steps per picture, verifies the saved arrays and checks that both tyres stay loaded.

The two generated texture plates, original simulation samples and rendering code are part of this ASCII Lab release. No fonts or audio are bundled. [Suspension parameter reference](https://past.isma-isaac.be/downloads/isma2012/papers/isma2012_0710.pdf#page=6).
