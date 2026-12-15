# 12 · Echo Chase

[Watch on Instagram](https://www.instagram.com/p/Dg-CZxGNVVI/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/12-echo72/) · [Explore the model](https://sapozhkov.github.io/ascii-lab-public/12-echo72/model.html)

A click reveals a doorway. Two sets of footsteps lead you down the corridor. When the runners go quiet, the walls disappear.

![An amber ASCII portrait of a listener with fan-shaped growths covering its eyes](preview.webp)

| File | What it does |
| --- | --- |
| [render.py](render.py) | Runs the scene and controls how each footstep lights up nearby surfaces. |
| [scene/hearing.py](scene/hearing.py) and [reflections.py](scene/reflections.py) | Turn sound paths into light on a grid of 135 × 108 characters. |
| [scene/world.py](scene/world.py) and [hall25.py](scene/hall25.py) | Place the listener, runners, doorways and furniture in the corridor. |
| [scene/drive16.py](scene/drive16.py) and [hand21.py](scene/hand21.py) | Drive each stride and transfer a pull on the backpack to the shoulders and head. |
| [scene/brace25.py](scene/brace25.py) and [floor18.py](scene/floor18.py) | Plant both hands and send a disturbance through the floor. |
| [scene/mesh.cpp](scene/mesh.cpp) and [study.py](scene/study.py) | Rasterize the surfaces and light the glyphs. |
| [model.html](model.html) | Trace the direct path and the first wall reflection on a map. Open the file in a browser and drag the slider. |
| [requirements.txt](requirements.txt) | Pin the Python dependencies. |

## Run the renderer

The reference setup uses macOS, Python 3.9.25, NumPy 2.0.2, OpenCV 4.13.0, Pillow 11.3.0 and FFmpeg 9.0.2. Install the Xcode Command Line Tools for the C++17 compiler. The first run compiles the mesh rasterizer. The renderer uses Menlo from macOS. MP4 export requires FFmpeg with libx264 on your PATH.

From the repository root, run these commands in one shell.

```sh
cd 12-echo72
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

The scene includes a bright flash at 11.8 seconds. For a sample without it, add `--time 5 --duration 4` to the terminal or movie command. The terminal uses truecolor, fits the grid to the window and omits the code panel. Playback speed depends on the CPU.

### Play in the terminal

```sh
python3 render.py --terminal
```

### Export a PNG frame

```sh
python3 render.py --png echo.png --time 7.47
```

### Render an MP4

```sh
python3 render.py --mp4 echo.mp4
```

Both exports appear in `12-echo72/` at 720 × 1280. The silent movie runs for 20 seconds at 30 fps. The [Instagram Reel](https://www.instagram.com/p/Dg-CZxGNVVI/) includes the sound mix.

The first 2.1 seconds use the projected RGB values of each cell from the portrait rig in `scene/opening.npz`. The renderer computes shading and glyphs from these samples. The chase uses a live 3D simulation. During the fall, `scene/brace.npz` supplies finger angles sampled from the MuJoCo simulation. The opening grid uses 8-bit samples. The code panel follows the public files, and video compression differs from the Reel.

## Credits

An unofficial ASCII Lab study inspired by *The Last of Us* by Naughty Dog. The [MIT license](../LICENSE) covers the original code. Third-party materials retain their own terms.

The running cycle uses [hand-labelled joint positions](scene/run15.json) from a [side view of a runner](https://github.com/laura-szczerbowska/running-form-analytics/blob/main/sample_data/running_side.mp4). The throw uses joint samples from [CMU take 143_22](https://mocap.cs.cmu.edu/search.php?subjectnumber=143) via the [BVH conversion](https://github.com/una-dinosauria/cmu-mocap/blob/master/data/143/143_22.bvh). The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. The [CMU terms](https://mocap.cs.cmu.edu/) prohibit reselling the motion data itself, including converted copies.
