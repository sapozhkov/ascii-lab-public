# 18 · Castle Reveal

[Watch on Instagram](https://www.instagram.com/reel/DhgkGd-g5Ln/) · [Scene page](https://sapozhkov.github.io/ascii-lab-public/18-castle-reveal/)

A window lights up in a ruin. The glow spreads across the stone as the towers appear above the lake.

![A castle with amber windows and three lantern boats on a blue lake at night](preview.webp)

| File | What it does |
| --- | --- |
| [render.py](render.py) | Renders the full 8.5-second reveal in a terminal, PNG or silent MP4. |
| [launch.py](launch.py) | Connects the terminal grid and the full-resolution renderer to the same timeline. |
| [scenes/castle_lake/second/veil.py](scenes/castle_lake/second/veil.py) | Calculates the wave of light and the transition from haze to sharp stone. |
| [scenes/castle_lake/second/lake.py](scenes/castle_lake/second/lake.py) | Draws the boats, ripples and moving reflections. |
| [scenes/castle_lake/night_print.py](scenes/castle_lake/night_print.py) | Selects glyphs and paints their ink and background. |
| [scenes/castle_lake/second/panel.py](scenes/castle_lake/second/panel.py) | Prints the opening source panel and fades it as the scene appears. |
| [assets/ref.webp](assets/ref.webp) | The generated castle triptych, stored as lossless WebP. |

The [six lines on the scene page](scenes/castle_lake/second/veil.py#L22-L27) explain why the windows glow before you can see the stone. Each point has its own arrival time. Light spreads as the front passes, while the fog still hides the edges. As the fog clears, the edges sharpen and the glow fades.

## Run the renderer

Tested with Python 3.9.25 on macOS. All three modes use the system font at `/System/Library/Fonts/Menlo.ttc`. Package versions are pinned in [requirements.txt](requirements.txt). MP4 export uses FFmpeg with libx264. The release includes the generated triptych used as the renderer's input.

From the repository root:

```sh
cd 18-castle-reveal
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
python render.py --png frame.png --time 6.25
```

### Render an MP4

```sh
python render.py --mp4 scene.mp4
```

The 8.5-second cut has 204 frames at 24 fps. PNG and MP4 are 1080 × 1920. Terminal playback fits the 135 × 160 grid to a true-colour terminal. It skips frames on slower machines and omits the source panel, fine spark overlays and final colour adjustments. Add `--time 6.25 --duration 0.25` to the MP4 or terminal command for a short run.

ASCII Lab created this scene using a triptych generated with OpenAI ImageGen. The lakeside arrival in the Harry Potter series inspired the composition. No footage from the series is included. The renderer exports silent video. Fonts and audio are outside this package.
