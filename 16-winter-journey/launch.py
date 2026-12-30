"""Build the renderer for the viaduct, tracking shot and station."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "scenes/winter_journey"
PATH_HASH = "7742934bfad549e5f928e064d9a501f8ddeb9444d1c199e9d0968eda23b4f122"


class Scene:
    fps = 24
    frames = 600

    def __init__(self, work):
        live = work / "live"
        live.mkdir()
        for source in (ENGINE / "src").iterdir():
            if source.suffix not in {".py", ".cpp", ".h"}:
                continue
            folder = work if source.name in {"proof.py", "snow.py"} else live
            shutil.copyfile(source, folder / source.name)
        for source in (ROOT / "assets").glob("*.webp"):
            with Image.open(source) as image:
                image.convert("RGB").save(work / (source.stem + ".png"))
        for name in ("station.py", "arrival.cpp"):
            shutil.copyfile(ENGINE / "station" / name, work / name)

        flags = [os.environ.get("CXX", "clang++"), "-std=c++17", "-O3", "-dynamiclib"]
        subprocess.run([*flags, "train.cpp", "-o", "train.dylib"], cwd=live, check=True)
        subprocess.run([*flags, "-I", str(live), "arrival.cpp", "-o", "arrival.dylib"],
                       cwd=work, check=True)
        arc = ENGINE / "arc"
        bridge = live / "bridge.h"
        original = bridge.read_text()
        head = original[:original.index("Rig travel(")].replace("fixed position", "moving position")
        tail = original[original.index("Rig forest;"):]
        bridge.write_text(head + (arc / "moving.h").read_text() + tail)
        shutil.copyfile(arc / "grove.h", live / "grove.h")
        subprocess.run(["patch", "-s", "-F", "0", "train.cpp", str(arc / "train.patch")], cwd=live, check=True)
        defines = "CONTACT SURGE PACKED LANDING BLANKET EXPRESS CONTINUOUS ARC".split()
        subprocess.run([*flags, *("-D" + key for key in defines), "train.cpp", "-o", "travel.dylib"],
                       cwd=live, check=True)
        subprocess.run([sys.executable, "-B", "ride.py"], cwd=live, check=True, stdout=subprocess.DEVNULL)
        if hashlib.sha256((live / "travel-path.csv").read_bytes()).hexdigest() != PATH_HASH:
            raise RuntimeError("The calculated camera path does not match the released cut.")

        os.environ["WINTER_WORK"] = str(work)
        import shots
        self.shots = shots

    def frame(self, index):
        return self.shots.make(index)[1]

    def glyphs(self, index):
        raw = self.shots.make(index)[0]
        if index < 122:
            _, letters, colors = self.shots.m.grid.ascii_frame(raw)
        elif index < 480:
            _, letters, colors = self.shots.travel.convert(raw, index / self.fps)
        else:
            _, letters, colors = self.shots.m.grid.ascii_frame(raw, 4.7)
        return letters - 32, colors / 255
