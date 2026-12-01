"""Encode consecutive frame ranges with the master render settings."""

import subprocess

from .render_winter import master
from .render_world import FPS, HEIGHT, WIDTH


def render_chunk(path, start, stop, view_factory, panel_factory):
    view,panel = view_factory(),panel_factory()
    args = ['ffmpeg','-loglevel','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24',
            '-video_size',f'{WIDTH}x{HEIGHT}','-framerate',str(FPS),'-i','-','-an',
            '-vf','scale=out_color_matrix=bt709','-c:v','libx264','-threads','2',
            '-preset','fast','-crf','16','-pix_fmt','yuv420p','-colorspace','bt709',
            '-color_trc','bt709','-color_primaries','bt709',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder:
        for frame_number in range(start,stop):
            time = frame_number/FPS
            encoder.stdin.write(master(view,view.frame(time),time,panel).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f'Encoding failed for frames {start}–{stop}.')
    print(f'Rendered frames {start}–{stop-1}',flush=True)
