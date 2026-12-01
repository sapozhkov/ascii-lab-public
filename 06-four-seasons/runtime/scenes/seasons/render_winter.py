"""Composite the orchard, source code and temperature readout."""

from PIL import Image, ImageDraw

from scenes._shared.channel import HANDLE

from .fonts import mono_font
from .render_world import HEIGHT, SCENE_H, WIDTH


def master(view, scene, time, panel):
    frame = Image.new('RGB',(WIDTH,HEIGHT),(9,15,20))
    frame.paste(scene,(0,0))
    weather = view.weather.at(time)
    frame.paste(panel(weather),(0,SCENE_H))
    draw = ImageDraw.Draw(frame, 'RGBA')
    temperature = round(weather.air_celsius)
    number = f'{temperature:+d}' if temperature else '0'
    draw.text((96,137),f'{number} °C',font=mono_font(25),fill=(16,33,47,240),anchor='lm')
    draw.text((986,137),HANDLE,font=mono_font(22),fill=(16,33,47,214),anchor='rm')
    return frame
