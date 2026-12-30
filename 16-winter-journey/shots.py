"""Project and print the three cameras of the selected cut."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

home = Path(os.environ["WINTER_WORK"])
folder = home / "live"
os.chdir(folder)
sys.path[:0] = [str(folder), str(home)]
import travel
import motion as m

cv2.setNumThreads(1)
xx,yy=np.meshgrid(np.arange(640,dtype='f'),np.arange(768,dtype='f'))


def arrival(t):
    start = 14 / 3.6
    end = 4 / 3.6
    brake = (start - end) / 5
    mean = start - brake*t/2
    return mean * t


def rays(i):
    # Same pinhole centre. Rotate viewing directions in 3D. Resolve one
    # surface and one train per ray, then sample the common glyph grid.
    if i<122:
        u=i/121
        f,h,x=2250/1145*640,183/1145*640,320
        zoom=1.205-.025*u
        yaw=-.033+.064*u
        pitch=.035
    else:
        t=(i-480)/24
        # A steady head follows the castle, with a quarter of the
        # tilt driven by projected progress of the braking train.
        u=.75*t/5+.25*arrival(t)/12.5
        f,h,x=947,111,349
        zoom=1+.235*(1-u)
        yaw=.003*(1-u)
        pitch=.075*(1-u)
    a=(xx-x)/(zoom*f)
    b=(yy-h)/(zoom*f)
    p,q=np.cos(pitch),np.sin(pitch)
    r,s=np.cos(yaw),np.sin(yaw)
    z=p-b*q
    d=z*r-a*s
    u,v=x+f*(a*r+z*s)/d,h+f*(b*p+q)/d
    return u.astype('f'),v.astype('f')
def rotate(i,img):
    a,b=rays(i)
    return cv2.remap(img,a,b,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

def rgb(raw):
    return Image.fromarray(raw.clip(0, 255).astype("uint8"))

def make(i):
    if i < 122:
        raw = rotate(i, m.scene(i/24))
        return rgb(raw), travel.c.frame(i/24, raw)
    if i < 480:
        raw, image = travel.view(i)
        return rgb(raw), image
    import station as st
    src, image, _ = st.shot(i - 480)
    raw = rgb(rotate(i, np.asarray(src)))
    image.paste(m.grid.ascii_frame(raw, 4.7)[0])
    return raw, image
