from pathlib import Path
import os, sys, ctypes as ct, subprocess, cv2, numpy as np
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
os.chdir(here)
core=here.parents[2]/'scenes/winter_journey/src'
engine=here if (here/'live').is_dir() else here.parent/'smooth'
sys.path[:0]=[str(here.parents[2]),str(engine/'live'),str(engine)]
import proof as g
import check as c
c.HERE=here
lib=ct.CDLL('./arrival.dylib')
lib.arrival.argtypes=[ct.c_float,c.ptr,c.ptr]
lib.arrival.restype=None
lib.bindtex.argtypes=[ct.c_void_p]
lib.bindtex.restype=None
lib.bindtex(c.images.ctypes.data)
base=np.array(Image.open('empty.png').convert('RGB').resize((640,768),g.SCALE),dtype='f')
def shot(i):
    a=base.copy()
    p=np.empty((104,2),dtype='f')
    lib.arrival(i/24,a,p)
    src=Image.fromarray(a.clip(0,255).astype('uint8'))
    img=Image.new('RGB',(1080,1920))
    img.paste(g.ascii_frame(src,4.7)[0])
    marker='float distance(' if i<36 else 'void exhaust(' if i<82 else 'float luminaires('
    img.paste(c.panel('arrival.cpp',marker),(0,1296))
    d=ImageDraw.Draw(img,'RGBA')
    d.rounded_rectangle((75,115,498,179),radius=13,fill=(4,9,14,172))
    speed,pos=p[-1]; pos+=200+(400-(14/3.6)**2)/(2*(10/18))
    d.text((96,148),f'{speed*3.6:02.0f} km/h  1.0x  +{pos:05.1f} m',font=g.font(25),anchor='lm',fill='#dfebf2')
    d.rounded_rectangle((801,115,1004,179),radius=13,fill=(4,9,14,145))
    d.text((984,148),g.HANDLE,font=g.font(25),anchor='rm',fill='#dfebf2')
    return src,img,p
