import numpy as np
import cv2
import hearing as h
from study import ink, white, shark_fill
TOP = 20

def view(n,m):
    t=n/30
    # Two overlapping tiles of the same pinhole, with identical tangent
    # scale and optical centre. Keep the pose and the sound clock fixed.
    m.shift=TOP
    a,al,_=h.listen(t,performance=m)
    m.shift=TOP-52
    c,cl,_=h.listen(t,performance=m)
    m.shift=0
    light=np.vstack([a[:80],c[28:]])
    glyph=np.vstack([al[:80],cl[28:]])
    k=np.linspace(0.,1.,16)[:,None]
    light[72:88]=(1-k)*a[72:88]+k*c[20:36]
    glyph[72:88]=shark_fill(light[72:88])
    return light,glyph


def print_ascii(n,light,glyph):
    tone=(ink[glyph-32]**.78)*light.astype('f')[:,:,None,None]
    plane=tone.transpose(0,2,1,3).reshape(1920,1080)
    glow=cv2.GaussianBlur(plane,(0,0),5)
    halo=1.62 if h.RING<n/30<h.RING+.27 else 1.03
    # The broad halo changes slowly across a cell.
    small=cv2.resize(plane,(270,480),interpolation=cv2.INTER_AREA)
    fog=cv2.resize(cv2.GaussianBlur(small,(0,0),3.5),(1080,1920),interpolation=cv2.INTER_LINEAR)
    mono=np.clip(plane+.55*glow+halo*fog,0,1)
    mono=cv2.resize(mono,(720,1280),interpolation=cv2.INTER_LANCZOS4)
    return np.clip(mono[:,:,None]*(255*white.astype('f')),0,255).astype('uint8')
