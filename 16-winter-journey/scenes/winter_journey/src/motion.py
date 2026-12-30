from pathlib import Path
import ctypes as ct
import sys,subprocess,time,functools,json
import numpy as np,cv2
from PIL import Image,ImageDraw
base=Path(__file__).resolve().parent
sys.path[:0]=[str(base.parent),str(base.parents[1])]
import proof as grid
from snow import Snow
cv2.setNumThreads(1)
lib=ct.CDLL(str(base/'train.dylib'))
ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
lib.render.argtypes=[ct.c_float,ptr,ct.c_int,ptr]
lib.render.restype=None
lib.points.argtypes=[ptr,ct.c_int,ct.c_int]
lib.points.restype=None
lib.bindtex.argtypes=[ct.c_void_p]
lib.bindtex.restype=None
images=np.stack([np.array(Image.open(base.parent/f'plate{i}.png').convert('RGB')) for i in (1,2,3,6,7)])
lib.bindtex(images.ctypes.data)
times=np.arange(0,10.01,.01)
speed=20.
stations=times*speed-30.58
depths=np.clip(np.minimum((stations-86)*.033,(125-stations)*.035),0,.7)
depths*=1-.54*np.exp(-((stations-109.)/3.9)**2)
sim=Snow(times,stations,depths,dt=1/90,spacing=.10)
def slices(t):
    f=sim.flight(t)
    size=np.cbrt(f.mass/100)
    radius=np.where(f.dust,.49+.36*f.age,1.03*size)
    alpha=np.where(f.dust,.054/(1+f.age),1.02)
    airborne=np.column_stack((f.origin,f.forward,f.right,f.up,radius,alpha,f.dust))
    i=sim.landed<=t
    mass=sim.mass[i]
    fallen=np.column_stack((sim.origin[i],sim.rest[i],mass,-np.ones_like(mass),mass*0))
    return np.ascontiguousarray(np.vstack((airborne,fallen)),np.float32)

def scene(frame_time):
    t=frame_time*.5
    particles=slices(t)
    field=np.empty((768,640,3),'f')
    lib.render(t,particles,len(particles),field)
    return field
