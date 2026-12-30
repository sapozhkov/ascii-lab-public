"""A continuous move from the side of the bridge to the snowbank."""
import os
os.environ['CONTINUOUS']='1'
import express
from express import *
def view(i):
    raw,im=express.shot(i)
    if 204<=i<321:
        im.paste(c.panel('bridge.h','Rig travel(' if i<275 else ' float dist=ray.dot('),(0,1296))
    return raw,im
