"""Render a tracking shot with the snow and train in the same view."""
import os,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from contact import *
from PIL import Image,ImageDraw,ImageFont
import cv2,sys,subprocess,functools,json
from concurrent.futures import ProcessPoolExecutor
from collections import deque
name="surge" if big else "snow"
frames=[337,353] if big else [339,349]
FPS=24
start=288
end=480
def full(t,raw):
    im=c.frame(t,raw)
    if big and 13.25<=t<16.5:
        im.paste(c.panel("surge.py","upright=" if t<14.8 else "def packet("),(0,1296))
    elif 13.5<=t<16.5:
        im.paste(c.panel("contact.py","def face("),(0,1296))
    return im
