"""#53. Static look development. Linear-light sampler adapted from #56 holiday/render.py."""
from pathlib import Path
import sys
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from scenes._shared.channel import HANDLE

W,H=192,128
G=np.array([.31,.57,.12],np.float32)
L=np.arange(256,dtype='f')/255
LINEAR=np.where(L<.04045,L/12.92,((L+.055)/1.055)**2.4)
SCALE=Image.Resampling.LANCZOS
def font(sz,bold=0):
    return ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',sz,index=bold)
def glyph(i):
    tile=Image.new('L',(9,16))
    ImageDraw.Draw(tile).text((4.5,7),chr(i),font=font(15,1),anchor='mm',fill=255)
    return np.array(tile)
atlas=np.array([glyph(i) for i in range(128)],np.uint16)
ramp=np.frombuffer(b' .:,;i!+rsxlujtfkhaAZ%&8B#@@',np.uint8)
noise=np.random.default_rng(53).uniform(-1.25,1.25,(H,W))
def samples(photo):
    raw=np.array(photo.resize((W*4,H*6),SCALE))
    return LINEAR[np.stack([raw[y::6,x::4] for y in (1,3,5)
        for x in (y//2%2,2+y//2%2)])]
def ascii_frame(photo,exposure=None):
    cells=samples(photo)
    luma=cells.mean(0)@G
    if exposure is None:exposure=np.clip(.90/np.percentile(luma,95),2.15,6.3)
    cells*=exposure
    rgb=cells.mean(0)
    peak=cells.max(0)
    y=rgb@G
    soft=cv2.GaussianBlur(y,(7,7),1.05)
    contrast=((y+.055)/(soft+.055))**.25
    rgb*=np.clip(contrast,.54,1.40)[...,None]
    rgb+=.18*np.maximum(peak-1.65*rgb,0)
    # Keep wine paint legible and roll off bright snow.
    red=np.maximum(0,rgb[:,:,0]-1.18*rgb[:,:,1])
    rgb[:,:,0]+=.80*red/(1+red*3)
    rgb*=((.45+soft)/(.29+1.15*soft))[...,None]
    lum=rgb@G
    v=1-np.exp(-1.82*lum)
    idx=ramp[np.clip((v*27+noise+2).astype(int),0,27)]
    h=cells[:,:,:,1]
    dx=(h[1::2]-h[::2]).sum(0)
    dy=2*(h[4]+h[5]-h[0]-h[1])
    edge=np.where(abs(dy)>abs(dx)*3,95,np.where(dx*dy>0,47,92))
    hit=(np.abs(dx)+np.abs(dy)>lum*5.5)&(v<.65)
    idx[hit]=edge[hit]
    ink=np.minimum(255,(rgb**.65)*288).astype(np.uint16)
    pixels=atlas[idx][...,None]*ink[:,:,None,None,:]//255
    a=pixels.transpose(0,2,1,3,4).reshape(H*16,W*9,3).astype('uint8')
    light=cv2.GaussianBlur(np.minimum(rgb**.88*60,125).astype('uint8'),(5,5),.57)
    return Image.fromarray(cv2.add(cv2.resize(a,(1080,1296),interpolation=cv2.INTER_AREA),cv2.resize(light,(1080,1296)))),idx,ink
def layout(photo,n,t):
    img=Image.new('RGB',(1080,1920),'#080b12')
    img.paste(photo.resize((1080,1296),SCALE))
    d=ImageDraw.Draw(img,'RGBA')
    d.rounded_rectangle((75,115,555,179),radius=13,fill=(4,9,14,172))
    d.rounded_rectangle((801,115,1004,179),radius=13,fill=(4,9,14,172))
    d.text((96,148),f'72 km/h  0.5x  +{t*10:05.1f} m',font=font(25),anchor='lm',fill='#dfebf2')
    d.text((984,148),HANDLE,font=font(25),anchor='rm',fill='#dfebf2')
    lines=Path(__file__).read_text().splitlines()
    start=next(j for j,l in enumerate(lines) if l.startswith('def ascii_frame'))+[0,6,12][n-1]
    d.text((88,1320),'proof.py',font=font(23),fill='#91a9be')
    from pygments import lex
    from pygments.lexers import PythonLexer
    from pygments.token import Token
    for j,src in enumerate(lines[start:start+15]):
        y=1375+33*j
        d.text((87,y),str(start+j+1),font=font(22),anchor='ra',fill='#52657a')
        x=107
        for tok,frag in lex(src[:66],PythonLexer()):
            if frag=='\n':continue
            col=('#96c9ba' if tok in Token.Keyword else '#cbd2d8' if tok in Token.Name else '#dcaf88' if tok in Token.Literal else '#8da3b6')
            d.text((round(x),y),frag,font=font(22),fill=col)
            x+=font(22).getlength(frag)
    return img
