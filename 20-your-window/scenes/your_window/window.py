"""Draw the snowy courtyard and the code panel for Your Window."""
import inspect
import re

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from .snow import *
from scenes._shared.channel import HANDLE
cv2.setNumThreads(1)
MENLO='/System/Library/Fonts/Menlo.ttc'
def font(size,bold=0):
    return ImageFont.truetype(MENLO,size,index=bold)
def atlas():
    a=np.zeros((128,16,10),np.uint8)
    f=font(16,1)
    for i in range(33,127):
        im=Image.new('L',(10,16))
        ImageDraw.Draw(im).text((5,8),chr(i),anchor='mm',fill=255,font=f)
        a[i]=np.asarray(im)
    return a
ATLAS=atlas()
X,Y=np.meshgrid(np.arange(108),np.arange(81))
PWR,ON,OFF=controller()
# All light sources are active in the released scene.
DAY = 1
DAYFLOAT = np.full(3, DAY)
LIT = 1
STRAW=np.array([255.,197,91])
HONEY=np.array([255.,121,21])
MOON=np.array([91.,164,239])
WIN=np.vstack([np.tile(STRAW,(76,1)),HONEY])
LAMPXY=np.array([135,664])
LAMP3=np.r_[to_world(LAMPXY,LAMP), LAMP]
W3=np.c_[to_world(WINDOWS,FACADE),np.full(len(WINDOWS),FACADE)]
def irradiance(p, power):
    # Window perpendiculars face the camera. Attenuation includes the
    # projected solid angle. Intersect the sill before direct visibility.
    active = np.flatnonzero(power>.001)
    dx = p[:,None,:] - W3[active]
    dist2 = (dx**2).sum(axis=2)
    depth = -dx[:,:,2]
    facing = np.maximum(depth,0) / np.sqrt(.16+dist2)
    visible = (dx[:,:,1]*.32 < depth*.95) | (dx[:,:,1] < .85)
    windows = np.einsum("ij,jk->ik",facing*visible/(.65+dist2),power[active,None]*WIN[active])
    ray = p - LAMP3
    h = ray[:,1].clip(0)
    rho = ray[:,0]**2 + ray[:,2]**2
    falloff=np.exp(-rho/(.48+.083*h*h))
    lamp=LIT*falloff*(h>-.11)*19/(2.+h*h+rho)
    return windows, lamp
def landscape():
    rng=np.random.default_rng(720)
    glyph=np.zeros(X.shape,np.uint8)
    ink=np.zeros((*X.shape,3),np.float32)
    base=np.zeros_like(ink)
    def write(x,y,s,rgb):
        for j,ch in enumerate(s):
            if 0<=x+j<108 and 0<=y<81:
                ink[y,x+j]=rgb
                glyph[y,x+j]=ord(ch)
    def fill(mask,chars,rgb,s=.25):
        n=mask.sum()
        glyph[mask]=rng.choice([ord(ch) for ch in chars],n)
        ink[mask]=np.asarray(rgb)*rng.uniform(1-s,1+s,(n,1))
    # Skyline behind the courtyard. Far windows reflect the sky.
    sky=.12+.55*np.exp(-((Y-55)/24)**2)
    base[:]=np.array([12.,38,78])*sky[:,:,None]
    fill(Y<78,"    .  .:   ' ",[40,74,120],.6)
    for x,w,h in [(0,7,38),(6,9,50),(14,11,29),(96,8,34),(103,6,26)]:
        fill((X>=x)&(X<x+w)&(Y>=h)," |.:|.:[  ",[36,62,96])
        write(x,h,'_'*w,[64,115,179])
        for j in range(h+2,77,3):
            write(x+1,j,':.'*(w//2),[42,88,139])
    # Main block, recessed joints, return wall and chimney pots.
    front=(X>=19)&(X<=93)&(Y>=19)&(Y<78)
    edge=(X>=94)&(X<=98)&(Y>=19)&(Y<78)
    fill(front,":::;+-.*=+#i",[49,95,165],.32)
    fill(edge,"|:;='i.",[32,61,113])
    base[front]=[7,19,41]
    base[edge]=[4,10,24]
    for x,h in [(24,2),(79,1),(82,1)]:
        for i in range(h):write(x,18-i,'|##|',[53,101,167])
        write(x-1,18-h,'_====_',[117,171,229])
    for x in range(18,99):
        write(x,18,rng.choice(list('-~=**#')),[180,213,252])
        write(x,19,rng.choice(list('#B808')),[106,160,222])
        write(x,20,'_',[38,68,104])
    for i in range(21,78):
        for x in (19,20,92,93):
            write(x,i,'|' if i%5 else '+',[80,144,204] if x in (19,92) else [37,65,102])
    for y in range(24,76,5):
        for j in range(20,93):
            write(j,y,rng.choice(list('-=_~')),[43,83,143])
    for s,yy in zip(['___========___','/##%######%##\\','  |::||::|  ','  |.o||o.|  ','__|__||__|__'],range(74,79)):
        write(56-len(s)//2,yy,s,[105,159,211])
    for x in range(108):
        h=78-int((np.cos(.12*x)+rng.uniform()*.9)>.94)
        if 49<=x<=62:h=79
        for y in range(h,81):
            write(x,y,rng.choice(list('=#%8B$-+')),(1-(y-h)*.19)*np.array([130.,182,242]))
    # Ornamental iron standard. Its roof blocks the beam above the glass.
    pole=np.zeros_like(X,dtype=bool)
    for y in range(43,79):
        width=1+int(y>73)+int(y>76)
        write(13-width,y,'|'+'#'*(2*width-1)+'|',[68,106,137])
        pole[y,13-width:14+width]=True
        write(13,y,'#',[15,23,39])
    for y,s in [(34,'^'),(35,'/|\\'),(36,'_/###\\_'),(37,'_/#######\\_'),
                (38,'=###########='),(39,'\\@@@|@@@/'),(40,'|@@@|@@@|'),(41,'\\@@|@@/'),(42,'=###='),(43,'\\#/'),(44,'===')]:
        for i,ch in enumerate(s):
            write(13-len(s)//2+i,y,ch,[255,252,205] if ch=='@' and LIT else ([152,192,220] if y<39 else [74,77,87]))
            pole[y,13-len(s)//2+i]=True
    dx=X-13;dy=(Y-40)*1.6
    radius2=dx*dx+dy*dy
    flare=np.exp(-radius2/43.)+.3*np.exp(-radius2/180.)
    cone=np.exp(-dx**2/(10+.074*dy**2))*(dy>0)*24/(26+dy)
    pool=np.exp(-((X-13)/13)**2-((Y-78)/2.7)**2)
    light=.79*LIT*(.93*flare+cone+1.29*pool)*(1-.82*pole)
    ink*=DAY
    base*=DAY
    base+=light[:,:,None]*[139,81,20]
    ink+=light[:,:,None]*[232,149,52]
    ground=(Y>=77)&(X<44)
    ink[ground]+=pool[ground,None]*[121,34,-89]*LIT
    ink[(glyph==64)&pole]=[255,251,211] if LIT else [63,91,132]
    # Lettering is a second print on the postcard, outside scene lighting.
    return glyph,ink,base
GLYPH,INK,BASE=landscape()

# Windows have their own insets and scattering on the surrounding brick.
def glass():
    rng=np.random.default_rng(23)
    styles=[]; halos=[]
    for i,(u,v) in enumerate(WINDOWS):
        x,y=u//10,v//16
        k=np.indices((4,7))[1]
        char=np.array([list(rng.choice(['#%#|#%#','B#@|@#B','%B%|%B%'])) for _ in range(3)]+[list('~=====~')])
        var=rng.uniform(.84,1.,k.shape)
        var[0]*=1.15
        var[2]*=.88
        var[:3,3]=.15
        var[3]=1.1 if i!=76 else 1.85
        cold=np.array([[62,94,146],[19,37,70],[15,29,58],[111,167,222.]])[:,None,:]*var[:,:,None]
        cold[:3,3]=[79,126,176]
        cold[1,0]=[43,79,127]
        cold[1,-1]=[43,79,127]
        cold*=rng.uniform(.74,1.09)
        styles.append((x,y,char.view(np.uint32).astype(np.uint8),var[:,:,None],cold))
        r=((X-x)/4.6)**2+((Y-y)/2.65)**2
        halos.append(np.exp(-r)*.73+np.exp(-r*.23)*.27)
    return styles,np.array(halos,dtype=np.float32).reshape(77,-1)
STYLES,HALOS=glass()
def facade(power, *, terminal=False):
    glyph,ink,base=GLYPH.copy(),INK.copy(),BASE.copy()
    spill=np.einsum("ij,ik->jk",(power[:,None]*WIN).astype(np.float32),HALOS)
    spill=spill.T.reshape(81,108,3)
    base+=.26*spill + .31*HALOS[-1].reshape(81,108,1)*HONEY
    ink+=.56*spill
    for i,(x,y,chars,var,cold) in enumerate(STYLES):
        p=power[i]; hue=WIN[i]
        region=np.s_[y-1:y+3,x-3:x+4]
        glyph[region]=chars
        ink[region]=cold*(1-p)*DAY + 1.32*var*p*hue
        ink[y-1:y+2,x-4]=ink[y-1:y+2,x+4]=[55,93,145]*DAYFLOAT+.49*p*hue
        glyph[y-1:y+2,x-4]=glyph[y-1:y+2,x+4]=124
        base[y-1:y+2,x-3:x+4]=[1,4,12]*DAYFLOAT+.63*var[:3]*hue*p
        base[y+2,x-3:x+4]+=(.46 if i!=76 else .82)*p*hue
    # Reflected light on the horizontal snow cap along the street.
    street = np.c_[np.arange(108)*10+5,np.full(108,1253)]
    for y in range(78,81):
        z=HEIGHT*FOCAL/((y+.5)*16-CENTER[1])
        p=np.c_[to_world(street,z),np.full(108,z)]
        p[:,1]=HEIGHT
        reflected,_=irradiance(p,power)
        ink[y]+=2*reflected
        base[y]+=reflected
    if terminal:
        return np.maximum(glyph, 32) - 32, ink / 255, base / 255
    # Low-pass only the scattered light. Raster glyphs stay crisp.
    halo=cv2.GaussianBlur(base,(0,0),1.65)
    rgb=cv2.resize(.70*base+.32*halo,(1080,1296),interpolation=cv2.INTER_LINEAR)
    cells=rgb.reshape(81,16,108,10,3).transpose(0,2,1,3,4)
    alpha=ATLAS[glyph].astype(np.float32)/255
    cells+=alpha[:,:,:,:,None]*(ink-.44*base)[:,:,None,None,:]
    return np.clip(rgb,0,255).astype(np.uint8)

def panel(func):
    im=Image.new('RGB',(1080,624),(8,10,15))
    d=ImageDraw.Draw(im); f=font(23)
    lines,offset=inspect.getsourcelines(func)
    import textwrap
    y=22
    for i,line in enumerate(lines):
        for j,s in enumerate(textwrap.wrap(line.rstrip(),55,subsequent_indent='        ',drop_whitespace=False) or ['']):
            if y>537:break
            if not j:d.text((86,y),f'{i+offset:3}',font=f,fill=(72,88,108))
            x=148
            for t in re.split(r'(\b(?:def|return|for|if|in|np|range|sin|cos|norm|exp)\b|\b\d+(?:\.\d+)?)',s):
                col=(105,147,125) if '#' in line else (166,182,205)
                if t and t[0].isdigit():col=(213,172,115)
                if t in ('def','return','in','for','if'):col=(201,137,186)
                if t in ('np','sin','cos','exp','norm','range'):col=(101,183,200)
                d.text((x,y),t,font=f,fill=col)
                x+=f.getlength(t)
            y+=33
    return np.array(im)
PANELS=[panel(f) for f in (acceleration,controller,irradiance)]
def header():
    im=Image.new('RGB',(1080,42),(3,8,17))
    d=ImageDraw.Draw(im);f=font(24)
    d.text((96,21),'snow  0.51–1.03 m/s     grid  7 × 11',anchor='lm',font=f,fill=(132,164,196))
    d.text((984,21),HANDLE,font=f,anchor='rm',fill=(169,198,219))
    return np.asarray(im)
HEAD=header()
def lettering():
    # Print on an independent layer using standard 5x7 letterforms.
    forms=dict(H='1111111f111111', A='0e11111f111111', P='1e11111e101010',
               Y='11110a04040404', N='11191513111111', E='1f10101e10101f',
               W='1111111115150a', R='1e11111e141211')
    mask=np.zeros((100,1080),np.uint8)
    x=164
    for ch in 'HAPPY NEW YEAR':
        if ch==' ':
            x+=33
            continue
        for j,value in enumerate(bytes.fromhex(forms[ch])):
            for k in range(5):
                if value&(16>>k):
                    u=x+k*10
                    v=10+j*11
                    mask[v:v+11,u:u+10]=ATLAS[35,3:14]
        x+=58
    bloom=cv2.GaussianBlur(mask,(0,0),4)
    return np.clip(mask[:,:,None]*np.array([.82,.93,1.])+bloom[:,:,None]*[.49,.79,1.1],0,255).astype(np.uint8)
TITLE=lettering()
def stamps():
    tables=[]
    for size,ch in [(14,'.'),(14,'+'),(15,'*'),(20,'*'),(24,'*'),(29,'*')]:
        im=Image.new('L',(36,36))
        d=ImageDraw.Draw(im); f=font(size,1)
        box=d.textbbox((0,0),ch,font=f)
        d.text((18-(box[0]+box[2])//2,18-(box[1]+box[3])//2),ch,font=f,fill=240)
        a=np.asarray(im).astype(np.float32)
        tables.append(np.clip(a+.56*cv2.GaussianBlur(a,(0,0),2.8),0,255).astype('uint8'))
    return np.array(tables)
STAMPS=stamps()
TRACK=None
def render(frame,lines=True):
    power=PWR[frame]
    rgb=facade(power)
    data=TRACK[frame]
    uv=project(data)
    valid=(uv[:,0]>-14)&(uv[:,0]<1094)&(uv[:,1]>-14)&(uv[:,1]<1310)
    valid &= ((data[:,9]%4!=1)&(data[:,2]<30)) | (data[:,9]%3==0) | (data[:,9]==345)
    data, uv=data[valid],uv[valid]
    win,lamp=irradiance(data[:,:3],power)
    near=data[:,2]<30
    typ=(data[:,9].astype(int)*17)%7
    ids=np.where(near,2+(typ>=3)+(typ>=5)+(typ>=6),np.minimum(typ//3,2))
    ids=np.where(data[:,9]==345,5,ids)
    ids=np.where(data[:,9]==0,4,ids)
    moon=(.39+.56*near+.145*(typ%3))[:,None]*MOON*DAY
    light=lamp[:,None]*np.array([255.,185,79])+win*2.9
    hue=moon/(1.+light.max(axis=1,keepdims=True)/146.) + light
    hue=np.clip(hue,0,255).astype(np.uint16)
    # Occlude behind the lamp and beneath the projecting cornice.
    lamp_x, lamp_y=uv.T
    behind=data[:,2]>LAMP
    polemask=(np.abs(lamp_x-135)<13)&(lamp_y>676)
    shademask=(np.abs(lamp_x-135)<47)&(lamp_y>586)&(lamp_y<678)
    shade=behind&(polemask|shademask)
    hue[shade]=0
    layer=np.zeros((1296+36,1080+36,3),np.uint8)
    for (x,y),color,idx in zip(uv.round().astype(int),hue,ids):
        if not 0<=x<1080 or not 0<=y<1296:continue
        patch=layer[y:y+36,x:x+36]
        patch[:]=np.maximum(patch,(STAMPS[idx,:,:,None]*color>>8))
    rgb=cv2.add(rgb,layer[18:-18,18:-18])
    top=np.empty((1360,1080,3),np.uint8)
    top[64:]=rgb
    top[:64]=[1,4,9]
    if lines:
        top[116:158]=HEAD
        top[236:336]=cv2.addWeighted(top[236:336],.19,TITLE,.91,0)
    p=0 if frame<47 or frame>=264 else 1 if frame<181 or frame>=226 else 2
    return np.vstack((top,PANELS[p][:560]))
