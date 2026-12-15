"""The unseen interval. Same grid and print as the approved two-source study."""
from world import *
from loadpack import loadpack,anchor,rig
import grip
from resist import palm
import reflections
FLOOR="bare"
from PIL import Image
import inspect
from functools import lru_cache
def flash(age,attack=.025,hold=.10,tail=.13):
    return np.clip(age/attack,0,1)*np.exp(-np.maximum(0,age-hold)/tail)
rng=np.random.default_rng(72)
assert np.allclose(dice,rng.random(dice.shape))
marks=np.frombuffer(b'.:;i+=*8#@',np.uint8)
letter=marks[rng.integers(0,len(marks),dice.shape)]
# The shards start in one spot, then bounce under gravity.
theta=rng.uniform(-np.pi,np.pi,100)
speed=rng.uniform(.3,4.4,100)
shards=np.stack([np.full(100,CRASH[0]),np.zeros(100),np.full(100,CRASH[1]),
       np.cos(theta)*speed-.83,rng.uniform(.36,3.12,100),np.sin(theta)*speed*.56],1)
pieces=[]
for i in range(361):
    pieces.append(shards.copy())
    shards[:,4]-=9.81/300;shards[:,:3]+=shards[:,3:]/300
    ground=shards[:,1]<0
    shards[ground,1]=0
    shards[ground,4]*=-.37;shards[ground,3::2]*=.59
    post=(shards[:,2]>2.69)&(shards[:,0]<-.92)&(shards[:,0]>-2)
    shards[post,5]*=-.5;shards[post,2]=2.69
def breaking(t,C,floor):
    age=t-GLASS
    if not 0<=age<1.15:return np.zeros_like(X)
    cx,cy,_=project((CRASH[0],0,CRASH[1]),C)
    gx,gy,gz=floor
    r=np.sqrt((gx-CRASH[0])**2+gy**2+(gz-CRASH[1])**2)
    light=1.38*flash(age,.012,.056,.093)*box(cx,cy,9,3.2)
    light+=.41*np.exp(-.83*r*r)*flash(age-.012*r,.02,.082,.144)*(.35+dice)
    field=np.zeros_like(X)
    for x,h,z,vx,vy,vz in pieces[round(age*300)]:
        u,v,d=project((x,h,z),C)
        if 0<=u<135 and 0<=v<108:
            field[int(v),int(u)]+=min(2.4,(.68+abs(vy))*(.14+.86*np.exp(-h/.19)))
    return light+(.75*field+blur(field,1.1)*.65)*flash(age,.027,.23,.22)

def human(a,t,C,dep,performance=None):
    body=(performance.pose if performance else pose)(a,t)
    P={k:project(v,C) for k,v in body.items()}
    scale=C[3]/P['hip'][2]*a.height/1.78
    # Rasterise tapered segments on a square-pixel grid before acoustic blur.
    pic=np.zeros((648,540),np.uint8)
    def disk(p,r,power=255):
        cv2.circle(pic,tuple(np.rint(p[:2]*[4,6]).astype(int)),max(1,round(r*4*scale)),power,-1,cv2.LINE_AA)
    def line(p,q,r,r2,power=255):
        d=(q-p)[:2]*[4,6]
        off=np.array([-d[1],d[0]])*(4*scale/max(.01,np.linalg.norm(d)))
        a,b=p[:2]*[4,6],q[:2]*[4,6]
        pts=np.rint([a-r*off,a+r*off,b+r2*off,b-r2*off]).astype(np.int32)
        cv2.fillConvexPoly(pic,pts,power,cv2.LINE_AA)
        disk(p,r,power);disk(q,r2,power)
    for side,w in [('r_',202),('l_',240)]:
        p=lambda name:P[side+name]
        line(p('hip'),p('knee'),.105,.064,w)
        line(p('knee'),p('ankle'),.068,.039,w)
        line(.68*p('knee')+.32*p('ankle'),p('ankle'),.07,.036,w)
        line(p('ankle'),p('heel'),.041,.045,w)
        line(p('heel'),p('toe'),.047,.037,w)
        line(p('shoulder'),p('elbow'),.082,.052,w)
        line(p('elbow'),p('wrist'),.057,.035,w)
        line(p('wrist'),P.get(side+'palm',p('wrist')+.33*(p('wrist')-p('elbow'))),.045,.044,w)
    hip,should=P['hip'],P['shoulder']
    waist=.63*hip+.37*should
    line(hip,waist,.158,.132)
    line(waist,should,.132,.153)
    line(P['l_shoulder'],P['r_shoulder'],.096,.096)
    line(should,P['neck'],.102,.076)
    line(P['neck'],P['head'],.068,.086)
    disk(P['head'],.113)
    line(P['head'],P['head']+.31*(P['head']-P['neck'])+np.array([0,.045*scale,0]),.085,.064)
    core=cv2.resize(pic,(135,108),interpolation=cv2.INTER_AREA)/255
    core[dep<P['hip'][2]-.62]=0
    return core,P,scale
def hybrid(shape,joints,scale):
    sigma=np.clip(scale/48,.54,1.08)
    base=.60*blur(shape,2.2*sigma)+.36*blur(shape,5*sigma)
    core=blur(shape,1.1*sigma)
    density=.78*core+.28*blur(core,4*sigma)
    gap=np.maximum(0,blur(shape,2.2*sigma)-core)
    light=base*(1-.31*joints)*np.clip(1-1.75*gap,.4,1)
    sparks=(dice<density**.82*joints*.68)&(joints>.13)
    light+=sparks*(1.12*joints*density**.54)
    return light,sparks

# Door frames in a fixed reference system. The side of each reveal is
# visible until its nearer edge passes the ear. Surfaces occlude runners.
frames=[(5.30,4.46),(8.38,4.34),(10.6,4.48),(14.5,4.31),(17.3,4.48)]
def corridor(C):
    echo,delay,d,gx,gy,gz=room(C)
    ground=np.abs(gy)<1e-5
    seams=(abs(gx/.43-np.round(gx/.43))<.05)|(abs(gz/.43-np.round(gz/.43))<.05)
    echo[ground]*=.079/(.108+.31*seams[ground])
    x,z,yaw,f,y0=C[:5]
    dx=(gx-x)/d
    dz=(gz-z)/d
    dy=(gy-eye(C))/d
    gain=np.zeros_like(X)
    def hit(D,ok,m):
        sel=ok & (D>.04) & (D<d)
        d[sel]=D[sel]
        gain[sel]=m[sel]
    for a,b in frames:
        D=(a-x)/(dx+1e-8)
        side=z+dz*D-b
        ht=eye(C)+dy*D
        edge=np.exp(-(side/.075)**2)
        hit(D,(side>=0)&(side<.68)&(ht>0)&(ht<3.25),.19+edge*.68+.32*(ht<.13)+.24*(abs(side-.28)<.027))
        D=(b-z)/(dz+1e-8)
        u=x+dx*D-a
        ht=eye(C)+dy*D
        hit(D,(u>=0)&(u<.29)&(ht>0)&(ht<3.25),.12+.57*(u<.057)+.28*(u>.24)+.27*(ht<.13))
    select=gain>0
    gx=x+dx*d;gy=eye(C)+dy*d;gz=z+dz*d
    r=np.sqrt((gx-x)**2+(gz-z)**2+(gy-eye(C))**2)
    delay[select]=2*r[select]/343
    echo[select]=gain[select]*np.exp(-r[select]/8)
    return echo,delay,d,gx,gy,gz,gain

scrapes=[(9.18,.99),(9.54,.64),(9.81,.85),(10.54,.38),(11.28,.51),(FREE,.43)]
def overload(t,light,C,shift=0.):
    # A single, spreading white bloom. Losing contrast in the entire
    # acoustic field masks detail even when other sounds are present.
    age=t-RING
    if not 0<=age<1.74:return light
    radius=np.hypot((X-89)*.72,Y-42-shift)
    front=flash(age-.00120*radius,.067,.133,.092)
    haze=front*(1.21+.49*dice)
    wash=np.clip(age/.073,0,1)*np.exp(-max(0,age-.154)/.165)
    ring=np.exp(-((radius-152*age)/12)**2)*flash(age,.036,.17,.105)
    return light*(1-.82*wash)+haze+.30*ring+.27*wash
def door(t,C,age):
    # Far exit, seen at standing height. Footfalls fade beyond the turn.
    a,b,_=project((EXIT,0,4.22),C)
    c,d,_=project((EXIT,2.56,2.26),C)
    delay=(EXIT-C[0])*2/343
    echo=flash(age-delay,.045,.236,.169)
    horiz=np.clip((X-a+1)/1.6,0,1)*np.clip((c+1-X)/1.6,0,1)
    vertical=np.clip((Y-d+1),0,1)*np.clip((b+1-Y),0,1)
    edge=lambda q:np.exp(-(q/.94)**2)+.35*np.exp(-((abs(q)-2.35)/.54)**2)
    frame=(edge(X-a)+edge(X-c))*vertical+(edge(Y-d)+.43*edge(Y-b))*horiz
    return echo*frame*(.55+.63*dice)*(1.2 if t>=19 else .28)
def listen(t,mode=FLOOR,performance=None):
    hits=getattr(performance,"steps",steps)
    view=getattr(performance,"cam",cam)
    C=view(t)
    echo,delay,depth,gx,gy,gz,reveal=corridor(C)
    call=max(c for c in CALL if c<=t)
    age=t-call
    pulse=flash(age-delay,.043,.14,.131)
    power=1.42 if t<4.72 else .82
    light=echo*pulse*(.48+.95*dice)*(dice>.13)*power
    light+=breaking(t,C,(gx,gy,gz))
    contact=max(k*flash(t-u,.027,.126,.176) for u,k in scrapes)
    if getattr(performance,"webbing",False):
        contact=max(contact,.37*flash(t-9.08,.035,.075,.07))
    crack=flash(t-RING,.019,.106,.14)
    step_return=max([0]+[flash(t-a,.035,.082,.12) for a,b,_,_ in hits if b.name=='light' and 9.75<a<RING])
    gesture=max(.92*flash(t-10.64,.055,.142,.183),.97*flash(t-11.25,.045,.28,.109))
    floor=np.abs(gy)<1.e-5
    if mode=='walls':light[floor]=0
    scene=reflections.response(t,C,gx,gy,gz,reveal,hits,hunter,view,mode)
    if t>8.6:
        scene+=echo*(.4+dice)*(.49*contact+1.2*crack+.31*step_return+.29*gesture)
    if mode=='walls':scene[floor]=0
    if mode=='soft':
        gap=np.minimum.reduce([abs(gx-a) for a,b in frames])
        scene+=floor*np.exp(-(gap/.061)**2)*(.12+.6*dice)*np.clip(1.44*pulse+3*scene,0,1)
    if mode=='bare':
        # Patches in the return from rough plaster and scuffed concrete.
        scene[floor]*=1.32
    light+=scene*(.62 if 8.78<t<11.71 else 1.)
    return_steps=max(step_return,gesture)
    if 8.78<t<11.7:light*=.66
    signs=(light>.35)&(dice>.23)
    grain=np.zeros_like(X,dtype=bool)
    for actor in actors[::-1]:
        if t<actor.start:continue
        skin=getattr(performance,'skin',None)
        shape,p,scale=(skin or human)(actor,t,C,depth,performance)
        cover,sack,loop,k=loadpack(actor,t,C,p,scale,suspension=getattr(performance,'rig',rig),webbing=getattr(performance,'webbing',False))
        if actor.name=='light' and 10.45<t<11.74:
            # Preserve the gap between the raised elbow and the head.
            shape=blur(shape,.32)
        feet=np.zeros_like(X)
        step=0.
        for stamp,who,site,i in hits:
            if actor!=who or not 0<=t-stamp<.56:continue
            u,v,d=project(site,C)
            elapsed=t-stamp-math.dist(site,(C[0],eye(C),C[1]))/343
            kick=flash(elapsed,.023,.063,.082)
            step=max(step,kick)
            q=max(4.,scale*.127)
            feet+=kick*(.78*box(u,v,q,q*.47)+.36*box(u,v-2,q*1.75,q))
            r=(gx-site[0])**2+(gz-site[2])**2+gy**2
            if t>9.11:feet*=.30
            light+=kick*(.081+.27*dice)*np.exp(-r/.21)
        if t<CALL[2]:
            light+=feet+.76*step*blur(shape,3.3)
            continue
        strength=flash(age-2*p['hip'][2]/343,.04,.223,.175)
        joints=np.maximum.reduce([box(*p[k][:2],scale*.153,scale*.102) for k in p if k.endswith(('wrist','elbow','knee','toe'))])
        amplitude=(.14*step+.88*strength)*(.95 if actor.name=='heavy' else .88)
        level,grains=hybrid(shape,joints,scale)
        if actor.name=='heavy':
            # Short shadow of the occiput in the return from the upper back.
            u,v,_=.70*p['neck']+.30*p['shoulder']
            shadow=box(u,v,.125*scale,.028*scale)
            level*=1-np.clip((scale-35)/12,0,1)*(.11+.56*shadow)
        if t>=8.60:
            near=actor.name=='heavy'
            if t>14.9 and people[index(t),int(not near),0]>EXIT:continue
            if t<12.54:
                amplitude=.70*strength+.22*step
                amplitude+=contact*(.84 if near else .18)+.78*crack
                if not near:
                    amplitude+=.78*step*(t>9.75)+.84*gesture
                    if 9.96<t<10.19:amplitude*=.37
                if near:amplitude+=.13*return_steps
                if near and t>10.25:amplitude*=.62
                amplitude=min(.94,amplitude)
            else:
                amplitude=min(1.25,1.02*strength+.46*step)
        if t>9.3 and actor.name=='light':
            level*=1-.48*box(*p['neck'][:2],.12*scale,.023*scale)
        if actor.name=='light' and 10.5<t<11.8:
            level=.46*level+.54*blur(shape,.70)
            if performance:level=performance.surface(level,p,scale)
        if t>12.56:
            level=.50*level+.50*blur(shape,.52)
        if skin:
            level,grains,amplitude,feet=performance.response(
                actor,t,C,shape,p,level,grains,amplitude,feet,step,strength)
        level=level*(1-cover)+cover*sack+.57*loop
        silhouette=np.maximum(shape,cover)
        if hasattr(performance,'scatter'):
            level,silhouette,grains=performance.scatter(
                actor,t,p,scale,level,silhouette,grains,step,strength,amplitude,loop)
        light=light*(1-silhouette)+.155*feet+amplitude*level
        grain|=grains&(strength>.2)
    if 9.11<t<12.5:
        light=.90*np.tanh(light/.90)
    if 7.6<=t<12.75:
        U=min(t,FREE)
        target=getattr(performance,'anchor',anchor)(U,view(U))
        hand=(performance.grip if performance else grip).draw(t,C,light,target)
        power=1. if t<8.6 else min(1.,1.12*strength+.94*contact+.45*return_steps+1.12*crack+.84*flash(t-FREE,.065,.23,.115))
        light=light+(hand-light)*(performance.visibility(t,power) if performance else power)
    if 9.54<t<11.14 and getattr(performance,'brace_palm',True):
        light=palm(t,C,power,light,performance)
    if t>13.22:light+=door(t,C,age)
    if t>=RING:
        age=t-RING
        if age>.44:
            light*=1-.90*flash(age-.44,.15,.98,.34)
        light=overload(t,light,C,getattr(performance,'shift',0.))
        signs|=(light>.63)&(dice>.23)
    if t>=19.60:light*=max(0,(19.95-t)/.35)
    return light,np.where(grain|signs,letter,shark_fill(light)),C


@lru_cache(None)
def frame_mask():
    lines,first=inspect.getsourcelines(listen)
    blank=Image.new('RGB',(1080,1296))
    hud=s.frame.decorate(blank,'LISTEN','hearing.py',(first-1,lines))
    mask=np.asarray(hud)[:1296].max(2)>0
    return hud,mask
