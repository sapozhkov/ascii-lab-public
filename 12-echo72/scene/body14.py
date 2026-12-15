"""14. Articulated, clothed runners in the listener's acoustic field.
All shapes are built in metres, with the original +X forward convention.
"""
import ctypes as ct
import math
from pathlib import Path
import subprocess
import numpy as np
import cv2
import world as w
import elbow12
from study import blur, box, dice
from acting import unit, response as rise

SRC=Path(__file__).resolve().parent
OUT=SRC/'__pycache__'
UP=np.array([0.,1.,0.])
ANGLE=np.linspace(0,2*np.pi,21)[None,:,None]
CS,SN=np.cos(ANGLE),np.sin(ANGLE)


def rasterizer():
    lib=OUT/'mesh.dylib'
    if not lib.exists() or lib.stat().st_mtime<(SRC/'mesh.cpp').stat().st_mtime:
        OUT.mkdir(exist_ok=True,parents=True)
        subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',SRC/'mesh.cpp','-o',lib],check=True)
    draw=ct.CDLL(str(lib)).draw
    arr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    draw.argtypes=[arr,ct.c_int,ct.c_int,arr,arr,ct.c_int,ct.c_int]
    draw.restype=None
    return draw


draw=rasterizer()


def swing(actor):
    """Damped response of gaze, shoulder bank and loose hair to the stride and arrest."""
    light=actor.name=='light'
    q=np.zeros(5)
    dq=q.copy()
    k=np.array([16.,19.,21.,14.,16.])
    states=np.zeros((len(w.people),5))
    for i in range(w.index(actor.start)+1,w.index(17.5)):
        t=i/w.HZ
        speed,phase,yaw,_,bend,twist,spin=w.people[i,int(light),2:]
        acc=(speed-w.people[i-1,int(light),2])*w.HZ
        legs=actor.run.pose(phase)
        stride=(legs['l_knee'][0]-legs['r_knee'][0])/actor.height
        run=min(1.,abs(speed)/actor.speed)
        # A loose gaze stabilises the head over the chest. The returning
        # runner looks towards the caught runner before completing her pivot.
        look=(.87*(9.39<t<9.84)-.28*(10.38<t<11.84)+.67*(11.85<t<12.28)
              if light else 1.03*(w.GRAB<t<10.49)+.52*(10.49<=t<w.FREE))
        bank=run*stride*(.53 if light else .39)
        pitch=-.023*acc+.56*bend
        goal=np.array([look,bank,pitch,-.055*spin-.018*dq[0],.15*run+.018*acc+.54*abs(stride)])
        dq+=w.dt*(k*k*(goal-q)-1.55*k*dq)
        q+=w.dt*dq
        states[i]=q
    return states


class Mesh:
    """Rasterise profiled rings, storing visibility and acoustic return separately."""
    def __init__(self,C):
        self.C=C
        self.eye=np.array([C[0],C[7],C[1]])
        self.reaching=set()
        self.parts=[]
        self.ids=[]

    def coat(self,centres,xaxis,zaxis,rx,rz,power,rough=.0):
        x=CS*np.asarray(xaxis).reshape(-1,1,3)
        z=SN*np.asarray(zaxis).reshape(-1,1,3)
        steps=np.arange(len(centres))[:,None,None]
        fold=1+rough*(np.sin(5*ANGLE+steps*.65)+.45*np.cos(9*ANGLE-steps*1.7))
        xyz=centres[:,None,:]+fold*(x*rx[:,None,None]+z*rz[:,None,None])
        self.parts.append((xyz,np.broadcast_to(x+z,xyz.shape),np.broadcast_to(np.asarray(power).reshape(-1,1,1),xyz[:,:,:1].shape)*fold))
        self.ids.append(len(centres))

    def limb(self,p,q,across,profile,size=1.,ratio=1.,rough=.018):
        d=q-p
        axis=unit(d)
        side=unit(np.cross(axis,across))
        if np.linalg.norm(side)<.1:side=unit(np.cross(axis,UP))
        across=np.cross(side,axis)
        u,r,g=np.asarray(profile).T
        self.coat(p+u[:,None]*d,across,side,r*size,r*size*ratio,g,rough)

    def raster(self,dep):
        xyz,norm,gain=map(np.concatenate,zip(*self.parts))
        vec=xyz-self.eye
        c,s=math.cos(self.C[2]),math.sin(self.C[2])
        dx,dy,dz=np.moveaxis(vec,-1,0)
        depth=np.maximum(.13,s*dx+c*dz)
        x=68+self.C[3]*(c*dx-s*dz)/depth
        y=self.C[4]-.665*self.C[3]*dy/depth
        # Broadside response plus stronger scattering at a silhouette.
        mu=np.abs(np.sum(norm*vec,axis=-1))/np.maximum(.1,np.linalg.norm(vec,axis=-1))
        shade=(.21+.64*mu**2+.64*(1-mu)**3)*gain[:,:,0]
        shade*=np.clip(.93+.29*norm[:,:,1]+.22*(c*norm[:,:,0]-s*norm[:,:,2]),.45,1.32)
        # Encode the moving forearm in the visibility channel, so that
        # acoustic contrast follows the visible surface, even in overlap.
        tag=np.ones_like(depth)
        for part in self.reaching:
            start=sum(self.ids[:part])
            tag[start:start+self.ids[part]]=2.
        v=np.stack([4*x-.5,6*y-.5,1/depth,shade,tag,depth],-1).astype('f')
        buf=np.zeros((648,540),'f')
        pix=np.zeros((648,540,3),'f')
        i=0
        for n in self.ids:
            draw(v[i:i+n],v.shape[1],n,pix,buf,540,648)
            i+=n
        self.sleeve=cv2.resize((pix[:,:,1]>1.5).astype('f'),(135,108),interpolation=cv2.INTER_AREA)
        pix[:,:,1]=np.minimum(1.,pix[:,:,1])
        echo,mask,z=cv2.split(cv2.resize(pix,(135,108),interpolation=cv2.INTER_AREA))
        hidden=z>dep*mask+.01
        echo[hidden]=mask[hidden]=0
        # The edge response falls behind an occluding sleeve or leg.
        mid=z/np.maximum(.001,mask)
        far=cv2.erode(np.where(mask>.25,mid,100.),np.ones((3,3),'uint8'))
        echo*=1-.56*np.clip((mid-far-.035)/.09,0,1)
        return mask,echo


THIGH=[(-.16,.016,.7),(-.07,.086,.8),(.12,.105,.98),(.37,.096,1),(.58,.082,.87),(.82,.069,.99),(.92,.073,.75),(1,.063,1.13),(1.09,.042,.84),(1.13,.005,.7)]
CALF=[(-.11,.015,.8),(0,.063,.99),(.14,.066,1.05),(.32,.073,1.1),(.54,.061,.91),(.77,.049,.99),(.84,.055,.7),(.9,.053,1.12),(1.04,.045,.8),(1.09,.01,.7)]
SLEEVE=[(-.23,.012,.77),(-.14,.062,.82),(.04,.085,1),(.22,.083,1.04),(.52,.072,.96),(.72,.066,.85),(.79,.074,1.16),(.88,.064,.72),(1,.054,1.08),(1.13,.031,.84),(1.16,.01,.63)]
FORE=[(-.12,.013,.9),(0,.054,1),(.24,.058,1.05),(.55,.047,1.12),(.92,.033,.91),(1.06,.031,1),(1.1,.01,.8)]
HAND=[(-.18,.014,.7),(.10,.035,.89),(.55,.049,1.2),(.9,.045,1.12),(1.16,.028,.9),(1.24,.012,.7)]
BOOT=[(-.12,.007,.7),(-.055,.047,.89),(.16,.061,.96),(.35,.057,.83),(.56,.049,1.13),(.79,.047,1.2),(.95,.039,.82),(1.07,.012,.7)]


def sculpt(actor,p,C,state):
    m=Mesh(C)
    light=actor.name=='light'
    size=actor.height/1.78
    look,bank,pitch,sway,bounce=state
    hip,shoulder=p['hip'],p['shoulder']
    axis=unit(shoulder-hip)
    across=unit(p['r_shoulder']-p['l_shoulder'])
    pelvic=unit(p['r_hip']-p['l_hip'])
    front=unit(np.cross(axis,across))
    # Jacket, relaxed hem, ribcage, shoulder caps and raised collar.
    h,b,d,g=np.array([[-.20,.045,.066,.69],[-.11,.176,.13,.72],[.02,.187,.137,.99],
        [.065,.188,.14,.67],[.12,.174,.128,.93],[.27,.162,.116,.92],[.44,.163,.127,.82],
        [.70,.198,.143,.99],[.89,.222,.134,1.05],[.99,.218,.109,.97],[1.06,.155,.091,.82],
        [1.115,.095,.081,.66],[1.13,.084,.076,1.15],[1.15,.043,.04,.62]]).T
    u=np.clip(h,0,1)[:,None]
    side=(1-u)*pelvic+u*across
    forward=np.cross(axis,side)
    side=np.cross(forward,axis)
    for arr in (side,forward):arr/=np.maximum(.01,np.linalg.norm(arr,axis=1)[:,None])
    mid=hip+h[:,None]*(shoulder-hip)+.021*np.sin(np.pi*u)*front
    m.coat(mid,side,forward,b*size*(1-.09*light*u[:,0]),d*size,g,.034)
    # The head has a jaw, occiput, a darker textured crown and separate neck.
    face=unit(np.cross(UP,across))
    right=unit(np.cross(face,UP))
    face=math.cos(look)*face-math.sin(look)*right
    right=np.cross(face,UP)
    up=unit(UP+(.12+pitch)*face)
    face=np.cross(up,right)
    head=p['head']
    m.limb(shoulder,head,right,[(0,.08,.54),(.46,.064,.47),(.84,.058,.68),(1,.05,.7)],size)
    # High collar opens at the throat. Chamfered edge catches the return.
    collar=shoulder-.028*front
    m.limb(collar,collar+.088*size*axis,across,[(0,.118,.48),(.71,.102,.58),(.88,.101,1.23),(1,.091,.56)],size,.91)
    h,b,d,chin,g=np.array([[-.112,.025,.038,.047,.69],[-.091,.062,.07,.035,.88],
        [-.05,.081,.092,.018,.96],[-.012,.088,.105,.003,.81],[.014,.088,.107,-.005,1.02],
        [.046,.092,.108,-.009,.68],[.081,.085,.097,-.01,.84],[.112,.057,.067,-.012,.98],[.126,.007,.01,-.01,.85]]).T
    hair=.95 if light else 1
    m.coat(head+size*(h[:,None]*up+chin[:,None]*face),right,face,b*size*hair,d*size,g,.041)
    nose=head+size*(.102*face+.001*up)
    m.limb(nose-.031*size*up+.018*size*face,nose+.045*size*up-.008*size*face,
           right,[(0,.014,.8),(.25,.02,1.04),(1,.008,.68)],size)
    if not light:
        # Profile breaks up the jaw and back of the head in a glance.
        m.limb(head+size*(.054*face-.123*up),head+size*(.036*face-.038*up),right,
               [(0,.034,.8),(.3,.058,.66),(.83,.074,.78),(1,.064,.83)],size,1.01,.08)
        m.coat(head+size*(h[4:,None]*up+(chin[4:,None]-.008)*face),right,face,
               1.06*b[4:]*size,1.06*d[4:]*size,np.array([.57,.73,.66,.83,.91]),.09)
    for sign in (-1,1):
        ear=head+size*(sign*.083*right-.009*face)
        m.limb(ear-.032*size*up,ear+.027*size*up,face,[(0,.005,.69),(.38,.019,1.2),(.72,.018,1),(1,.003,.62)],size,.66)
    if light:
        root=head-.082*face+.027*up
        tail=unit(-.66*face-.82*UP+(.43+sway)*right-bounce*face)
        m.limb(root,root+.171*tail,right,[(0,.023,.77),(.18,.042,1.09),(.33,.034,.7),(.55,.048,1.17),(.94,.029,.93),(1,.01,.6)],1,.97,.079)
    for key in ('l_','r_'):
        hip,knee,ankle,heel,toe,sh,el,wr=[p[key+k] for k in ('hip','knee','ankle','heel','toe','shoulder','elbow','wrist')]
        fore=unit(wr-el)
        hand=p.get(key+'palm',wr+.085*size*fore)
        m.limb(hip,knee,pelvic,THIGH,size*(1-.055*light),1.07)
        m.limb(knee,ankle,pelvic,CALF,size*(1-.06*light),1.03)
        m.limb(heel+.059*size*UP,toe+.033*size*UP,pelvic,BOOT,size,.86)
        m.limb(sh,el,across,SLEEVE,size*(1-.11*light),.98)
        if light and key=='r_':m.reaching.update((len(m.ids),len(m.ids)+1))
        m.limb(el,wr,across,FORE,size*(1-.1*light))
        m.limb(wr,hand,across,HAND,size,.75)
    return m


class Performance:
    shift=0.
    def cam(self,t):
        c=elbow12.cam(t).copy()
        c[4]+=self.shift
        return c

    def anchor(self,t,C):
        return elbow12.anchor(t,C)

    def displacement(self,a,t,p):
        if not self.dynamic:return np.zeros(3)
        chord=np.asarray(p['shoulder'])-p['hip']
        return .278*a.height*unit(chord)-chord

    def rig(self,a,t,C):
        top,axis,n,r,size,root,loop,seam,tug=elbow12.rig(a,t,C)
        delta=self.displacement(a,t,self.motion.pose(a,t))
        # A lifting loop is held in the palm while the loaded bag drops.
        return top+delta,axis,n,r,size,root+delta,loop,seam+delta,tug

    @property
    def grip(self):
        return self

    def draw(self,t,C,light,anchor):
        # Project the same 3D hand through both vertical film gates.
        import grip08, hold11
        def solve(t,C,a):
            normal=a.copy()
            normal[1]-=self.shift
            return hold11.solve(t,elbow12.cam(t),normal)
        return grip08.draw(t,C,light,anchor,solve=solve)

    surface=staticmethod(elbow12.surface)
    visibility=staticmethod(elbow12.visibility)
    brace_palm=False
    webbing=True

    def __init__(self,dynamic):
        self.dynamic=dynamic
        if dynamic:
            import stance14
            self.motion=stance14
        else:self.motion=elbow12
        self.states={a.name:swing(a) for a in w.actors}

    def pose(self,a,t):
        p={k:np.asarray(v,dtype=float).copy() for k,v in self.motion.pose(a,t).items()}
        look,bank,pitch,_,_=self.states[a.name][w.index(t)]
        delta=self.displacement(a,t,p)
        for name in p:
            if name.endswith(('shoulder','wrist','elbow','palm')):p[name]+=delta
        sh=p['shoulder']
        across=unit(p['r_shoulder']-p['l_shoulder'])
        f=unit(np.cross(UP,across))
        if self.dynamic:
            # Scapular roll driven by the running legs. Each forearm follows
            # the corresponding shoulder. The sewn loop stays on the pack.
            for k,sign in [('l_',-1),('r_',1)]:
                offset=sign*.18*bank*UP
                for name in ('shoulder','elbow','wrist','palm'):
                    if k+name in p:p[k+name]+=offset
                outward=sign*across
                d=p[k+'elbow']-p[k+'shoulder']
                lower=p[k+'wrist']-p[k+'elbow']
                strength=min(1.,abs(w.people[w.index(t),int(a.name=='light'),2])/a.speed)
                # Keep the returning forearm folded when the elbow is
                # furthest back. Only use this drive in the running cycle.
                running=strength
                if a.name=='heavy':
                    running*=1-rise(t,8.42,19)+rise(t,12.45,11)
                else:
                    running*=1-rise(t,9.18,16)+rise(t,12.39,11)
                sweep=running*(.039+max(0.,-d@f)*.24)
                p[k+'elbow']=p[k+'shoulder']+np.linalg.norm(d)*unit(d+sweep*outward)
                upper=unit(p[k+'elbow']-p[k+'shoulder'])
                normal=unit(lower-.92*sweep*outward)
                angle=math.acos(np.clip(normal@upper,-1,1))
                angle+=running*(1.53+.29*(upper@f)-angle)*.87
                plane=unit(normal-(normal@upper)*upper)
                direction=math.cos(angle)*upper+math.sin(angle)*plane
                delta=p[k+'elbow']+np.linalg.norm(lower)*direction-p[k+'wrist']
                p[k+'wrist']+=delta
                if k+'palm' in p:p[k+'palm']+=delta
        if not self.dynamic:look=pitch=0.
        neck=unit(.7*UP+.30*unit(sh-p['hip'])+.10*f)
        aim=math.cos(look)*f-math.sin(look)*across
        target=unit(neck+(.25+pitch)*aim)
        p['neck']=sh+.052*a.height*neck
        p['head']=sh+.123*a.height*target
        return p

    def skin(self,a,t,C,dep,performance):
        p=self.pose(a,t)
        state=self.states[a.name][w.index(t)].copy()
        if not self.dynamic:state[0]=state[3]=0
        mesh=sculpt(a,p,C,state)
        mask,self.echo=mesh.raster(dep)
        points={k:w.project(v,C) for k,v in p.items()}
        self.sleeve=mesh.sleeve
        self.points=p
        return mask,points,C[3]/points['hip'][2]*a.height/1.78

    def response(self,a,t,C,shape,p,level,grains,amp,feet,step,strength):
        # The cloth and limbs are never self-luminous. Each return keeps
        # the sound envelope and gains a narrow silhouette at grazing angles.
        edge=np.maximum(0,shape-blur(shape,1.32))
        echo=self.echo*(.82+.36*dice)+1.24*edge
        level=.12*level+.88*echo
        if a.name=='light' and 10.25<t<11.8:
            level*=.92
            if self.dynamic:
                # The moving forearm occults the more distant head and ribs.
                # At the edge of the occluder the weaker return recedes.
                front=np.clip((p['head'][2]-p['r_wrist'][2]-.025)/.18,0.,1.)
                arm=self.sleeve
                shadow=np.clip(3.4*(blur(arm,1.82)-arm),0.,1.)
                level=level*(1-.70*front*shadow)+.39*front*arm
                grains=grains & (front*arm<.3)
        if t<8.6:
            amp=max(amp,.53*step+.81*strength)
        # Footprint from the heel to the toe rather than a bright dot
        # on a leg. Cover the near boot too in the extra bottom rows.
        if 9.1<t<11.8:
            for key in ('l_toe','r_toe'):
                x,y,z=p[key]
                contact=np.clip(1-self.points[key][1]/.056,0,1)
                hx,hy,_=p[key[0]+'_heel']
                wide=min(12.,C[3]*.132/z)
                footprint=np.maximum(box(x,y,wide,1.03),box(hx,hy,wide,1.16))
                feet=feet+contact*amp*footprint*(1.65+2.25*dice)
        return level,grains&(shape>.4),min(amp,1.24),feet
