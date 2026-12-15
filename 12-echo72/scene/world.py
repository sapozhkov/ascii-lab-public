"""Chase and contact in metres and seconds."""
import start as base
from start import *
END=20.
GRAB=9.18
RING=11.80
FREE=11.90
EXIT=29.8
CALL=base.CALL+[8.61,9.94,11.02,13.36,14.38,15.65,16.79,19.04]
hunter=base.hunter+[8.78,9.08,9.39,9.76,12.13,12.58]
dt=1/HZ
def index(t):return min(round(END*HZ),max(0,round(t*HZ)))
def dynamics():
    # x,z,speed, travel clock, orientation, pack displacement, torso twist and compression
    people=np.zeros((index(END)+1,2,9))
    camtrack=np.zeros((len(people),8))
    C=base.cam(8.6)
    x,z,yaw,f,hor,vx,vz,y=C
    vrot=vy=vh=0.
    for j,a in enumerate(actors):
        px,pz=a.x0,a.z
        v=a.speed;phase=ang=spin=bend=db=0.
        lift=dl=0.
        for i,P in enumerate(people[:,j]):
            t=i*dt
            if t<a.start:continue
            if t<=8.6:
                phase=t-a.start
                px=a.x0+phase*v
            else:
                if j:
                    # Move ahead, stop, come back on the right and sprint away together.
                    target=a.speed if t<9.36 or t>=12.55 else (-2.24 if 9.86<t<10.59 else 0.)
                    force=clamp((target-v)*8.4,-5.9,6.8)
                    v+=force*dt
                    pz+=clamp(((2.53 if t<12.35 else 2.69)-pz)*4,-1.,1.)*dt
                    face=(math.pi if t<10.50 else 3.51) if 9.46<t<11.92 else (2*math.pi if t>=11.92 else 0.)
                else:
                    # Strap arrests the load. Opposed shoulder torques rock the upper body.
                    target=a.speed if t<GRAB+.065 or t>=FREE+.39 else 0.
                    v+=dt*clamp((target-v)*11,-5.7,5.6)
                    face=0.
                    pull=0.
                    for time,direction in [(9.285,1),(9.76,-1),(10.26,1),(11.84,-1)]:
                        if 0<t-time<.155:pull+=direction*math.sin(math.pi*(t-time)/.155)
                    db+=(51*pull-88*bend-10*db)*dt
                    bend+=dt*db
                px+=v*dt
                phase+=abs(v)*dt/a.speed
                spin+=dt*(55*(face-ang)-12*spin)
                ang+=dt*spin
            top=a.run.pose(phase)['shoulder'][1]
            if not lift:lift=top
            dl+=dt*((top-lift)*510-23*dl)
            lift+=dt*dl
            P[:]=px,pz,v,phase,ang,lift-top,bend,db,spin
    # Pursuer closes to an arm's length. Release causes recoil, a bracing step and a brief disorientation.
    for i,row in enumerate(camtrack):
        t=i*dt
        if t<=8.60:row[:]=base.cam(t);continue
        (hx,hz,speed,_,_,_,lean,rate,_),other=people[i]
        if t<FREE:
            gap=hx-x
            vx+=dt*clamp(58*(gap-.81)+12*(speed-vx),-8.2,4.6)
            vz+=dt*clamp(46*(hz-.18-z)-11*vz,-6.,7.3)
            aim=math.atan2(gap,hz-z)
            if t<GRAB:aim+=.025
            if 9.69<t<RING:aim+=min(.384,max(.0,(t-9.69)*.62))
            if t>RING+.035:aim-=.12
            if t>GRAB:aim+=lean*.30
            target=1.50-.18*abs(lean)
            vy+=dt*(135*(target-y)-12*vy)
            for hit in hunter[9:13]:
                if 0<t-hit<.075:vy-=dt*5.4
            f+=dt*(max(92.,min(158.,102*gap))-f)*6.
            horizon=42+6*max(0,1-speed/3.28)-((y-1.255)*f*.665)/max(.71,gap)-lean*29
        else:
            # A short lateral flinch with weight on the feet. The arm
            # unloads, the torso bends and regains its vertical support.
            since=t-FREE
            if i==index(FREE):vx-=1.59;vy+=.65;vrot-=.85;vh=235.
            vx+=dt*min(max(0,-vx*4),3.8 if since>.27 else .68)
            vz*=1-4*dt
            desired=1.56 if since<.12 else (1.105 if since<1.01 else 1.535)
            vy+=dt*(86*(desired-y)-12.5*vy)
            aim=1.20 if since<.93 else math.atan2(max(hx-x,1),3.24-z)
            horizon=76 if since<.17 else (5 if since<.91 else 49-min(19,44/max(1,hx-x)))
            f+=dt*((117 if since<1 else 174)-f)*2.92
        x+=dt*vx;z+=dt*vz;y=max(.26,y+dt*vy)
        vrot+=dt*clamp(91*(aim-yaw)-14*vrot,-35,35)
        yaw+=vrot*dt
        vh+=dt*(96*(horizon-hor)-16*vh)
        hor+=vh*dt
        row[:]=x,z,yaw,f,hor,vx,vz,y
    return people,camtrack
people,TRACK=dynamics()
def cam(t):return TRACK[index(t)]
def pose(a,t,*,gesture06=True):
    if t<=8.60:return a.pose(t)
    j=int(a.name=='light')
    px,pz,v,phase,ang,_,bend,db,spin=people[index(t),j]
    src=a.pose(phase+a.start)
    x0=a.x0+phase*a.speed
    out={}
    effort=min(1,abs(v)/a.speed)
    brace=(1-effort)
    turn=ang+(0 if j else brace*(.89+.98*bend))
    for k,(x0p,y,z0p) in src.items():
        limb=k.split('_')[-1]
        torso=limb in ('head','neck','shoulder','elbow','wrist')
        theta=turn if torso else ang
        x=x0p-x0;z=z0p-a.z
        if torso:
            if limb=='head':y+=.096*brace
            elif limb=='neck':y+=.05*brace
        if torso and not j:
            # Raise the near elbow, rotate shoulders back against the pull.
            if limb in ('elbow','wrist'):
                side=1 if k.startswith('l') else -1
                tx=.16 if limb=='elbow' else -.105
                ty=1.2 if limb=='elbow' else 1.41
                x=x*effort+brace*(tx+.15*side+.18*bend)
                y=y*effort+brace*(ty-.18*side-.28*bend)
                z+=brace*(.21 if limb=='elbow' else .285)*(-side)
            else:
                x-=brace*.145
            y+=brace*(.062-.24*abs(bend))
        elif not torso and limb!='hip':
            side=1 if k.startswith('l') else -1
            x=x*effort+brace*(.19*side+dict(knee=.12,toe=.18).get(limb,0))
            y=y*effort+brace*dict(knee=.43,ankle=.078,toe=0,heel=.013)[limb]
        dx=math.cos(theta)*x+math.sin(theta)*z
        dz=-math.sin(theta)*x+math.cos(theta)*z
        out[k]=np.array([px+dx,y,pz+dz])
    if j and gesture06 and 10.16<t<12.38:
        # Keep the returning shoulder clear in screen space. Two damped
        # joints follow the gesture. There is no visible prop in this shot.
        from resist import gesture
        gesture(t,out)
    if not j and 9.54<t<11.14:
        from resist import resistance
        w=resistance(t)
        sh=out['l_shoulder']
        el=sh+np.array([-.112,-.221,-.198])
        angle=.67+.34*bend
        vec=np.array([-math.cos(angle),math.sin(angle),.35+1.15*bend])
        out['l_elbow']+=w*(el-out['l_elbow'])
        out['l_wrist']+=w*(el+.273*vec/np.linalg.norm(vec)-out['l_wrist'])
    return out
steps=list(base.steps)
for j,a in enumerate(actors):
    old_i=0
    for i,v in enumerate(people[:,j,3]):
        k=int(v/a.run.step+1e-6)
        if i>index(8.6) and k>old_i:
            t=i/HZ
            steps.append((t,a,pose(a,t)['l_toe' if k%2==0 else 'r_toe'],k))
        old_i=k
for mark in (10.25,10.68,11.18):
    steps.append((mark,actors[1],pose(actors[1],mark)["r_toe"],round(mark*3)))
steps.sort(key=lambda r:r[0])
