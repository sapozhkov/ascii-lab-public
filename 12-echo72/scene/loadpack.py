"""Suspended cloth pack. Rounded sections in the moving torso frame."""
from world import *
def relax(u,k):
    q=max(0.,u)*k
    return 1-(1+q)*math.exp(-q)
def rig(a,t,C):
    j=int(a.name=='light')
    _,_,v,ph,ang,lag,bend,db,spin=people[index(t),j]
    p=pose(a,t)
    brace=1-min(1,abs(v)/a.speed)
    if not j: ang+=brace*(.89+.98*bend)
    tug=(relax(t-GRAB-.014,22)-relax(t-FREE,27))*(1-j)
    across=np.array([math.sin(ang),0,math.cos(ang)])
    up=np.asarray(p['shoulder'])-p['hip']
    up/=np.linalg.norm(up)
    back=np.cross(across,up);back/=np.linalg.norm(back)
    across=np.cross(up,back)
    # top stitching remains on shoulders, the bottom lags the chest
    # and swings sideways under the opposing pull on one loop.
    scale=.81 if j else 1.
    body_top=p['shoulder']+.034*up+.131*back
    body_top[1]+=lag*.52
    pull=np.array([C[0],eye(C)-.16,C[1]])-body_top
    pull/=max(.001,np.linalg.norm(pull))
    body_top+=tug*(.031*pull-.013*across)
    axis=(.51 if not j else .472)*up-(.029*spin+.029*db+.015*math.sin(2*math.pi*ph/a.run.stride))*across
    axis/=np.linalg.norm(axis)
    axis*=.475*scale
    # Webbing sewn to the upper panel. Soft loop is lifted before the
    # torso yields. The hand and the visible material share this point.
    seam=body_top-.091*across*scale-.066*axis+.068*back
    loop=seam+.048*up+.022*back+tug*(.092*pull-.021*across+.022*up)
    root=p['shoulder']-.132*across*scale+.008*up
    return body_top,axis,back,across,scale,root,loop,seam,tug
def anchor(t,C):
    return project(rig(actors[0],t,C)[6],C)
def loadpack(a,t,C,P,scale,*,suspension=rig,webbing=False):
    top,axis,n,r,size,root,loop,seam,tug=suspension(a,t,C)
    loc=project(loop,C)
    empty=np.zeros_like(X)
    facing=np.dot(n,np.array([C[0],eye(C),C[1]])-top)
    if facing<-.39 or loc[0]<-50 or loc[0]>184:return empty,empty,empty,loc
    # Half-width, depth, centre offset per section. The upper and
    # lower sections sag differently where the fabric is compressed.
    rows=np.array([0,.043,.123,.228,.36,.414,.55,.66,.785,.888,.957,1.])
    radius=np.array([.058,.111,.143,.153,.154,.145,.152,.163,.167,.151,.117,.065])
    depth=np.array([.033,.072,.097,.113,.105,.097,.110,.126,.130,.114,.092,.030])
    if a.name=='light': radius*=1.03+(.21-rows)*.17;depth*=.9
    angle=np.linspace(0,2*np.pi,23)
    w=rows[:,None];th=angle[None,:]
    grain=.97+.049*np.sin(5*th+2*w)+.026*np.cos(11*th-11*w)
    fold=.017*np.sin(7*th+12*w)*np.exp(-((w-.58)/.35)**2)
    ru=radius[:,None]*np.sin(th)*grain+.012*np.sin(5*w+.16)
    rn=depth[:,None]*np.cos(th)*grain+.027+.025*w+fold
    uv=top-w[...,None]*axis+size*(ru[...,None]*r+rn[...,None]*n)
    uv+=tug*np.exp(-((ru+.09)**2+(w*.49)**2)*139)[...,None]*(loop-seam)*.38
    def proj(q):
        dx,y,dz=q[...,0]-C[0],q[...,1],q[...,2]-C[1]
        d=np.maximum(.15,np.sin(C[2])*dx+np.cos(C[2])*dz)
        return np.stack([68+C[3]*(np.cos(C[2])*dx-np.sin(C[2])*dz)/d,C[4]+.665*C[3]*(eye(C)-y)/d,d],axis=-1)
    xyz=proj(uv)
    xy=np.rint(xyz[:,:,:2]*[4,6]).astype('i')
    picture=np.zeros((648,540),np.uint8)
    # Backscatter varies with surface normal. Creases are broad and soft.
    dr,dc=np.gradient(uv,axis=(0,1))
    normals=np.cross(dr,dc)
    normals/=np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),.000001)
    view=np.array([C[0],eye(C),C[1]])-uv
    view/=np.maximum(np.linalg.norm(view,axis=-1,keepdims=True),.000001)
    side=np.abs((view*normals).sum(-1))
    gain=.31+.27*side+.095*normals[:,:,1]+.08*np.cos(4*th-13*w)
    gain-=.105*np.exp(-((w-.404)/.045)**2)
    polys=np.stack([xy[:-1,:-1],xy[1:,:-1],xy[1:,1:],xy[:-1,1:]],axis=-2).reshape(-1,4,2)
    color=(gain[:-1,:-1]*255).astype('i').flatten()
    for i in np.argsort(xyz[:-1,:-1,2].flatten())[::-1]:
        cv2.fillConvexPoly(picture,polys[i],int(color[i]))
    # A worn seam catches the return on the rounded side. In front view
    # the torso masks the back panel.
    def stroke(path,level,width):
        pts=np.rint(proj(np.asarray(path))[...,:2]*[4,6]).astype('i')
        cv2.polylines(picture,[pts],False,level,max(1,round(scale*width*4)),cv2.LINE_AA)
    stroke(uv[1:10,-4],82,.016)
    stroke(uv[2:8,-5],160,.012)
    stroke(uv[7,15:22],88,.015)
    # Loose fabric flap, side gathers and webbing over the outer panel.
    # Subdue these details in the small figure and when facing away.
    if facing>0 and scale>38:
        lip=uv[5,np.array([18,19,20,21,22,1,2,3,4])].copy()
        lip-=axis*np.linspace(-.04,.025,len(lip))[:,None]
        lip+=.012*n
        stroke(lip,53,.033)
        stroke(lip+.026*axis,175,.015)
        stroke(uv[1:9,3],93,.019)
        stroke(uv[6:10,2],167,.016)
        stroke(uv[6:9,-3],66,.015)
        stroke(uv[7:10,-2],177,.010)
        stroke(uv[9,19:23],117,.011)
        stroke(uv[2:4,-4],184,.014)
    stroke([root,loop,seam,seam-.16*axis],46,.048)
    stroke([root,loop,seam,seam-.16*axis],201,.025)
    stroke([seam-.16*axis,seam-.23*axis],121,.03)
    if webbing and a.name=='heavy' and 8.43<t<12.45:
        # Keep a dark edge where the webbing touches the bright coat.
        path=[root,loop,seam,seam-.16*axis]
        stroke(path,36,.048)
        stroke(path,221,.026)
        stroke(path,125,.009)
    m=cv2.resize((picture>0).astype('f'),(135,108),interpolation=cv2.INTER_AREA)
    field=cv2.resize(picture,(135,108),interpolation=cv2.INTER_AREA)/255
    field=blur(field,.66)
    shade=(field+.24*np.maximum(0,m-blur(m,2)))*(.64+.72*dice)
    return blur(m,.6),shade,empty,loc
