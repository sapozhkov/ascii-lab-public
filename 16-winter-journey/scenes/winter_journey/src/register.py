from weight import *
def wall(t,j,rgba,xside=-1.47):
    o,r,d=c.poses(np.array([t*10-30.58-26.25-j*19.62]),13)[0]
    y,z=np.meshgrid(np.linspace(-8.65,8.65,520),np.linspace(3.55,1.28,69))
    p=o+r*xside+d*y.reshape(-1,1)
    p[:,2]=z.ravel()
    p=np.ascontiguousarray(p,'f')
    lib.project(p,len(p))
    uv=p[:,:2].reshape(*z.shape,2).copy()
    return cv2.remap(rgba,uv,None,cv2.INTER_LINEAR)
