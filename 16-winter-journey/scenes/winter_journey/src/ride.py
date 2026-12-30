import numpy as np,ctypes as ct
lib=ct.CDLL('./travel.dylib')
lib.rig_sample.argtypes=[ct.c_float,np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')]
lib.rig_sample.restype=None
a=np.empty((480,9),'f')
for i,p in enumerate(a):lib.rig_sample(i/24,p)
speed=np.linalg.norm(np.diff(a[:,:3],axis=0),axis=1)*24
dv=np.diff(a[192:336,6:8],axis=0)*225
print('phone max displacement',np.abs(dv).max(0))
for i in range(192,336,4):print(i,np.r_[speed[i],a[i,3:8],a[i,8]*225].round(3))
np.savetxt('travel-path.csv',np.c_[np.arange(122,480),a[122:]],header='frame,x,y,z,yaw,focal_widths,shift,lamp_x,lamp_y,px_per_meter_over_width',fmt='%.7f',delimiter=',')
