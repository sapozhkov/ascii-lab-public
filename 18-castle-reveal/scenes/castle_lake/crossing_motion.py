"""Rotate a skiff and its lanterns, then place them on the lake."""

import numpy as np


def _axes(pose):
    yaw,roll,pitch = pose[3:6]
    a,b = np.cos(yaw),np.sin(yaw)
    c,s = np.cos(roll),np.sin(roll)
    e,f = np.cos(pitch),np.sin(pitch)
    # Rows correspond to local x,y,z after roll, pitch and global yaw.
    return np.float32([[a*c-b*f*s,e*s,-b*c-a*f*s],
                       [-a*s-b*f*c,e*c,b*s-a*f*c],
                       [b*e,f,a*e]])


def _move(local,pose):
    return np.einsum('...j,jk->...k',local,_axes(pose))+pose[:3]
