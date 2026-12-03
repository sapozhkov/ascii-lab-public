"""Interpolate measured silhouette anchors."""
import csv
from pathlib import Path

import numpy as np


SCENE = Path(__file__).resolve().parents[1]
ANNOTATION_SIZE = np.array([200., 356.])
SIZE = np.array([436, 779])


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def extremity_anchors():
    anchors={int(row['frame']):row for row in rows(SCENE/'tracking/silhouette-anchors.csv')}
    details={}
    for row in rows(SCENE/'tracking/silhouette-details.csv'):
        cluster=details.setdefault(int(row['frame']),{})
        cluster[row['point']] = (np.array([float(row['x']),float(row['y'])])*SIZE/ANNOTATION_SIZE) if row['x'] else None
        if row['point']=='upper_tip':
            cluster['explicit_upper']=True
    return anchors,details


def seeds(frame, anchors, details):
    left = frame//4*4
    right = min(left+4,208)
    result = {}
    for name in ('bill','lower_tip','upper_tip','fork','cut'):
        key = name+'_x'
        a,b = anchors[left],anchors[right]
        if a[key] and (frame==left or b[key]):
            u=(frame-left)/4
            x=np.array([float(a[key]),float(a[name+'_y'])])
            y=np.array([float(b[key]),float(b[name+'_y'])]) if frame!=left else x
            result[name]=((1-u)*x+u*y)*SIZE/ANNOTATION_SIZE
        else:
            result[name]=None
    for name, override in details.get(frame,{}).items():
        result[name]=override
    return result
