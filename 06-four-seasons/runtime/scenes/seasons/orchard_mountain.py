"""Rock buttresses of the Old Orchard skyline and strokes along their faces."""

import cv2
import numpy as np

from .backdrop import _terrain_mesh
from .orchard_ink import OrchardSceneryInk
from .peninsula_backdrop import _mountain
from .world import DISTANCE, u8


# The left shoulder, secondary summit, saddle and highest summit share one crest.
CREST = (
    (-125,562),(45,556),(221,531),(357,519),(445,499),(510,478),
    (574,455),(625,439),(660,416),(695,405),(726,389),(758,383),
    (782,365),(810,349),(834,346),(853,355),(865,355),(883,342),
    (902,328),(916,328),(931,333),(947,342),(965,349),(982,363),(1008,372),
    (1035,389),(1064,395),(1111,382),(1210,399),
)

STUDY_RIDGES = {
    'single': (
        (440., ((-160,635),(380,570),(555,520),(658,454),(725,422),
                (791,363),(826,347),(845,337),(866,343),(884,363),(921,414),(983,450),
                (1067,463),(1250,514))),
    ),
    'twin': (
        (580., ((-160,650),(380,568),(526,492),(605,455),(653,416),
                (680,400),(694,391),(714,396),(730,415),(773,472),
                (835,511),(1000,583),(1250,652))),
        (420., ((-160,745),(545,700),(714,591),(792,486),(843,457),
                (897,393),(927,372),(945,345),(964,330),(978,333),
                (991,345),(1004,351),(1022,377),(1055,410),
                (1114,449),(1250,503))),
    ),
    'twin-close': (
        (580., ((-160,575),(65,555),(245,534),(409,511),(545,480),
                (644,437),(710,411),(755,386),(782,368),(808,353),
                (823,353),(840,367),(863,392),(890,422),(964,478),
                (1065,542),(1250,622))),
        (420., ((-160,744),(545,660),(690,552),(770,474),(823,416),
                (850,389),(876,374),(899,349),(917,332),(932,330),
                (950,337),(967,350),(995,368),(1035,384),(1070,397),
                (1117,395),(1250,425))),
    ),
}


def mountain_mesh(scene, rng, outline):
    # Start with the original triangulation and scree. This preserves the
    # random stream used for the adjoining forest after this mesh is built.
    faces, scree = _mountain(scene,rng,outline)
    rear = 440.
    near = 159.
    ridge = np.array([scene.camera.at_depth(p,rear) for p in outline])
    x,y,z = np.moveaxis(faces,-1,0)
    down = (rear-y)/(rear-near)
    height = np.interp(x,ridge[:,0],ridge[:,2])
    peak_x = scene.camera.at_depth((909,328),rear)[0]
    shoulder_x = scene.camera.at_depth((824,347),rear)[0]
    ridge_height = -35. + (height+35.)*(1.-down)**1.52

    # A spine descends towards the camera and left from each summit.
    # Both widen at the foot. Between them a gully drains into the lower woods.
    spine = x-(peak_x-198.*down+29.*down**2+4.*np.sin(11.*down)*down)
    shoulder = x-(shoulder_x-224.*down+52.*down**2)
    east = x-(peak_x-68.*down+136.*down**2)
    main = np.exp(-np.sqrt((spine/(10.+20.*down))**2+.21))
    second = np.exp(-np.sqrt((shoulder/(8.+20.*down))**2+.21))
    outer = np.exp(-np.sqrt((east/(8.+18.*down))**2+.27))
    gully = np.exp(-((spine+15.+10.*down)/(9.+14.*down))**2)
    envelope = np.sin(np.pi*down)**.86
    folds = 34.*main + 22.*second + 16.*outer - 10.*gully
    faces[...,2] = .10*z + .90*ridge_height + envelope*folds
    # The lower foot retains the dark colour of scrub-covered rock.
    exposed = np.clip(1.19-1.95*down.mean(axis=1),0.,1.)
    hue = (np.array((43.,60.,70.)) +
           exposed[:,None]*np.array((93.,87.,78.)))
    stone = .89*hue+.11*scree
    return faces,stone


def mountain_shade(triangles, albedo, direction):
    normal = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-9)
    sun = np.maximum(np.sum(normal*direction,axis=1),0.)
    diffuse = np.array((.29,.36,.46)) + sun[:,None]*np.array((1.10,.98,.80))
    depth = triangles[:, :, 1].mean(axis=1)
    haze = (1.-np.exp(-depth*.00062))[:,None]
    return u8(albedo*diffuse*(1.-haze)+np.array((94.,120.,151.))*haze)


def _study_mass(camera, rear, outline):
    crest = np.array([camera.at_depth(point,rear) for point in outline])
    peak = crest[np.argmin(np.array(outline)[:,1]),0]
    x,down = np.meshgrid(np.linspace(crest[0,0],crest[-1,0],225),np.linspace(0.,1.,77))
    y = rear-(rear-159.)*down
    sweep = (rear-159.)*.28*down
    shoulder = np.interp(x+sweep,crest[:,0],crest[:,2])
    base = -32.+(shoulder+32.)*(1.-down)**1.38
    # Two broad slopes meet at the buttress. The minor folds die out at the crest.
    across = x-(peak-sweep)
    width = 12.+33.*down
    buttress = 38.*np.exp(-np.sqrt((across/width)**2+.09))
    folds = 2.1*np.sin(.108*across+3.2*down)+1.6*np.cos(.046*across-7.5*down)
    z = base+(buttress+folds)*np.sin(np.pi*down)**.9
    exposed = np.clip((z-12.)/65.,0.,1.)
    exposed = exposed*exposed*(3.-2.*exposed)
    at_air = np.clip((rear-420.)/160.,0.,1.)
    grit = 2.4*np.sin(.27*x+.17*y)+1.6*np.cos(.19*x-.05*y)
    stone = ((69.,81.,97.)+exposed[...,None]*np.array((110.,102.,93.))
             +at_air*np.array((4.,7.,14.))+grit[...,None])
    return _terrain_mesh(np.stack((x,y,z),axis=-1)[::-1],
                         (.5*(stone[:-1,:-1]+stone[1:,1:]))[::-1])


def study_mountain_mesh(scene, rng, outline, *, profile):
    # Keep the original random stream for the two wooded ridges below.
    _mountain(scene,rng,outline)
    masses = [_study_mass(scene.camera,depth,crest) for depth,crest in STUDY_RIDGES[profile]]
    return tuple(np.concatenate(parts) for parts in zip(*masses))


class MountainInk(OrchardSceneryInk):
    def set_mountain_mask(self, mask):
        self.mountain_mask = mask

    def __call__(self, rgb, tags, firs, waves, fruit, coverage):
        # Sunlit grey rock can pass the foliage colour test.
        return super().__call__(rgb,tags,firs & ~self.mountain_mask,waves,fruit,coverage)

    def texture(self, choose, glyphs, tags, light, locked, firs, waves):
        glyphs,compact = super().texture(choose,glyphs,tags,light,locked,firs,waves)
        stone = self.mountain_mask & (tags==DISTANCE) & ~locked
        # A stroke is tangent to the local edge of a lit or shaded rock face.
        field = cv2.GaussianBlur(light,(0,0),.60)
        gy,gx = np.gradient(field)
        dash = np.where(gx*gy>0,ord('/'),ord('\\'))
        dash = np.where(np.abs(gx)>2.5*np.abs(gy),ord('|'),dash)
        dash = np.where(np.abs(gy)>3.*np.abs(gx),ord('-'),dash)
        letters = np.where(light>.36,choose('rnvakt'),choose(' .cvsin'))
        marks = np.where((np.hypot(gx,gy)>.018) & (choose('sssL')!=ord('L')),dash,letters)
        return np.where(stone,marks,glyphs),compact

    def levels(self, target, separation, tags, light, waves):
        target,separation = super().levels(target,separation,tags,light,waves)
        stone = self.mountain_mask & (tags==DISTANCE)
        return target,np.where(stone,.12+.05*light,separation)
