"""Mountain, wooded slopes, and the far shore of the peninsula scene."""

from __future__ import annotations

import numpy as np

from .backdrop import _spruce, _terrain_mesh
from .model import GRASS, Scene


def _crest(camera, outline, depth):
    return np.asarray([camera.at_depth(pixel, depth) for pixel in outline]).T


def _mountain(scene: Scene, rng: np.random.Generator, outline=None):
    rear = 440.
    outline = outline or (
        (-105, 642), (0, 638), (122, 664), (230, 639), (329, 615),
        (391, 593), (440, 565), (481, 551), (498, 531), (524, 528),
        (559, 521), (584, 504), (606, 493), (622, 492), (644, 481),
        (660, 483), (683, 470), (697, 474), (716, 482), (740, 489),
        (764, 500), (784, 499), (812, 507), (834, 514), (858, 517),
        (884, 527), (913, 532), (934, 525), (968, 541), (1017, 543),
        (1063, 553), (1190, 564),
    )
    crest_x, _, crest_z = _crest(scene.camera, outline, rear)
    summit_x, _, apex = scene.camera.at_depth(min(outline,key=lambda point: point[1]), rear)
    x = np.linspace(crest_x[0], crest_x[-1], 207)
    summit_column = np.abs(x-summit_x).argmin()
    down = np.linspace(0., 1., 68)[:, None]
    xx = x + rng.uniform(-1.08, 1.08, (len(down), len(x)))
    xx[0, summit_column] = summit_x
    down = down + rng.uniform(-.0037, .0037, xx.shape)*np.sin(np.pi*down)
    yy = rear - 281.*down
    summit = np.interp(xx, crest_x, crest_z)
    summit += .46*np.sin(xx*.62) + .49*np.sin(xx*.27)
    summit[0, summit_column] = apex
    summit_mask = np.clip((summit+10.)/(apex+10.), .17, 1.)

    # The pale upper buttress runs diagonally down the left slope.
    spine = xx - (summit_x - 121.*down + 20.*down**2)
    gully = xx - (summit_x + 13. - 86.*down)
    east = xx - (summit_x + 14. + 33.*down)
    rib = np.exp(-((spine+7.)/14.)**2) - .77*np.exp(-((spine-11.)/9.)**2)
    relief = (8.8*rib - 4.1*np.exp(-(gully/7.)**2) + 5.4*np.exp(-(east/8.)**2)
              + 2.8*np.sin(xx*.127 + down*10.5) + 1.5*np.sin(xx*.309 + down*31.))
    grain = .52*np.sin(xx*.89-down*91.) + .48*np.sin(xx*1.98+down*101.)
    zz = (-32. + (summit + 32.)*(1.-down)**1.43
          + (relief*summit_mask + grain)*np.sin(np.pi*down)**.57)
    points = np.stack((xx, yy, zz), axis=-1)

    exposed = .77 - 2.8*down + .24*rib + .09*np.sin(xx*.156-down*52.)
    exposed += .87*np.exp(-((spine+13.)/18.)**2 - ((down-.29)/.26)**2)
    exposed += .34*np.exp(-((east+2.)/28.)**2 - ((down-.18)/.22)**2)
    exposed = np.clip(exposed, 0., 1.)*summit_mask
    shade = rng.normal(0., 4.7, xx.shape) + 5.6*np.sin(xx*1.56+down*109.)
    warm = .75*np.exp(-((east+11.)/3.1)**2 - (down/.21)**2)
    warm += .27*np.exp(-((east-15.)/5.4)**2 - ((down-.115)/.16)**2)
    forest, rock = np.array((49., 72., 96.)), np.array((155., 157., 172.))
    colors = forest + exposed[..., None]*(rock-forest) + shade[..., None]
    colors += warm[..., None]*(71., 47., 18.)
    material = (colors[:-1, :-1]+colors[1:, 1:])/2.
    return _terrain_mesh(points[::-1], material[::-1])


def _wooded_ridge(scene: Scene, outline, near, rear, albedo, rng):
    crest_x, _, crest_z = _crest(scene.camera, outline, rear)
    x = np.linspace(crest_x[0], crest_x[-1], 159)
    rise = np.linspace(0., 1., 28)[:, None]
    xx = x + rng.uniform(-.36, .36, (len(rise), len(x)))
    yy = np.broadcast_to(near+(rear-near)*rise, xx.shape)
    ridge = np.interp(xx, crest_x, crest_z)
    ridge += .33*np.sin(xx*.55) + .31*np.sin(xx*1.63) + .19*np.sin(xx*4.1)
    zz = -17. + (ridge+17.)*rise**1.13
    zz += (.96*np.sin(xx*.31 + 6.*rise)
           + .36*np.sin(xx*1.52 - 23.*rise))*np.sin(np.pi*rise)
    dapple = (2.7*np.sin(xx*1.43 + 33.*rise) + 2.9*np.cos(xx*.18 - rise*12.)
              + rng.normal(0., 4.4, xx.shape))
    material = np.asarray(albedo) + (dapple[:-1, :-1]+dapple[1:, 1:])[..., None]/2.
    return _terrain_mesh(np.stack((xx, yy, zz), axis=-1), material)


def _shore_edge(camera, pixels):
    # Keep the front row on land and let the right stand recede behind the house.
    shore_ys = (823., 824., 824., 822., 822.)
    near = np.interp(pixels, (-170., 0., 172., 320., 469.),
                     [camera.on_plane((0., row), 0.)[1] for row in shore_ys])
    distance = np.interp(pixels, (-130., 0., 170., 320., 473., 563., 678., 832., 999., 1220.),
                         (.027, .027, .027, .028, .033, .51, 2.05, 3.55, 2.60, 1.97))
    return near + distance + .012*np.sin(pixels*.081) + .009*np.sin(pixels*.23)


def _forest_floor(scene: Scene):
    pixels = np.linspace(-130., 1220., 145)
    edge = _shore_edge(scene.camera, pixels)
    direction = np.array([scene.camera.at_depth((px, 823.4), 1.)[0] for px in pixels])
    layer = np.linspace(0., 1., 31)[:, None]**1.8
    extension = np.interp(pixels, (-130., 440., 1100.), (23., 26., 59.))
    extension += 1.65*np.sin(pixels*.035) + 1.23*np.cos(pixels*.014)
    y = edge + layer*extension
    x = direction*y
    turf = np.maximum(scene.ground_height(x, y), 0.)
    z = turf + .057 + .029*(1.-np.exp(-3.*layer))*np.sin(x*.51-y*.71)**2
    noise = 3.1*np.sin(x*.60 + y*.52) + 2.*np.sin(x*1.70 - y*.71)
    material = np.array((26., 45., 40.)) + layer[:-1, :, None]**1.8*(23., 26., 33.)
    material = material + noise[:-1, :-1, None]
    return _terrain_mesh(np.stack((x, y, z), axis=-1), material)


def _trees(scene: Scene, rng: np.random.Generator):
    silhouette = (
        (-85, 683), (0, 662), (115, 710), (224, 705), (360, 699),
        (441, 683), (514, 670), (584, 668), (645, 644), (705, 613),
        (751, 598), (800, 567), (856, 563), (908, 524), (950, 509),
        (995, 496), (1053, 469), (1140, 470),
    )
    crest_x, crest_y = np.asarray(silhouette).T
    triangles, materials = [], []
    for count, gaps, skyline_bias, whorls in (
        (89, (9., 18.), 1., 6),
        (97, (5.5, 12.), 17., 6),
        (91, (2.6, 7.), 36., 7),
        (82, (.40, 3.3), 57., 6),
    ):
        for px in np.linspace(-88., 1168., count)+rng.uniform(-7., 7., count):
            edge = _shore_edge(scene.camera, px)
            deeper_right = np.clip((px-565.)/490., 0., 1.)
            y = edge + rng.uniform(*gaps)*(1.+.78*deeper_right)
            top = np.interp(px, crest_x, crest_y) + skyline_bias + rng.normal(0., 12.)
            x, _, z = scene.camera.at_depth((px, top), y)
            height = np.clip(z-GRASS, 1.46, 14.)
            width = rng.uniform(.135, .211)
            _spruce(np.array((x, y, GRASS)), height, width, whorls, rng, triangles, materials)

    for px, py, y, radius in (
        (66, 684, 24.5, .17), (352, 668, 28., .20), (521, 654, 29.8, .19),
        (586, 643, 30., .18), (631, 650, 30.5, .19), (690, 608, 31., .183),
        (714, 586, 35.5, .168), (751, 576, 37., .177), (816, 560, 37., .174),
        (840, 544, 36.8, .170), (898, 530, 32.5, .174), (942, 468, 32., .169),
        (997, 465, 34.8, .156), (1049, 444, 36.5, .165), (1081, 440, 32., .166),
    ):
        x, _, top = scene.camera.at_depth((px, py), y)
        _spruce(np.array((x, y, GRASS)), top-GRASS, radius, 11, rng, triangles, materials)
    return np.asarray(triangles), np.asarray(materials)


def peninsula_backdrop(scene: Scene):
    """Return triangles, RGB albedos, and emission for the peninsula landscape."""
    rng = np.random.default_rng(34702)
    farther = (
        (-130, 638), (65, 666), (230, 664), (346, 639), (455, 650), (542, 680),
        (654, 650), (749, 631), (835, 591), (957, 549), (1120, 537), (1210, 546),
    )
    nearer = (
        (-130, 677), (100, 703), (268, 690), (355, 703), (462, 728), (554, 714),
        (643, 700), (730, 658), (816, 626), (900, 593), (1010, 569), (1210, 562),
    )
    meshes = (_mountain(scene, rng),
              _wooded_ridge(scene, farther, 116., 223., (60., 82., 104.), rng),
              _wooded_ridge(scene, nearer, 60., 132., (45., 65., 80.), rng),
              _forest_floor(scene), _trees(scene, rng))
    triangles = np.concatenate([shape for shape, _ in meshes]).astype(np.float32)
    color = np.concatenate([material for _, material in meshes])
    return triangles, np.clip(color, 0., 255.).astype(np.float32), np.zeros(len(color), np.float32)
