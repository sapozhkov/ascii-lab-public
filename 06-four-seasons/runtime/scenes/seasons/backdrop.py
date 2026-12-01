"""Limestone ridges and spruce stands in the autumn scene's world coordinates."""

from __future__ import annotations

from math import tau

import numpy as np

from .model import GRASS, Scene


def _terrain_mesh(points, material):
    left = points[:-1, :-1]
    right = points[:-1, 1:]
    rear_left = points[1:, :-1]
    rear_right = points[1:, 1:]
    triangles = np.stack((
        np.stack((left, right, rear_left), axis=-2),
        np.stack((right, rear_right, rear_left), axis=-2),
    ), axis=2).reshape(-1, 3, 3)
    color = np.repeat(material.reshape(-1, 3), 2, axis=0)
    return triangles, color


def _mountain(scene: Scene, rng: np.random.Generator):
    rear = scene.mountain[0][1]
    # The left shoulder, shallow saddle, and narrow high summit are landmarks
    # on one continuous face. The smaller steps on the right are outcrops.
    outline = (
        (-90, 570), (0, 587), (154, 634), (240, 645), (460, 572),
        (647, 465), (694, 451), (728, 437), (773, 416), (811, 401),
        (831, 400), (854, 405), (874, 403), (905, 390), (922, 392),
        (946, 400), (964, 404), (979, 404), (1004, 416),
        (1029, 425), (1048, 427), (1067, 432), (1110, 447), (1194, 480),
    )
    crest = np.array([scene.camera.at_depth(pixel, rear) for pixel in outline])
    x = np.linspace(crest[0, 0], crest[-1, 0], 221)
    depth = np.linspace(0., 1., 68)[:, None]
    xx = x + rng.uniform(-1., 1., (len(depth), len(x)))
    down = depth + rng.uniform(-.0045, .0045, xx.shape)*np.sin(np.pi*depth)
    yy = rear - 282.*down
    peak = np.interp(xx, crest[:, 0], crest[:, 2])
    peak += .66*np.sin(xx*.227) + .36*np.sin(xx*.63) + .32*np.sin(xx*1.43)

    spur = xx - (111. - 158.*down + 28.*down**2)
    central = xx - (137. - 92.*down + 26.*down**2)
    crest_ledge = xx - (140. + 13.*down - 26.*down**2)
    rib = np.exp(-((spur+3.)/13.)**2) - .65*np.exp(-((spur-12.)/8.)**2)
    gullies = (
        8.6*rib - 5.8*np.exp(-(central/6.5)**2)
        + 6.3*np.exp(-(crest_ledge/7.)**2)*(1.-down)
        + 2.6*np.sin(xx*.115 + down*10.9)
        + 1.9*np.sin(xx*.271 + down*18.7)
    )
    rock_scale = np.clip((xx + 46.)/103., .23, 1.)
    fractures = .68*np.sin(xx*.78 - down*84.) + .41*np.sin(xx*1.67 + down*118.)
    shape = (-17. + (peak + 17.)*(1. - down)**1.52
             + (gullies*rock_scale + fractures)*np.sin(np.pi*down)**.57)
    points = np.stack((xx, yy, shape), axis=-1)

    strata = np.sin(xx*.165 - down*43. + 1.8*np.sin(xx*.029))
    scree = .88 - down*2.9 + .22*rib + .12*strata
    scree += .83*np.exp(-((spur+10.)/13.)**2 - ((down-.30)/.24)**2)
    cliff = np.exp(-((xx - (119. - 73.*down))/13.)**2 - ((down-.43)/.10)**2)
    scree = np.clip(scree + .53*cliff, 0., 1.) * rock_scale
    stone = np.array((151., 154., 165.))
    pine = np.array((44., 63., 79.))
    dapple = 7.*np.sin(xx*.91+down*201.)*np.sin(xx*.43 - down*83.)
    dapple += 4.9*np.sin(xx*1.95 - down*126.) + rng.normal(0., 3.6, xx.shape)
    sunlit = .80*np.exp(-((crest_ledge-1.)/2.6)**2 - (down/.24)**2)
    color = pine + scree[..., None]*(stone-pine) + dapple[..., None]
    color += sunlit[..., None]*(69., 44., 13.)
    material = (color[:-1, :-1] + color[1:, 1:])/2.
    return _terrain_mesh(points[::-1], material[::-1])


def _foothill(scene: Scene, rng: np.random.Generator):
    crest = np.array([scene.camera.at_depth(pixel, 155.) for pixel in (
        (-95, 610), (32, 641), (167, 633), (312, 663), (524, 662),
        (634, 655), (722, 627), (811, 603), (890, 583), (990, 570),
        (1069, 558), (1180, 565),
    )])
    x = np.linspace(crest[0, 0], crest[-1, 0], 155)
    ridge = np.interp(x, crest[:, 0], crest[:, 2])
    ridge += .37*np.sin(x*.49) + .31*np.sin(x*1.8) + .18*np.sin(x*4.5)
    backward = np.linspace(0, 1, 25)[:, None]
    xx = np.broadcast_to(x, (len(backward), len(x))).copy()
    yy = np.broadcast_to(80. + 75.*backward, xx.shape).copy()
    zz = -13. + (ridge+13.)*backward**1.20
    zz += (.90*np.sin(xx*.16 + 6.*backward)
           + .41*np.sin(xx*1.28 - 22.*backward))*np.sin(np.pi*backward)
    center = (xx[:-1, :-1] + xx[1:, 1:])/2.
    swale = 3.9*np.sin(center*.21 + 3.*backward[:-1])
    dapple = 6.*np.sin(center*1.44 + 33.*backward[:-1]) + rng.normal(0., 2.5, center.shape)
    material = np.array((42., 57., 65.)) + (swale+dapple)[..., None]
    return _terrain_mesh(np.stack((xx, yy, zz), axis=-1), material)


def _forest_floor(scene):
    boundary = np.array(((-140, 823), (0, 826), (160, 829), (310, 832),
                         (400, 830), (560, 824), (640, 823), (720, 819),
                         (840, 817), (945, 817), (1000, 820), (1080, 817), (1220, 816)))
    px = np.linspace(boundary[0,0], boundary[-1,0], 123)
    py = np.interp(px, *boundary.T)+.9*np.sin(px*.13)+.5*np.sin(px*.37)
    edge_x, edge, _ = np.array([scene.camera.on_plane(point, GRASS+.06)
                                for point in zip(px,py)]).T
    direction = edge_x/edge
    distance = np.linspace(0., 1., 17)[:, None]
    hillside = np.clip((direction+.04)/.47, 0., 1.)
    extent = 28. + 32.*hillside + 2.7*np.sin(direction*43.)
    y = edge + distance*extent
    x = direction*y
    shade = 2.6*np.sin(x*.66 + y*.20) + 1.75*np.sin(x*2.4 - y*.87)
    z = GRASS + .043 + .039*np.sin(x*.48 - y*.63)**2
    # Dark litter gives way to the cool, hazy shadows of the deeper stands.
    leaf_litter = np.array((27., 42., 36.)) + distance[:-1, :, None]**1.5*(19., 22., 33.)
    leaf_litter = leaf_litter + shade[:-1, :-1, None]
    return _terrain_mesh(np.stack((x, y, z), axis=-1), leaf_litter)


def _spruce(origin, height, width, whorl_count, rng, triangles, materials):
    lean = np.array((*rng.uniform(-.024, .024, 2), 0.)) * height
    foliage = np.array((33., 48., 43.)) + rng.uniform(-5., 9.)
    foliage += np.array((11., 8., -4.))*rng.uniform(0., 1.)
    rotation = rng.uniform(0., tau)
    vertical = np.array((0., 0., height))

    def axis(level):
        return origin + (lean+vertical)*level

    # The slim trunk is partly visible between clusters of needles.
    angles = rotation + np.arange(4)*tau/4
    radial = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(4)))
    feet = origin + radial * (height * .011)
    trunk_tops = axis(.84) + radial * (height * .003)
    for i in range(4):
        j = (i+1) % 4
        triangles.extend(((feet[i], feet[j], trunk_tops[i]),
                          (feet[j], trunk_tops[j], trunk_tops[i]),
                          (trunk_tops[i], trunk_tops[j], axis(1.))))
        materials.extend(((61., 56., 46.), (54., 50., 43.), foliage-4.))

    # The shadowed inner needles cluster around the trunk at uneven heights.
    inner_levels = (.13, .37, .63, .84)
    inner_widths = (.43, .49, .34, .16)
    layers = [axis(level) + radial * (height*width*radius) for level, radius
              in zip(inner_levels, inner_widths)]
    for lower, upper in zip(layers, layers[1:]):
        for i in range(4):
            j = (i+1) % 4
            triangles.extend(((lower[i], lower[j], upper[i]), (lower[j], upper[j], upper[i])))
            materials.extend((foliage-4., foliage-7.))
    for i in range(4):
        j = (i+1) % 4
        triangles.append((layers[-1][i], layers[-1][j], axis(.96)))
        materials.append(foliage-4.)

    # Each bough dips and then turns up toward the light. The outer forks
    # leave the silhouette open between whorls and break up their edges.
    levels = np.linspace(rng.uniform(.12, .20), .953, whorl_count)
    levels += rng.uniform(-.022, .022, len(levels))
    branch_count = 4 if whorl_count >= 9 else 3
    for k, level in enumerate(levels):
        phase = rotation + k*2.399963 + rng.uniform(-.29, .29)
        arm = height*width*(1.-level)**.69
        root = axis(level + .024)
        for i in range(branch_count):
            angle = phase + (i + rng.uniform(-.25, .25))*tau/branch_count
            radial = np.array((np.cos(angle), np.sin(angle), 0.))
            side = np.array((-radial[1], radial[0], 0.))
            reach = arm*rng.uniform(.62, 1.36)
            droop = rng.uniform(.10, .26)*reach*max(.35, 1.-level)
            bend = axis(level) + .49*reach*radial
            bend -= vertical*(droop/height)
            end = axis(level + rng.uniform(-.035, .033)) + reach*radial
            left = bend - side*reach*rng.uniform(.21, .42) - vertical*.017
            right = bend + side*reach*rng.uniform(.24, .45) - vertical*.012
            crest = bend + vertical*(.040*(1.-level)**.64)
            under = bend - vertical*(.032*(1.-level)**.45)
            shade = foliage + rng.uniform(-6., 9.)
            triangles.extend(((root, left, crest), (root, crest, right),
                              (left, end, crest), (crest, end, right),
                              (left, under, end), (end, under, right)))
            materials.extend((shade-5., shade, shade+5., shade+2., shade-9., shade-11.))
            for side_point, sign in ((left, -1.), (right, 1.)):
                tip = (side_point + radial*reach*rng.uniform(.13, .42)
                       + sign*side*reach*rng.uniform(.05, .36) + vertical*.025)
                needle = np.array((12., 10., 4.))*rng.uniform(.1, 1.)
                if sign < 0:
                    triangles.append((side_point, tip, crest))
                else:
                    triangles.append((crest, tip, side_point))
                materials.append(shade+needle)
            if whorl_count >= 9:
                for span, sign in ((.66, -1.), (.81, 1.), (.90, -1.)):
                    twig = crest + (end-crest)*span
                    tip = (twig + .16*reach*radial
                           + sign*reach*rng.uniform(.15, .37)*side + vertical*.016)
                    heel = twig - reach*.14*radial - vertical*.012
                    if sign < 0:
                        triangles.append((heel, tip, twig))
                    else:
                        triangles.append((heel, twig, tip))
                    materials.append(shade+rng.uniform(4., 13.))


def _forest(scene: Scene, rng: np.random.Generator):
    silhouette = np.array((
        (-60, 711), (0, 700), (98, 703), (235, 723), (385, 688), (525, 703),
        (638, 650), (710, 622), (776, 590), (842, 558), (904, 548),
        (962, 529), (1015, 510), (1052, 536), (1120, 522),
    ))
    triangles = []
    materials = []
    # The belts stagger across the valley. The nearer trees carry visible
    # branches, while taller, farther pines define the rising skyline.
    for count, left_range, right_range, skyline_bias, layers in (
        (78, (28., 35.), (47., 72.), 7., 6),
        (75, (23., 29.), (35., 52.), 29., 7),
        (79, (20.3, 24.5), (26., 37.), 46., 7),
        (65, (19.7, 23.), (22., 31.), 72., 6),
    ):
        for px in np.linspace(-67., scene.camera.width+67., count):
            px += rng.uniform(-10., 10.)
            hillside = np.clip((px - 500.) / 490., 0., 1.)
            near, far = np.array(left_range) + hillside*(np.array(right_range)-left_range)
            y = rng.uniform(near, far)
            # Keep the trees immediately around the cabin behind its roof.
            clearing = np.exp(-((px-863.)/192.)**6)
            y += np.maximum(25.5-y, 0.)*clearing
            projected_top = np.interp(px, silhouette[:, 0], silhouette[:, 1])
            projected_top += skyline_bias + rng.normal(0., 12.)
            x, _, top = scene.camera.at_depth((px, projected_top), y)
            height = np.clip(top-GRASS, 1.45, 14.)
            width = rng.uniform(.165, .238)
            _spruce(np.array((x, y, GRASS)), height, width, layers, rng, triangles, materials)

    # Individual leaders rise above the stands in front of the rock face.
    for px, py, y, width in (
        (55, 675, 28., .20), (648, 633, 29., .22), (695, 615, 42., .23),
        (735, 601, 41., .22), (821, 565, 38., .19), (862, 541, 35., .20),
        (920, 526, 37., .19), (963, 503, 34., .195), (1016, 461, 27., .207),
        (1072, 501, 30., .20),
    ):
        x, _, top = scene.camera.at_depth((px, py), y)
        _spruce(np.array((x, y, GRASS)), top-GRASS, width, 14, rng, triangles, materials)
    return np.asarray(triangles), np.asarray(materials)


def backdrop_mesh(scene: Scene):
    """Return world-space triangles, RGB albedos, and zero emission."""
    rng = np.random.default_rng(10918)
    parts = (_mountain(scene, rng), _foothill(scene, rng), _forest_floor(scene), _forest(scene, rng))
    triangles = np.concatenate(tuple(part[0] for part in parts)).astype(np.float32)
    albedo = np.clip(np.concatenate(tuple(part[1] for part in parts)), 0, 255).astype(np.float32)
    return triangles, albedo, np.zeros(len(triangles), dtype=np.float32)
