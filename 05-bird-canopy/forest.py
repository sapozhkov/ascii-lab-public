"""Build the broadleaf forest, directional gaps and close upper crowns."""

from math import tau

import numpy as np

import flight as motion
from flight import FPS, VERTICAL_TANGENT


_SUN_SLOPE = np.array((-.34, .28)) / .90


_CAMERA_HEIGHT = 1.65


_SUN_CLEARANCE = .53


_BARK = np.array((.089, .067, .049))


_LEAF_COLORS = np.array((
    (.091, .134, .033),
    (.066, .111, .025),
    (.112, .144, .038),
    (.053, .090, .028),
    (.121, .160, .043),
))


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _sample_line(points):
    """Interpolate the branch joints with one intermediate center per span."""
    p = np.asarray(points, dtype=float)
    tangents = np.vstack((p[1] - p[0], .5 * (p[2:] - p[:-2]), p[-1] - p[-2]))
    line = np.empty((2 * len(p) - 1, 3))
    line[::2] = p
    line[1::2] = .5 * (p[:-1] + p[1:]) + .125 * (tangents[:-1] - tangents[1:])
    return line


def _tube(mesh, points, base, tip, rng, sides=7, smooth=True, *,
          check_sun=True, sun_corridor=None):
    line = _sample_line(points) if smooth else np.asarray(points, dtype=float)
    theta = np.arange(sides) * tau / sides
    spin = rng.uniform(0, tau)
    roughness = rng.uniform(.78, 1.20, sides)
    strips = rng.uniform(.68, 1.28, (sides, 1))
    tint = _BARK * rng.uniform((.80, .83, .87), (1.10, 1.16, 1.29))
    radii = tip + (base - tip) * (1. - np.linspace(0, 1, len(line))) ** .95
    rings = []
    tangent = _unit(line[1] - line[0])
    pole = (0., 0., 1.) if abs(tangent[2]) < .8 else (0., 1., 0.)
    transverse = _unit(np.cross(tangent, pole))
    for index, (center, radius) in enumerate(zip(line, radii)):
        tangent = _unit(line[min(index + 1, len(line) - 1)] - line[max(index - 1, 0)])
        transverse = _unit(transverse - np.dot(transverse, tangent) * tangent)
        normal = np.cross(tangent, transverse)
        angle = theta + spin + .13 * np.sin(.85 * index + spin)
        sections = np.cos(angle)[:, None] * transverse + np.sin(angle)[:, None] * normal
        relief = roughness * (1. + .06 * np.cos(theta * 3. + .9 * index + spin))
        rings.append(center + radius * relief[:, None] * sections)

    rings = np.asarray(rings)
    lower = rings[:-1]
    upper = rings[1:]
    lower_next = np.roll(lower, -1, axis=1)
    upper_next = np.roll(upper, -1, axis=1)
    triangles = np.stack((lower, lower_next, upper, lower_next, upper_next, upper), axis=2)
    color = tint * strips * rng.uniform(.83, 1.12, (len(line) - 1, sides, 1))
    _add_faces(mesh, triangles.reshape(-1, 3, 3), np.repeat(color.reshape(-1, 3), 2, axis=0), 0.,
               check_sun=check_sun, sun_corridor=sun_corridor)


def _limb(mesh, points, radius, rng, nearby, *, sun_corridor=None):
    _tube(mesh, points, radius, .009, rng, sides=9 if nearby else 7, sun_corridor=sun_corridor)
    starts = points[1:] if nearby else points[2:]
    direction = _unit(points[-1] - points[0])
    side = _unit(np.cross(direction, (0., 0., 1.)))
    for index, joint in enumerate(starts):
        for sign in ((-1, 1) if index == len(starts) - 1 else ((-1) ** index,)):
            reach = rng.uniform(.66, 1.37) if nearby else rng.uniform(1.02, 1.67)
            fork = _unit(.49 * direction + sign * side + (0., 0., rng.uniform(.14, .72)))
            elbow = joint + .54 * reach * fork + rng.normal(0, .08, 3)
            end = joint + reach * fork + rng.normal(0, .14, 3)
            _tube(mesh, (joint, elbow, end), radius * rng.uniform(.19, .30), .006, rng,
                  sides=5, smooth=False, sun_corridor=sun_corridor)
            origins = (elbow, .44 * elbow + .56 * end, end) if nearby else (elbow, end)
            for origin in origins:
                shoot = _unit(.47 * fork + rng.normal(0, (.56, .56, .30)))
                tip = origin + shoot * rng.uniform(.37, .90)
                _tube(mesh, (origin, tip), .014, .003, rng, sides=3, smooth=False,
                      sun_corridor=sun_corridor)
                _leaves(mesh, origin, tip, rng, nearby, sun_corridor=sun_corridor)


def _background_tree(mesh, x, y, height, radius, azimuth, rng, *, sun_corridor=None, lower_limb_reach=1.):
    lean = rng.uniform(-1.0, 1.0, 2)
    levels = np.array((0., .18, .36, .52, .64, .75, .88, 1.))
    points = np.empty((len(levels), 3))
    points[:, :2] = (x, y) + levels[:, None] * lean + rng.normal(0, .20, (len(levels), 2))
    points[:, 2] = levels * height - .15
    _tube(mesh, points, radius, .032, rng, sides=8, sun_corridor=sun_corridor)
    for index in range(3):
        joint = points[3 + index]
        angle = azimuth + 2.24 * index + rng.uniform(-.31, .31)
        direction = np.array((np.cos(angle), np.sin(angle), rng.uniform(.16, .55)))
        spread = height * rng.uniform(.17, .24)
        elbow = joint + .45 * spread * direction + rng.normal(0, .14, 3)
        end = joint + spread * direction + rng.normal(0, .28, 3)
        if index == 0 and lower_limb_reach != 1.:
            elbow = joint + (elbow - joint) * lower_limb_reach
            end = joint + (end - joint) * lower_limb_reach
        _limb(mesh, np.array((joint, elbow, .48 * elbow + .52 * end, end)), .34 * radius, rng,
              nearby=False, sun_corridor=sun_corridor)


def _crown_ridge(mesh, anchor, height, radius, joints, rng, *, sun_corridor=None):
    joints = np.array(joints)
    joints[:, 2] += height
    joints[:, :2] += (joints[:, 2:3] - _CAMERA_HEIGHT) * _SUN_SLOPE
    line = np.vstack((anchor, joints))
    _tube(mesh, line, radius, .012, rng, sides=8, sun_corridor=sun_corridor)
    for index, (start, joint) in enumerate(zip(line, joints)):
        along = _unit(joint - start)
        lateral = _unit(np.cross(along, (0., 0., 1.)))
        branch_radius = .044 * (1. - .47 * index / len(joints))
        for sign, fraction in ((-1, .55), (1, .73), (-1, .90), (1, 1.)):
            foot = start + fraction * (joint - start)
            axis = _unit(sign * lateral + .43 * along + (0., 0., rng.uniform(-.52, .53)))
            reach = rng.uniform(.49, 1.04)
            tip = foot + reach * axis
            elbow = foot + .47 * reach * axis + rng.normal(0, .09, 3)
            _tube(mesh, (foot, elbow, tip), branch_radius, .003, rng, sides=4, smooth=False,
                  sun_corridor=sun_corridor)
            _leaves(mesh, elbow, tip, rng, nearby=False, crown=True, sun_corridor=sun_corridor)


def _leaves(mesh, twig_start, twig_end, rng, nearby, crown=False, scale=1., *, sun_corridor=None):
    if crown:
        count = rng.integers(45, 61)
        spread = (.42, .45, .22)
        median_length = .49
    elif nearby:
        count = rng.integers(11, 20)
        spread = (.27, .29, .17)
        median_length = .33
    else:
        count = rng.integers(9, 15)
        spread = (.39, .42, .24)
        median_length = .38
    frac = rng.beta(2.3, 1.8, (count, 1))
    center = twig_start + frac * (twig_end - twig_start)
    center += rng.normal(0, spread, (count, 3)) * scale
    heading = rng.uniform(0, tau, count)
    length = rng.lognormal(np.log(median_length), .30, count).clip(.11, .77 if crown else .66)[:, None] * scale
    axis = np.column_stack((np.cos(heading), np.sin(heading), rng.uniform(-.86, .61, count)))
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    side = np.column_stack((-np.sin(heading), np.cos(heading), np.zeros(count)))
    normal = np.cross(axis, side)
    roll = rng.uniform(-.94, .94, (count, 1))
    side = np.cos(roll) * side + np.sin(roll) * normal
    width = length * rng.uniform(.19, .34, (count, 1))
    base = center - .48 * length * axis
    tip = center + .52 * length * axis - .12 * length * normal
    midrib = center + .10 * length * normal
    left = center + width * side + length * rng.uniform(-.10, .10, (count, 1)) * axis
    right = center - width * side + length * rng.uniform(-.10, .10, (count, 1)) * axis
    if nearby:
        vertices = (base, midrib, left, left, midrib, tip, tip, midrib, right, right, midrib, base)
    else:
        vertices = (base, tip, left, base, right, tip)
    faces_per_leaf = len(vertices) // 3
    leaves = np.stack(vertices, axis=1)
    colors = _LEAF_COLORS[rng.integers(0, len(_LEAF_COLORS), count)] * rng.uniform(.68, 1.25, (count, 1))
    transmission = rng.uniform(.08, .24, count)

    # Keep whole leaves at the boundary of the protected direct-sun corridor.
    clear = (sun_corridor or _outside_sun_corridor)(leaves)
    colors = np.repeat(colors[clear], faces_per_leaf, axis=0)
    transmission = np.repeat(transmission[clear], faces_per_leaf)
    _add_faces(mesh, leaves[clear].reshape(-1, 3, 3), colors, transmission, check_sun=False)


def _outside_sun_corridor(vertices):
    xy = vertices[..., :2] - (vertices[..., 2:3] - _CAMERA_HEIGHT) * _SUN_SLOPE
    return (np.any(xy.min(axis=1) > _SUN_CLEARANCE, axis=1)
            | np.any(xy.max(axis=1) < -_SUN_CLEARANCE, axis=1)
            | (vertices[..., 2].max(axis=1) <= _CAMERA_HEIGHT - .04))


def _add_faces(mesh, vertices, colors, transmission, check_sun=True, *, sun_corridor=None):
    rows = np.column_stack((vertices.reshape(-1, 9), colors, np.broadcast_to(transmission, len(vertices))))
    mesh.append(rows[(sun_corridor or _outside_sun_corridor)(vertices)] if check_sun else rows)


_RIGHT = (
    (1.12, .86, 5.7), (1.055, .59, 6.5), (1.046, .37, 7.35),
    (1.010, .23, 8.3), (1.085, .09, 10.1), (1.13, -.04, 11.5),
)


_OVERHEAD = (
    _RIGHT[3], (.895, .164, 8.1), (.804, .152, 8.45), (.736, .202, 8.9),
    (.637, .217, 9.2), (.569, .239, 9.8), (.485, .216, 9.35),
    (.406, .185, 9.7), (.366, .143, 9.95),
)


_LEFT = (
    (-.023, 1.02, 9.2), (-.041, .88, 8.9), (-.034, .729, 8.7), (.027, .623, 8.55),
    (-.028, .493, 9.25), (-.093, .352, 10.45), (-.115, .211, 11.8),
)


_LEFT_UPPER = (
    (-.30, .68, 8.8), (-.178, .467, 9.4), (-.111, .318, 9.7),
    (-.018, .235, 10.55), (.034, .150, 11.2), (.045, -.025, 12.1),
)


_RIGHT_MIDDLE = (
    (1.145, 1.02, 15.5), (1.006, .833, 14.4), (.917, .679, 13.6),
    (.900, .566, 13.8), (.939, .449, 14.5), (1.04, .386, 15.25),
)


_LOWER = (
    (.64, 1.14, 20.15), (.606, .948, 18.0), (.666, .793, 19.0),
    (.659, .711, 18.85), (.62, .673, 19.25),
)


_LEFT_CROWN_LIMB = (_LEFT_UPPER[3], (.095, .18, 11.35), (.172, .123, 12.7), (.191, .032, 13.2))


_LIMBS = (
    (.23, (_OVERHEAD[4], (.645, .117, 10.3), (.569, .08, 12.4), (.51, -.02, 13.9))),
    (.19, (_OVERHEAD[2], (.777, .086, 9.65), (.787, .006, 11.4))),
    (.16, (_OVERHEAD[6], (.460, .180, 9.95), (.398, .109, 10.2), (.363, .040, 11.35))),
    (.19, (_RIGHT[2], (1.027, .325, 8.1), (.955, .342, 8.7), (.893, .384, 9.2))),
    (.16, (_RIGHT[1], (1.01, .528, 7.0), (.962, .484, 7.4), (.941, .431, 8.1))),
    (.19, (_LEFT[3], (.07, .572, 8.95), (.134, .548, 9.5), (.23, .562, 10.3))),
    (.18, (_LEFT[3], (.046, .64, 8.93), (.146, .652, 9.6), (.23, .628, 10.1))),
    (.17, (_LEFT[4], (.026, .475, 9.8), (.104, .456, 10.1), (.18, .416, 10.6))),
    (.16, (_LEFT_UPPER[2], (-.046, .307, 10.0), (.043, .312, 10.6), (.157, .297, 11.1))),
    (.18, _LEFT_CROWN_LIMB),
    (.22, (_RIGHT_MIDDLE[2], (.821, .614, 14.35), (.724, .566, 14.8), (.633, .552, 15.35))),
    (.19, (_RIGHT_MIDDLE[3], (.817, .54, 14.6), (.755, .490, 15.9), (.684, .472, 16.45))),
    (.23, (_LOWER[2], (.604, .797, 20.05), (.487, .749, 21.4), (.448, .731, 22.45))),
)


_CROWNS = (
    (_LEFT_UPPER[4], (.080, .124, 12.55), (1.75, 1.9, 1.2), 24),
    (_LEFT_UPPER[5], (.241, .020, 15.2), (2.5, 1.5, 1.25), 25),
    (_LEFT_UPPER[-1], (.395, .132, 14.55), (1.45, 2.1, 1.4), 24),
    (_RIGHT[4], (.551, .041, 14.0), (1.86, 1.65, 1.3), 24),
    (_OVERHEAD[2], (.743, .044, 12.1), (1.85, 1.55, 1.15), 24),
    (_RIGHT[4], (.950, .116, 10.45), (1.54, 1.65, 1.04), 18),
    (_OVERHEAD[3], (.767, .258, 11.55), (1.45, 1.3, 1.35), 20),
    (_RIGHT[2], (.593, .312, 13.75), (1.75, 1.14, 1.40), 21),
    (_LEFT_UPPER[2], (.058, .352, 9.72), (1.46, 1.24, .91), 21),
    (_LEFT[4], (.037, .483, 9.6), (1.72, 1.35, 1.14), 24),
    (_LEFT[3], (.107, .583, 10.0), (1.94, 1.18, .99), 24),
    (_LEFT[2], (.053, .816, 11.8), (2.00, 1.25, 1.35), 19),
    (_RIGHT[2], (.963, .437, 9.85), (1.46, 1.55, 1.02), 20),
    (_RIGHT_MIDDLE[3], (.744, .553, 14.3), (2.05, 1.23, 1.21), 23),
    (_RIGHT_MIDDLE[2], (.840, .659, 16.8), (2.53, 1.65, 2.05), 24),
    (_RIGHT_MIDDLE[1], (.974, .755, 13.0), (1.65, 1.35, 1.80), 20),
    (_LOWER[2], (.436, .830, 22.0), (2.83, 1.72, 2.0), 23),
    (_LOWER[1], (.647, .939, 17.15), (2.35, 1.32, 1.6), 19),
    (_RIGHT[0], (.976, .929, 7.9), (1.35, 1.15, 1.2), 19),
    (_LEFT[0], (.121, .969, 8.1), (1.92, 1.14, .97), 19),
)


_GROVE = (
    (-8.6, -.9, 17.7, .38, .78), (-5.3, -5.25, 19.3, .37, .82),
    (2.25, -4.94, 17.1, .28, 1.94), (6.87, -2.8, 18.9, .38, 2.81),
    (-8.0, 10.7, 16., .39, -.67), (-4.13, 14.6, 15.2, .27, 1.26),
    (1.4, 17.1, 18.45, .39, -1.17), (5.55, 12.9, 14.95, .37, -1.07),
    (-10.1, 18.4, 17.8, .40, -.78), (-5.3, 23.4, 20., .35, -1.42),
    (1.77, 25.6, 19.7, .33, -2.14), (5.35, 20.2, 18.1, .37, -2.46),
)


_GAP_RIDGES = (
    (_LEFT_UPPER[-1], 11.35, .19,
     ((-1.67,.91,-.15), (-1.0,.98,.01), (-.43,1.22,.30), (.44,1.30,.46), (1.03,1.73,.57))),
    (_RIGHT[-1], 11.95, .19,
     ((2.70,.12,-.23), (1.71,-.46,.02), (1.10,-.86,.30), (.57,-1.40,.42), (-.21,-1.74,.60))),
)


_OPENING_SPRIG = (
    (.96, .55, 7.17), (.68, .58, 7.30), (.39, .55, 7.41), (.23, .49, 7.52),
    (.08, .46, 7.59),
)


def reference_forest(camera, aperture, seed=47, *, a2_opening=False, organic_opening=False,
                     shorten_upper_left=False):
    """Return a static set of triangles, placed relative to one reference view."""
    eye,right,up,forward = camera
    basis = np.stack((right,up,forward))
    rng = np.random.default_rng(seed)
    mesh = []
    sun_corridor = _outside_organic_opening if organic_opening else None

    def unproject(landmark, depth_scale):
        u,v,depth = landmark
        ray = forward + aperture*((2*u-1)*9/16*right + (1-2*v)*up)
        return eye + depth*depth_scale*ray

    trunks = ((_RIGHT,.86,.54), (_LEFT,.62,.73), (_LEFT_UPPER,.58,.52),
              (_RIGHT_MIDDLE,.70,.84), (_LOWER,.44,1.))
    depth_at_anchor = {node:scale for chain,_,scale in trunks for node in chain}
    depth_at_anchor.update({node:.54 for node in _OVERHEAD})
    for chain,radius,scale in trunks:
        points = np.array([unproject(node,scale) for node in chain])
        base = points[0].copy()
        base[2] = -.3
        _tube(mesh,np.vstack((base,points)),radius*scale,.13*scale,rng,sides=16,
              sun_corridor=sun_corridor)

    _tube(mesh,[unproject(node,.54) for node in _OVERHEAD],.32,.032,rng,sides=14,
          sun_corridor=sun_corridor)
    for radius,chain in _LIMBS:
        scale = depth_at_anchor[chain[0]]
        if a2_opening and chain == _LEFT_CROWN_LIMB:
            # The upward turn clears the new path before it reaches the opening.
            chain = (chain[0], (.095,.18,12.7), *chain[2:])
        _tube(mesh,[unproject(node,scale) for node in chain],radius*scale,.012,rng,sides=9,
              sun_corridor=sun_corridor)
    for anchor,center,radii,count in _CROWNS:
        scale = depth_at_anchor[anchor]
        _crown(mesh,unproject(anchor,scale),unproject(center,scale),basis,
               np.asarray(radii)*scale,count,rng,scale,sun_corridor=sun_corridor)
    for coords in _GROVE:
        # This radial limb crosses the upper-left sky in the late upward view.
        reach = .42 if shorten_upper_left and coords[:2] == (2.25, -4.94) else 1.
        _background_tree(mesh,*coords,rng,sun_corridor=sun_corridor,lower_limb_reach=reach)
    for anchor,height,radius,joints in _GAP_RIDGES:
        _crown_ridge(mesh,unproject(anchor,depth_at_anchor[anchor]),height,radius,joints,rng,
                     sun_corridor=sun_corridor)
    triangles = np.concatenate(mesh)
    if a2_opening:
        # A small break in the upper leaf cover, projected along sunlight
        # onto the horizontal plane at camera height.
        points = triangles[:,:9].reshape(-1,3,3).mean(axis=1)
        footprint = points[:,:2]-(points[:,2:3]-_CAMERA_HEIGHT)*_SUN_SLOPE
        offset = (footprint-(.51,-1.01))/(.18,.31)
        opening = (np.sum(offset*offset,axis=1)<1.)&(points[:,2]>6.75)&(triangles[:,12]>0)
        triangles = triangles[~opening]
    if organic_opening:
        sprig = _opening_sprig(unproject(_OVERHEAD[6], .54), rng)
        triangles = np.concatenate((triangles, *sprig))
    return triangles


def _opening_sprig(anchor, rng):
    joints = np.array(_OPENING_SPRIG)
    joints[:, :2] += (joints[:, 2:3] - _CAMERA_HEIGHT) * _SUN_SLOPE
    mesh = []
    _tube(mesh, np.vstack((anchor, joints)), .054, .006, rng, sides=7, check_sun=False)
    for foot, tip in zip(joints[2:-1], joints[3:]):
        _leaves(mesh, foot, tip, rng, nearby=False, scale=.43,
                sun_corridor=_outside_sprig_disk)
    return mesh


def _outside_sprig_disk(vertices):
    footprint = vertices[..., :2] - (vertices[..., 2:3] - _CAMERA_HEIGHT) * _SUN_SLOPE
    lower = footprint.min(axis=1)
    upper = footprint.max(axis=1)
    lens = np.array((.269, .105))
    closest = np.clip(lens, lower, upper)
    return np.sum((closest - lens)**2, axis=1) > .16**2


def _outside_organic_opening(vertices):
    """Keep foliage outside the irregular light corridor between the crowns."""
    footprint = vertices[..., :2] - (vertices[..., 2:3] - _CAMERA_HEIGHT) * _SUN_SLOPE
    footprint -= (.02, -.035)
    x, y = footprint[..., 0], footprint[..., 1]
    skewed = np.stack((x - .18*y, y + .14*x), axis=-1)
    lower, upper = skewed.min(axis=1), skewed.max(axis=1)
    nearest = np.clip(np.zeros_like(lower), lower, upper)
    # Broad lobes and smaller scallops stagger the spray edges across the opening.
    angle = np.arctan2(nearest[:, 1], nearest[:, 0])
    radius = 1 + .18*np.cos(3*angle + .45) + .085*np.sin(5*angle)
    distance_squared = np.sum((nearest / (.57, .51))**2, axis=1)
    below = vertices[..., 2].max(axis=1) <= _CAMERA_HEIGHT - .04
    return (distance_squared > radius**2) | below


def _crown(mesh, anchor, center, basis, radii, count, rng, scale, *, sun_corridor=None):
    reach = center-anchor
    arm = anchor+reach*.64
    elbow = arm + rng.normal(0,.13*scale,3)
    _tube(mesh,(anchor,elbow,center),.088,.014,rng,sides=7,sun_corridor=sun_corridor)
    steps = rng.normal(size=(count,3))
    steps /= np.linalg.norm(steps,axis=1,keepdims=True)
    spread = rng.uniform(.40,1.,(count,1))
    targets = center + (steps*spread*radii)@basis
    for index,tip in enumerate(targets):
        foot = elbow + (center-elbow) * (index+1)/(count+1)
        axis = _unit(tip-foot)
        joint = foot+(tip-foot)*.56+rng.normal(0,.11*scale,3)
        _tube(mesh,(foot,joint,tip),.025,.004,rng,sides=4,smooth=False,
              sun_corridor=sun_corridor)
        spray_start = tip-axis*rng.uniform(.20,.45)*scale
        spray_end = tip+axis*rng.uniform(.10,.39)*scale
        _leaves(mesh,spray_start,spray_end,rng,nearby=False,crown=True,scale=scale,
                sun_corridor=sun_corridor)
        if index%3==1:
            lift = (rng.normal(0,(.18,.18,.12)) + (0.,0.,.27))*scale
            _leaves(mesh,spray_start+lift,spray_end+lift,rng,nearby=False,scale=scale,
                    sun_corridor=sun_corridor)


_TREES = ((0.155, ((0.19, 0.92, 12.2), (0.205, 0.74, 12.5), (0.23, 0.58, 13.3), (0.28, 0.48, 13.8))),
 (0.17, ((0.36, 0.98, 15.1), (0.33, 0.81, 15.0), (0.29, 0.63, 15.7), (0.29, 0.55, 16.2))),
 (0.19, ((0.5, 0.98, 16.0), (0.49, 0.8, 15.8), (0.52, 0.61, 16.1), (0.58, 0.49, 17.0))),
 (0.2, ((0.79, 0.99, 16.5), (0.76, 0.82, 16.5), (0.71, 0.66, 16.7), (0.7, 0.54, 17.6))),
 (0.19, ((0.88, 1.05, 21.0), (0.89, 0.82, 20.8), (0.86, 0.69, 21.4), (0.81, 0.61, 21.7))),
 (0.17, ((0.58, 1.04, 22.6), (0.61, 0.83, 22.2), (0.61, 0.65, 22.3), (0.64, 0.5, 23.0))))

_UPPER_BRANCHES = (((-0.69, 2.05, 6.91),
  0.1,
  ((0.82, 0.88, 8.12),
   (0.48, 0.94, 8.98),
   (0.04, 0.89, 9.92),
   (-0.38, 0.82, 10.24),
   (-0.65, 0.67, 10.57)),
  ((3,
    0.062,
    ((-0.35, 0.67, 10.4), (-0.31, 0.51, 10.53), (-0.34, 0.4, 10.63), (-0.4, 0.3, 10.78))),
   (4, 0.047, ((-0.6, 0.54, 10.68), (-0.52, 0.43, 10.85), (-0.43, 0.37, 10.98))))),
 ((-2.38, 0.04, 7.88),
  0.09,
  ((-0.82, -0.92, 8.43),
   (-0.76, -0.73, 8.92),
   (-0.73, -0.49, 9.41),
   (-0.66, -0.23, 9.78),
   (-0.65, 0.06, 10.24),
   (-0.7, 0.25, 10.53)),
  ((4,
    0.061,
    ((-0.55, 0.03, 10.36),
     (-0.42, -0.07, 10.46),
     (-0.31, -0.12, 10.52),
     (-0.24, -0.12, 10.62))),
   (3,
    0.061,
    ((-0.53, -0.28, 9.95),
     (-0.36, -0.3, 10.02),
     (-0.24, -0.34, 10.21),
     (-0.11, -0.35, 10.28))),
   (2,
    0.047,
    ((-0.49, -0.53, 9.58),
     (-0.29, -0.52, 9.71),
     (-0.18, -0.49, 9.75),
     (-0.09, -0.47, 9.83))))))


def extend_grove(forest, cameras):
    """Add planted trees and real occluders without moving the accepted forest."""
    camera = cameras[3 * FPS]
    rng = np.random.default_rng(621)
    added = []
    for stem in _TREES:
        _plant(added, camera, rng, *stem)
    for branch in _UPPER_BRANCHES:
        _grow_forks(added, rng, *branch)
    return np.concatenate((forest, *added))


def _plant(mesh, camera, rng, radius, landmarks):
    eye, right, up, forward = camera
    basis = np.stack((right, up, forward))
    u, v, depth = np.array(landmarks).T
    direction = forward + VERTICAL_TANGENT * (
        (2 * u[:, None] - 1) * (9 / 16) * right + (1 - 2 * v[:, None]) * up
    )
    knots = eye + depth[:, None] * direction
    root = knots[0].copy()
    root[2] = -.26
    _tube(mesh, np.vstack((root, knots)), radius, .027, rng, sides=10)
    crown_radius = .84 + 2 * radius
    for index, sign in ((2, -1), (3, 1)):
        anchor = knots[index - 1]
        center = knots[index] + sign * crown_radius * right + .35 * up
        _crown(mesh, anchor, center, basis, np.array((.92, .58, .65)) * crown_radius,
               9, rng, .78)


def _grow_forks(mesh, rng, anchor, radius, waypoints, forks):
    main = np.vstack((anchor, _sun_plane(waypoints)))
    _tube(mesh, main, radius, .014, rng, sides=9, check_sun=False)
    for joint, fork_radius, points in forks:
        branch = np.vstack((main[joint + 1], _sun_plane(points)))
        _tube(mesh, branch, fork_radius, .014, rng, sides=7, check_sun=False)
        _leaves(mesh, branch[-2], branch[-1], rng, nearby=False, scale=.24,
                sun_corridor=_keep_all_leaves)


def _sun_plane(waypoints):
    points = np.array(waypoints, dtype=float)
    points[:, :2] += (points[:, 2:3] - _CAMERA_HEIGHT) * _SUN_SLOPE
    return points


def _keep_all_leaves(vertices):
    return np.ones(len(vertices), dtype=bool)


MIN_HALF_GAP = .065


DEPTH_SCALE = .76


def upper_trees(camera):
    """Grow two static trees at the edge of the late upward-looking view."""
    eye, right, up, forward = camera
    basis = np.stack((right, up, forward))
    rng = np.random.default_rng(1473)
    mesh = []

    def place(x, y, depth):
        direction = forward + VERTICAL_TANGENT * (
            (2 * x - 1) * (9 / 16) * right + (1 - 2 * y) * up
        )
        return eye + DEPTH_SCALE * depth * direction

    seam = place(.437, .069, 11.25)

    def open_side(vertices, side):
        offset = vertices - seam
        across = offset @ right
        height = offset @ up
        depth = offset @ forward
        edge = .23 * np.sin(2.2 * height + .28 * depth) + .10 * np.sin(5.1 * height - .45 * depth)
        half_gap = MIN_HALF_GAP + .085 * (.5 + .5 * np.sin(1.8 * height - .3 * depth))
        return np.all(side * (across - edge) > half_gap, axis=1) & _outside_sun_corridor(vertices)

    trees = (
        (-1, .24, (-.075, .178, 10.8), (.012, .108, 10.95),
         ((.225, .053, 10.7, (2.72, 1.48, 1.24), 47),
          (.114, .021, 12.2, (1.37, 1.16, 1.45), 25))),
        (1, .29, (1.095, .155, 12.95), (.925, .116, 12.35),
         ((.705, .065, 11.85, (3.83, 1.49, 1.34), 55),
          (.93, .021, 13.1, (2.20, 1.49, 1.63), 32))),
    )
    for side, radius, start, shoulder, lobes in trees:
        foot, bough = place(*start), place(*shoulder)
        root = foot.copy()
        root[2] = -.26
        knots = np.linspace(root, foot, 5)
        lean = .24 * np.sin(np.linspace(0, np.pi, len(knots)))
        knots += lean[:, None] * right
        _tube(mesh, np.vstack((knots, bough)), radius * DEPTH_SCALE, .032, rng, sides=11)

        def leave_gap(vertices):
            return open_side(vertices, side)

        for u, v, depth, radii, count in lobes:
            _crown(mesh, bough, place(u, v, depth), basis, DEPTH_SCALE * np.array(radii), count, rng, .70,
                   sun_corridor=leave_gap)
    return np.concatenate(mesh)


ENTRY_BRANCH_ANCHOR = np.array((-.07, 3.74, 4.53))


def entry_branch(pose, camera, natural=False):
    """Grow a foreground branch from the right trunk across the incoming sightline."""
    eye, right, up, forward = camera
    sightline = pose.position - eye
    tip_base = eye + sightline * (3.1 / np.dot(sightline, forward))
    along = motion.unit(.92 * right + .39 * up)
    across = np.cross(forward, along)
    basis = np.stack((along, across, forward))
    if natural:
        return _natural_entry_branch(tip_base, basis)
    knots = tip_base + np.array([
        (1.78, .35, .49), (1.2, .18, .29), (.57, .05, .12),
        (.12, .024, 0.), (-.18, 0., -.033), (-.36, .12, .055),
    ]) @ basis
    mesh = []
    rng = np.random.default_rng(283)
    _tube(mesh, np.vstack((ENTRY_BRANCH_ANCHOR, knots)), .24, .019, rng, sides=11, check_sun=False)
    for index, fork, end in (
        (3, (.15, .08, -.05), (-.02, .23, -.08)),
        (2, (.67, -.12, .10), (.74, -.29, .10)),
    ):
        joint, tip = tip_base + np.array((fork, end)) @ basis
        _tube(mesh, (knots[index], joint, tip), .024, .006, rng, sides=7)
        _leaves(mesh, joint, tip, rng, nearby=False, scale=.50)
    return np.concatenate(mesh)


def _natural_entry_branch(origin, basis):
    # Root the branch in the trunk and carry one taper through the entry
    # sightline at local (0, 0, 0). Short shoots grow off the same side.
    knots = origin + np.array([
        (1.81, .43, .49), (1.22, .20, .32), (.82, .075, .20),
        (.57, .035, .12), (.33, -.025, .025), (.12, -.018, 0.),
        (0., 0., 0.), (-.18, 0., -.033), (-.33, .06, .03),
        (-.50, .16, .08), (-.66, .22, .12), (-.82, .33, .18),
    ]) @ basis
    mesh = []
    rng = np.random.default_rng(283)
    _tube(mesh, np.vstack((ENTRY_BRANCH_ANCHOR, knots)), .25, .008, rng, sides=11, check_sun=False)
    for index, middle, end in (
        (5, (.055, -.16, .015), (.015, -.34, .06)),
        (9, (-.59, .07, .10), (-.67, -.05, .12)),
    ):
        joint, tip = origin + np.array((middle, end)) @ basis
        _tube(mesh, (knots[index], joint, tip), .033, .004, rng, sides=7, check_sun=False)
        _leaves(mesh, joint, tip, rng, nearby=False, scale=.39)
    return np.concatenate(mesh)


GAP = (.60, .16, 3.8, .53, .78)


LEAF_PATCHES = (
    (.88, .55, .08, .125, 4., 11., 9., (.94, 1.16, .37)),
    (.169, .634, .104, .081, 5., 16., 6.4, (.86, 1.19, .37)),
    (.61, .27, .085, .055, 5., 11., 5.1, (1.02, 1.12, .35)),
)


def light_forest(forest, camera):
    eye, right, up, forward = camera
    points = forest[:, :9].reshape(-1, 3, 3).mean(axis=1)
    relative = points.astype(float) - eye
    depth = np.einsum("ij,j->i", relative, forward)
    divisor = np.where(np.abs(depth) > .01, depth, np.nan)
    screen = np.stack((
        .5 + (motion.FOCAL / motion.WIDTH) * np.einsum("ij,j->i", relative, right) / divisor,
        .5 - (motion.FOCAL / motion.HEIGHT) * np.einsum("ij,j->i", relative, up) / divisor,
    ), axis=1)
    leaves = forest[:, 12] > 0
    tinted = forest.copy()
    rgb = tinted[:, 9:12]
    for u, v, rx, ry, near, far, strength, pigment in LEAF_PATCHES:
        offset = (screen - (u, v)) / (rx, ry)
        weight = np.exp(-1.7 * np.sum(offset**2, axis=1))
        selected = leaves & (depth >= near) & (depth <= far) & (weight > .055)
        rgb[selected] = np.minimum(.94, rgb[selected] * (1. + strength * weight[selected, None] * pigment))

    # Put the aperture on the fixed solar path through the selected part of the canopy.
    u, v, distance, rx, ry = GAP
    ray = forward + motion.VERTICAL_TANGENT * ((2*u-1)*9/16*right + (1-2*v)*up)
    target = eye + distance * ray
    center = target[:2] - (target[2] - _CAMERA_HEIGHT) * _SUN_SLOPE
    foot = points[:, :2] - (points[:, 2:3] - _CAMERA_HEIGHT) * _SUN_SLOPE
    x, y = ((foot - center) / (rx, ry)).T
    angle = np.arctan2(y, x)
    radius = 1. + .17*np.sin(3.*angle+.6) + .09*np.cos(5.*angle-.9)
    opening = leaves & (x*x+y*y < radius*radius) & (points[:, 2] >= target[2]+.35)
    return tinted, motion.packed(tinted[~opening])
