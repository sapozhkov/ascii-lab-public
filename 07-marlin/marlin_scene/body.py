"""A marlin from the reference footage, in total lengths along local +x.

The reference at 4.25–5.32 s sets the shape of the head, leading dorsal lobe
and slender peduncle. NOAA observer manual, Southwest Region, page 81, is the
anatomical comparison for a round bill, paired pelvic fins and long dorsal.
The clip alone does not establish species.
"""

from functools import lru_cache

import cv2
import numpy as np

from .spine import steady_pose


# x, half-width, dorsal height, ventral depth. Origin is inside the trunk.
# A change in slope at the lower jaw separates the blade from the head.
SECTIONS = np.array([
    [-.350, .008, .008, .009], [-.310, .012, .012, .012],
    [-.260, .019, .020, .019], [-.190, .029, .032, .028],
    [-.100, .038, .044, .040], [ .000, .043, .051, .047],
    [ .080, .044, .055, .047], [ .129, .043, .054, .043],
    [ .165, .039, .049, .039], [ .200, .034, .041, .032],
    [ .234, .029, .030, .023], [ .270, .022, .016, .014],
    [ .303, .015, .010, .009], [ .348, .008, .007, .006],
    [ .356, .0057, .0067, .0047], [ .405, .0043, .0060, .0026],
    [ .483, .0025, .0054, -.0004], [ .560, .0004, .0045, -.0037],
])

# Cross-sections from the root to the tip of each fin. Each pair gives the
# leading and trailing edges. The span follows those edges, including the
# crescent hollow behind the tail fork.
DORSAL = [
    ((.145, 0, .046), (-.210, 0, .023)),
    ((.130, 0, .061), (-.207, 0, .033)),
    ((.111, 0, .082), (-.056, 0, .058)),
    ((.089, 0, .113), (.034, 0, .066)),
    ((.058, 0, .160), (.026, 0, .100)),
    ((.034, 0, .181), (.033, 0, .180)),
]
CAUDAL_UPPER = [
    ((-.323, 0, 0), (-.376, 0, 0)),
    ((-.342, 0, .033), (-.379, 0, .032)),
    ((-.373, 0, .078), (-.394, 0, .074)),
    ((-.406, 0, .119), (-.417, 0, .120)),
    ((-.439, 0, .151), (-.440, 0, .150)),
]
CAUDAL_LOWER = [
    ((-.323, 0, 0), (-.376, 0, 0)),
    ((-.349, 0, -.037), (-.380, 0, -.037)),
    ((-.378, 0, -.075), (-.395, 0, -.080)),
    ((-.423, 0, -.122), (-.425, 0, -.121)),
]
PECTORAL = [
    ((.125, .039, -.017), (.074, .041, -.027)),
    ((.087, .078, -.036), (.052, .087, -.041)),
    ((.034, .108, -.057), (.017, .113, -.059)),
    ((-.037, .136, -.080), (-.039, .136, -.080)),
]
# The close side view (frames 106–121) shows a broad, swept first anal.
# The two posterior fins barely clear the skin. Pelvics are kept tucked
# because the footage does not separately resolve both blades.
PELVIC = [
    ((.084, .019, -.042), (.068, .021, -.043)),
    ((.019, .022, -.049), (.010, .023, -.050)),
    ((-.036, .023, -.053), (-.037, .023, -.053)),
]
ANAL = [
    ((-.125, 0, -.034), (-.198, 0, -.025)),
    ((-.164, 0, -.057), (-.192, 0, -.045)),
    ((-.204, 0, -.081), (-.205, 0, -.080)),
]
SECOND_DORSAL = [
    ((-.252, 0, .018), (-.294, 0, .013)),
    ((-.283, 0, .033), (-.284, 0, .032)),
]
SECOND_ANAL = [
    ((-.264, 0, -.017), (-.302, 0, -.012)),
    ((-.294, 0, -.029), (-.295, 0, -.028)),
]
LANDMARKS = {
    'bill_tip': (.560, 0, .0041), 'jaw': (.348, 0, -.006),
    'eye_right': (.224, .0295, .006), 'eye_left': (.224, -.0295, .006),
    'shoulder': (.080, 0, .0), 'peduncle': (-.335, 0, 0), 'tail_fork': CAUDAL_UPPER[0][1],
    'tail_upper': CAUDAL_UPPER[-1][0], 'tail_lower': CAUDAL_LOWER[-1][0],
}


# The premaxillary rostrum stays with the skull. The ventral head surface
# moves with the mandible around a transverse joint, just behind the eye.
# Joint location and maximum angle are estimated for this reconstruction.
JAW_HINGE = np.array([.200, 0., .0045])
UPPER_LIP = np.array([.348, 0., .0005])
MAX_GAPE = np.deg2rad(36.)


def _lower_jaw(points, jaw_open):
    angle = MAX_GAPE * np.clip(jaw_open, 0., 1.)
    cosine, sine = np.cos(angle), np.sin(angle)
    offset = np.asarray(points) - JAW_HINGE
    moved = offset.copy()
    moved[..., 0] = cosine * offset[..., 0] + sine * offset[..., 2]
    moved[..., 2] = -sine * offset[..., 0] + cosine * offset[..., 2]
    return moved + JAW_HINGE


def mouth_local(jaw_open=0.):
    """Centre of the oral entrance between opposing lips, in total lengths."""
    return (UPPER_LIP + _lower_jaw(LANDMARKS['jaw'], jaw_open)) * .5


def pectoral_trim(previous, turn_rate, bank, dt):
    """Damped port/starboard deployment from body motion, in radians.

    Positive world yaw turns to the fish's left. The inside fin drops on
    the turn. During a climb both fins change elevation. Gains are estimated.
    The stored order is starboard, port; positive angles elevate either tip.
    """
    yaw, pitch = turn_rate
    asymmetric = .096*yaw + .15*bank
    target = np.clip(-.085*pitch + np.array([asymmetric,-asymmetric]),-.36,.36)
    return previous + (-np.expm1(-7.5*dt))*(target-previous)


def _rotate_pectoral(points, root, dorsal, sign, pectoral):
    """Deploy the outer rays from the shoulder, then trim about the hinge."""
    axis = root[0]-root[1]
    axis /= np.linalg.norm(axis)
    offset = points-root[0]
    sweep = (pectoral[-1] if sign < 0 else pectoral[2]) if len(pectoral) >= 3 else 0.
    if sweep:
        # The insertion chord is embedded in the flank. The short flexible
        # base twists progressively, then the distal blade sweeps as a unit.
        radial = np.cross(axis,offset)
        blend = np.clip(np.linalg.norm(radial,axis=-1)/.056,0.,1.)
        angle = -sign*sweep*blend**2*(3.-2.*blend)
        cosine, sine = np.cos(angle)[...,None], np.sin(angle)[...,None]
        dorsal = dorsal / np.linalg.norm(dorsal)
        offset = (offset*cosine + np.cross(dorsal,offset)*sine
                  + np.einsum('...j,j->...',offset,dorsal)[...,None]*dorsal*(1.-cosine))
    trim = pectoral[0] if sign > 0 else -pectoral[1]
    cosine, sine = np.cos(trim), np.sin(trim)
    return (root[0]+offset*cosine+np.cross(axis,offset)*sine
            + np.einsum('...j,j->...',offset,axis)[...,None]*axis*(1-cosine))


# Deform both hinge points and the tip in one call so the attitude fit can
# sample exactly the same attachments as the skin at every physics step.
PECTORAL_ATTACHMENTS = np.array([*PECTORAL[0],PECTORAL[-1][0],np.array(PECTORAL[0][0])+[0,0,1]])
FIN_ANATOMY = np.vstack(([DORSAL[0][0],DORSAL[-1][0]],
                         PECTORAL_ATTACHMENTS*[1,-1,1],PECTORAL_ATTACHMENTS))


def dorsal_hinges(rest_points):
    """Intersect each aft-leaning ray with the dorsal insertion in rest space."""
    p = np.asarray(rest_points)
    front, back = np.asarray(DORSAL[0])
    tip = np.asarray(DORSAL[-1][0])
    slope = (front[2]-back[2])/(front[0]-back[0])
    lean = (tip[0]-front[0])/(tip[2]-front[2])
    base_z = front[2]+slope*(p[...,0]-front[0])
    ray_height = (p[...,2]-base_z)/(1.-slope*lean)
    x = np.clip(p[...,0]-lean*ray_height, back[0], front[0])
    return np.stack((x, np.zeros_like(x), front[2]+slope*(x-front[0])),axis=-1)


def fold_dorsal(posed_points, posed_hinges, posed_right, rake):
    """Rotate rays about their own posed insertions; positive rake folds aft."""
    axis = posed_right/np.linalg.norm(posed_right,axis=-1,keepdims=True)
    offset = posed_points-posed_hinges
    c,s = np.cos(rake),np.sin(rake)
    return (posed_hinges + c*offset - s*np.cross(axis,offset)
            + (1.-c)*np.sum(offset*axis,axis=-1,keepdims=True)*axis)


def pose_dorsal(spine, rest_points):
    points = spine.deform(rest_points)
    if not spine.dorsal_rake:
        return points
    roots = dorsal_hinges(rest_points)
    hinges, right = spine.deform(np.stack((roots,roots+[0.,1.,0.])))
    return fold_dorsal(points, hinges, right-hinges, spine.dorsal_rake)


def fin_vectors(spine, pectoral=(0.,0.)):
    """Anatomical base and tip in local lengths, ordered dorsal, left, right.

    Use the leading insertion of each fin. On the long dorsal the other end
    of its root lies far behind the front lobe and would bias a roll estimate.
    """
    points = spine.deform(FIN_ANATOMY)
    pairs = points[[[0,1],[2,4],[6,8]]]
    if spine.dorsal_rake:
        pairs[0] = pose_dorsal(spine, FIN_ANATOMY[:2])
    pairs[1,1] = _rotate_pectoral(points[4],points[2:4],points[5]-points[2],-1,pectoral)
    pairs[2,1] = _rotate_pectoral(points[8],points[6:8],points[9]-points[6],1,pectoral)
    return pairs


def keypoints(phase, amplitude, turn_bend=0., jaw_open=0., *, spine=None, pectoral=(0.,0.)):
    """Posed (forward, right, up) landmarks. LJFL runs from jaw to tail_fork.

    Positive turn_bend offsets the peduncle towards anatomical right, in total
    lengths, before the travelling lateral tail wave is superimposed.
    """
    if spine is None:
        spine = steady_pose(phase, amplitude, turn_bend)
    positions = spine.deform(np.array(list(LANDMARKS.values())))
    result = dict(zip(LANDMARKS, positions))
    for name, pair in zip(('dorsal','pectoral_left','pectoral_right'),fin_vectors(spine,pectoral)):
        result[name+'_base'] = pair[0]
        result['dorsal_tip' if name=='dorsal' else name] = pair[1]
    result['lower_jaw'] = _lower_jaw(LANDMARKS['jaw'], jaw_open)
    result['mouth'] = mouth_local(jaw_open)
    return result


@lru_cache(maxsize=1)
def _mesh():
    faces, colors, jaw_faces = [], [], []
    theta = np.arange(20)*2*np.pi/20
    rings = []
    for x, width, top, bottom in SECTIONS:
        z = (top-bottom)/2 + (top+bottom)/2*np.sin(theta)
        rings.append(np.column_stack((np.full(20, x), width*np.cos(theta), z)))
    for k, (a, b) in enumerate(zip(rings, rings[1:])):
        for i, angle in enumerate(theta + np.pi/20):
            if JAW_HINGE[0] <= SECTIONS[k, 0] < UPPER_LIP[0] and i >= len(theta)//2:
                jaw_faces.append(len(faces))
            j = (i+1) % 20
            faces.append([a[i], a[j], b[j], b[i]])
            # Silver flank, inky blue cap and a narrow steel-blue transition.
            tone = np.clip((np.sin(angle)+.42)/1.03, 0, 1)
            color = (1-tone)*np.array([173, 195, 208]) + tone*np.array([42, 57, 87])
            # The close pass shows a silvery lower flank below a blue-black
            # shoulder. Vary its reflectance gently across the flank. The
            # highlight remains attached to the body under a changing normal.
            x = (SECTIONS[k, 0] + SECTIONS[k+1, 0]) * .5
            flank = np.exp(-((np.sin(angle) + .23)/.36)**2)
            oblique = np.exp(-((x + .02 - .09*np.sin(angle))/.12)**2)
            color += flank * oblique * np.array([10, 13, 17])
            if SECTIONS[k, 0] >= .348:
                color = np.array([119, 149, 174]) + 14*np.sin(angle)
            colors.append(color)

    body_faces = len(faces)

    def blade(stations, bright):
        stations = np.asarray(stations, dtype=float)
        for a, b in zip(stations, stations[1:]):
            # Subdivide the long dorsal membrane across its chord: its base
            # follows all the vertebrae underneath it during an axial wave.
            chord = max(abs(a[0,0]-a[1,0]), abs(b[0,0]-b[1,0]))
            intervals = max(1, int(np.ceil(chord/.050)))
            cuts = np.unique(np.r_[np.linspace(0.,1.,intervals+1),.24])
            for start, end in zip(cuts, cuts[1:]):
                front_a, rear_a = a[0] + start*(a[1]-a[0]), a[0] + end*(a[1]-a[0])
                front_b, rear_b = b[0] + start*(b[1]-b[0]), b[0] + end*(b[1]-b[0])
                faces.append([front_a, rear_a, rear_b, front_b])
                colors.append(np.array(bright)*(1.30 if end <= .24 else 1.))

    blade(DORSAL, [82, 113, 148])
    dorsal_faces = slice(body_faces,len(faces))
    for fin in (CAUDAL_UPPER, CAUDAL_LOWER):
        blade(fin, [82, 113, 148])
    pectoral_faces = []
    for sign in (1, -1):
        first_face = len(faces)
        blade(np.array(PECTORAL) * [1, sign, 1], [163, 183, 196])
        pectoral_faces.append(slice(first_face, len(faces)))
        blade(np.array(PELVIC) * [1, sign, 1], [98, 129, 155])
    blade(ANAL, [94, 125, 149])
    for fin in (SECOND_DORSAL, SECOND_ANAL):
        blade(fin, [90, 120, 142])
    # The internal roof and floor meet along the centre plane of each ring.
    # Keep the posterior cheek connected as the bone swings down.
    joints = np.flatnonzero((SECTIONS[:, 0] >= JAW_HINGE[0]) & (SECTIONS[:, 0] <= UPPER_LIP[0]))
    lining = []
    for i, j in zip(joints, joints[1:]):
        lining.append([rings[i][0], rings[i][10], rings[j][10], rings[j][0]])
    return np.array(faces), np.array(colors), body_faces, np.array(jaw_faces), np.array(lining), pectoral_faces, dorsal_faces


def _open_mouth(faces, albedo, jaw_faces, roof, jaw_open):
    faces[jaw_faces] = _lower_jaw(faces[jaw_faces], jaw_open)
    floor = _lower_jaw(roof, jaw_open)
    # Only the fleshy corner spans the gape. The rest is open to the water.
    cheek = [np.stack((roof[0, i], roof[0, j], floor[0, j], floor[0, i]))
             for i, j in ((0, 3), (1, 2))]
    lining = np.concatenate((roof, floor, cheek))
    lining_color = np.tile([103., 86., 102.], (len(lining), 1))
    return np.concatenate((faces, lining)), np.concatenate((albedo, lining_color))


def paint_body(plate, center=None, forward=None, lateral=None, up=None, phase=0., amplitude=0., turn_bend=0., jaw_open=0., *, depth_axes=None, spine=None, pectoral=(0.,0.), project=None, lighting=None, material=None):
    """Paint into uint8 RGBA. Each 2-D axis spans a full projected length.

    turn_bend has the same sign and units as in keypoints.
    depth_axes is the optional local unit vector pointing towards the camera.
    The default derives it from the screen axes (pixel y increases downwards).
    """
    if project is None:
        axes = np.array([forward, lateral, up], dtype=float)
        def project(points):
            return center + points @ axes
        if depth_axes is None:
            depth_axes = np.cross(axes[:, 0],axes[:, 1])
    elif depth_axes is None:
        raise ValueError("Perspective rendering needs the local camera direction")
    view = np.array(depth_axes, dtype=float)
    view /= max(1e-12, np.linalg.norm(view))
    rest, albedo, hull_count, jaw_faces, roof, pectoral_faces, dorsal_faces = _mesh()
    fin_count = len(rest) - hull_count
    if spine is None:
        spine = steady_pose(phase, amplitude, turn_bend)
    faces = spine.deform(rest)
    if spine.dorsal_rake:
        faces[dorsal_faces] = pose_dorsal(spine, rest[dorsal_faces])
    for section, sign in zip(pectoral_faces, (1,-1)):
        root = spine.deform(PECTORAL_ATTACHMENTS[[0,1,3]]*[1,sign,1])
        faces[section] = _rotate_pectoral(faces[section], root[:2], root[2]-root[0], sign, pectoral)
    if jaw_open > 0.:
        faces, albedo = _open_mouth(faces, albedo, jaw_faces, roof, jaw_open)
    if material is not None:
        axial = np.linspace(0., 1., 6)[None, :, None]
        def subdivide(quads):
            left = quads[:, :1] * (1-axial) + quads[:, 3:4] * axial
            right = quads[:, 1:2] * (1-axial) + quads[:, 2:3] * axial
            return np.stack((left[:, :-1], right[:, :-1], right[:, 1:], left[:, 1:]), axis=2).reshape(-1, 4, 3)
        original_count = hull_count
        fins_end = len(rest)
        material_rest = np.concatenate((subdivide(rest[:original_count]), rest[original_count:])).mean(axis=1)
        if len(faces) > fins_end:
            material_rest = np.concatenate((material_rest, faces[fins_end:].mean(axis=1)))
        faces = np.concatenate((subdivide(faces[:original_count]), faces[original_count:]))
        hull_count = original_count * 5
        albedo = np.concatenate((np.repeat(albedo[:original_count], 5, axis=0), albedo[original_count:]))
    centers = faces.mean(axis=1)
    normals = np.cross(faces[:, 1]-faces[:, 0], faces[:, 3]-faces[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    visible = np.einsum('ij,j->i', normals, view)
    normals[hull_count:] *= np.where(visible[hull_count:, None] < 0., -1., 1.)
    # Soft blue skylight from above and a reflected, cool fill from the water.
    light = .6*view + np.array([.24, 0, .95])
    light /= np.linalg.norm(light)
    diffuse = np.maximum(0., np.einsum('ij,j->i', normals, light))
    half = view + light
    half /= max(1e-12, np.linalg.norm(half))
    gloss = np.maximum(np.einsum('ij,j->i', normals, half), 0.) ** 16
    rgb = albedo*(.74 + .30*diffuse[:, None]) + gloss[:, None]*np.array([49, 48, 44])
    if lighting is not None:
        rgb += lighting(centers, normals)
    if material is not None:
        rgb = material(centers, normals, material_rest, albedo, hull_count)
        if jaw_open > 0.:
            oral = slice(hull_count + fin_count, None)
            # These faces are inside the mouth, shaded by the opposing jaw.
            rgb[oral] = [31., 23., 42.] + diffuse[oral, None]*[12., 10., 12.]
    colors = np.column_stack((np.clip(rgb, 0, 255), np.full(len(rgb), 255))).astype(int).tolist()
    screen = np.rint(project(faces)*16).astype(np.int32)
    for idx in np.argsort(np.einsum('ij,j->i', centers, view), kind='stable'):
        if idx >= hull_count or visible[idx] > 0:
            cv2.fillConvexPoly(plate, screen[idx], colors[idx], shift=4)

    for sign in (-1, 1):
        if sign*view[1] < .17:
            continue
        eye = np.array(LANDMARKS['eye_right']) * [1, sign, 1]
        rim_angle = np.linspace(0, 2*np.pi, 22, endpoint=False)
        # The orbit is round in the flank plane and foreshortens with the head.
        for radius, dye in ((.010, (58, 84, 99)), (.0072, (187, 199, 170)),
                            (.0052, (18, 38, 53))):
            ring = eye + radius*np.column_stack((np.cos(rim_angle),
                                                np.zeros_like(rim_angle), np.sin(rim_angle)))
            ring = project(spine.deform(ring))
            cv2.fillConvexPoly(plate, np.rint(ring*16).astype(np.int32), (*dye, 255), shift=4)
        # Jaw seam follows the narrowing head across its visible cheek.
        jaw = np.array([[.348, .006, -.002], [.301, .014, -.004],
                        [.267, .021, -.006], [.224, .030, -.011]]) * [1, sign, 1]
        jaw = _lower_jaw(jaw, jaw_open)
        projected = np.rint(project(spine.deform(jaw))*16).astype(np.int32)
        cv2.polylines(plate, [projected], False, (55, 78, 96, 255), 1, shift=4)
    return plate
