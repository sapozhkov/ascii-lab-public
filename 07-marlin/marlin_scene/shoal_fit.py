"""Fit the moving envelope of an interacting school to a single underwater view."""
from dataclasses import replace
from pathlib import Path
import csv

import numpy as np

from .body import mouth_local
from .model import SURFACE_Z


def _smooth(values, frames):
    reach = max(1, int(np.ceil(3*frames)))
    steps = np.arange(-reach,reach+1)
    kernel = np.exp(-.5*(steps/frames)**2)
    kernel /= kernel.sum()
    padded = np.pad(values,((reach,reach),(0,0)),mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded,len(kernel),axis=0)
    return np.einsum('...k,k->...',windows,kernel)


def _measurements():
    path = Path(__file__).with_name('tracking')/'shoal-track.csv'
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    return np.array([[float(r[k] or 'nan') for k in ('x0','y0','x1','y1')]
                     for r in rows]), np.array([int(r['right_censored']) for r in rows])


def _world_envelope(poses, cameras, free):
    boxes, clipped = _measurements()
    indices = np.array([min(int(round(p.t*24)), len(boxes)-1) for p in poses])
    boxes, clipped = boxes[indices], clipped[indices]
    seen = np.isfinite(boxes[:,0])
    if not seen[0]:
        raise ValueError('The shoal fit starts with the visible bait ball.')
    last = np.flatnonzero(seen)[-1]
    last_full = np.flatnonzero(seen & ~clipped.astype(bool))[-1]
    times = np.array([p.t for p in poses])
    dt = np.median(np.diff(times))
    locations = np.stack([c.location for c in cameras])
    directions = np.stack([c.look for c in cameras])
    right = np.stack([c.right for c in cameras])
    up = np.stack([c.up for c in cameras])
    focal = np.array([c.focal for c in cameras])
    cy = np.array([c.principal_y for c in cameras])

    # Depth cannot be read from a silhouette. Anchor the entire shoal in the
    # encounter volume where the marlin disappears amongst the nearest sardines.
    center = np.stack([np.median(p.school[free],axis=0) for p in poses])
    depth = np.sum((center-locations)*directions,axis=1)
    occulted = (times>=3.04) & (times<=3.26)
    if np.any(occulted):
        skull = np.stack([p.center for p in poses])
        pred_depth = np.sum((skull-locations)*directions,axis=1)
        offset = np.median((pred_depth-depth)[occulted])-.34
        depth += offset
    depth = np.maximum(.70,depth)

    # Right-censored measurements constrain the left boundary. The estimated
    # physical width at the last full view supplies the missing half of the ball.
    span = boxes[:,2:]-boxes[:,:2]
    pixel_scale = np.array([1080.,1920.])
    size = span*pixel_scale*(depth/focal)[:,None]
    width = np.median(size[max(0,last_full-4):last_full+1,0])
    size[last_full+1:,0] = width
    size[last+1:,1] = np.median(size[max(0,last-6):last+1,1])
    size = _smooth(size,.13/dt)
    image_center = boxes[:,:2]*pixel_scale+[0.,-312.] + .5*size*(focal/depth)[:,None]
    x = (image_center[:,0]-540.)/focal
    y = (cy-image_center[:,1])/focal
    center = locations+depth[:,None]*(directions+x[:,None]*right+y[:,None]*up)
    # No centroid measurement after the last visible sliver. Continue the
    # measured world velocity, slowed by water, and enforce only the observed
    # one-sided boundary if the diver later turns back towards the school.
    if last<len(center)-1:
        earlier = max(0,last-round(.45/dt))
        drift = (center[last]-center[earlier])/max(dt,times[last]-times[earlier])
        drift *= min(1.,1.1/max(1e-8,np.linalg.norm(drift)))
        elapsed = times[last+1:]-times[last]
        center[last+1:] = center[last]+(1.-np.exp(-1.1*elapsed[:,None]))*drift/1.1
        for i in range(last+1,len(center)):
            d = max(.4,(center[i]-locations[i])@directions[i])
            half = size[i,0]*focal[i]/d*.5
            left = cameras[i].project(center[i])[0]-half
            correction = max(0.,1080.-left)*d/focal[i]
            center[i] += correction*right[i]
    return _smooth(center,.10/dt),size,right,up,directions


def fit_shoal(poses,cameras,events=None):
    """Return fitted poses. Supply a distinct calibrated pinhole camera per time.

    Each of the 168 worldlines retains its fish from the boid simulation.
    The rigid bill constraint, the released prey and the bite remain in the
    supplied encounter. World positions use total marlin lengths.
    """
    if len(poses)!=len(cameras) or len(poses)<2:
        raise ValueError('Expected a matched sequence of poses and cameras.')
    times = np.array([p.t for p in poses])
    dt = np.median(np.diff(times))
    n = len(poses[0].school)
    prey = next((p.prey for p in poses if p.prey>=0),-1)
    free = np.arange(n)!=prey
    center,size,right,up,normal = _world_envelope(poses,cameras,free)
    # Preserve the material order and depth of the simulated milling fish. The
    # two observable dimensions load the school with broad, smooth compression.
    original = np.stack([p.school for p in poses])
    offsets = original-np.mean(original[:,free],axis=1)[:,None,:]
    components = np.stack([np.einsum('tni,ti->tn',offsets,axis)
                           for axis in (right,up,normal)],axis=2)
    low,high = np.quantile(components[:,free,:2],[.01,.99],axis=1)
    scale = _smooth(size/np.maximum(high-low,.04),.16/dt)
    components[:,:,:2] = (components[:,:,:2]-.5*(high+low)[:,None,:])*scale[:,None,:]
    # A bait ball has a dense core and a dilute outer edge. As the predator
    # approaches, the centre tightens first; outer fish still define the outline.
    radius = np.linalg.norm(2*components[:,:,:2]/size[:,None,:],axis=2)
    heads = np.stack([p.center+.18*p.axes[0] for p in poses])
    proximity = np.exp(-np.sum((heads-center)**2,axis=1)/.80**2)
    compression = .62*proximity[:,None]*np.exp(-2.*radius**2)
    components[:,:,:2] *= 1.-compression[:,:,None]
    # The ball has finite depth. Parallel offsets around an oblique camera ray
    # would displace the rear fish sideways and bring the cropped edge in early.
    locations = np.stack([c.location for c in cameras])
    relative = center-locations
    axial = np.maximum(.5,np.sum(relative*normal,axis=1))
    depth_ratio = components[:,:,2]/axial[:,None]
    transverse = np.stack([np.sum(relative*axis,axis=1) for axis in (right,up)],axis=1)
    components[:,:,:2] += depth_ratio[:,:,None]*(components[:,:,:2]+transverse[:,None,:])
    school = center[:,None,:]+np.einsum('tnj,tji->tni',components,np.stack((right,up,normal),axis=1))

    # Close encounters give the nearest sardines a short outward acceleration.
    # Distant individuals keep milling; the spring pressure of their neighbours
    # gradually closes the opening behind the predator.
    recoil = np.zeros((n,3))
    rate = np.zeros_like(recoil)
    for i,p in enumerate(poses):
        rel = school[i]+recoil-p.center
        station = np.clip(rel@p.axes[0],-.36,.50)
        away = rel-station[:,None]*p.axes[0]
        dist = np.linalg.norm(away,axis=1)
        force = (3.*np.maximum(0.,1.-dist/.23)**2/np.maximum(.018,dist))[:,None]*away
        rate += dt*(force-28.*recoil-8.*rate)
        recoil += dt*rate
        school[i] += recoil

    # Under a wave the fish flatten their vertical excursion before they reach
    # the surface. This also bounds the unobserved continuation outside the shot.
    surface_layer = SURFACE_Z-.24
    excess = np.maximum(0.,school[:,:,2]-surface_layer)
    school[:,:,2] += .20*(-np.expm1(-excess/.20))-excess

    # A finite school cannot adopt a changed course or compression in one
    # exposure. Remove rapid reconstruction jitter in each material worldline.
    shape = school.shape
    school = _smooth(school.reshape(len(poses),-1),.21/dt).reshape(shape)

    # The tracked sardine leaves the group and meets the rising bill. Match
    # both position and velocity to its attached worldline at contact.
    orientations = np.array([p.prey_axis for p in poses])
    if prey>=0:
        _prey_motion(poses,cameras,school,original,orientations,prey,events or {})
    velocity = np.gradient(school,times,axis=0)
    result = []
    for i,p in enumerate(poses):
        result.append(replace(p,school=school[i],velocity=velocity[i],prey_axis=orientations[i]))
    return result


def _at(times, xyz, t):
    at = np.clip(np.searchsorted(times,t),1,len(times)-1)
    u = np.clip((t-times[at-1])/(times[at]-times[at-1]),0.,1.)
    return (1.-u)*xyz[at-1]+u*xyz[at]


def _tumble_direction(first,last,fraction):
    angle = np.arccos(np.clip(first@last,-1.,1.))
    tangent = last-(first@last)*first
    if np.linalg.norm(tangent)<1e-8:
        return np.broadcast_to(first,(len(fraction),3))
    tangent /= np.linalg.norm(tangent)
    return np.cos(angle*fraction)[:,None]*first+np.sin(angle*fraction)[:,None]*tangent


def _water_response(elapsed,duration,drag,roll,first,last):
    """Displacement from a unit launch velocity relative to the water."""
    steps = np.unique(np.r_[np.linspace(0.,duration,97),elapsed])
    dt = np.diff(steps)
    spin_phase = -np.expm1(-1.2*steps)/1.2
    fraction = .5*(spin_phase[:-1]+spin_phase[1:])/spin_phase[-1]
    axis = _tumble_direction(first,last,fraction)
    # Lift acts perpendicular to the incident flow. The Rodrigues rotation
    # cannot increase relative kinetic energy; drag removes energy at every step.
    x,y,z = axis.T
    zeros = np.zeros_like(x)
    skew = np.stack((zeros,-z,y,z,zeros,-x,-y,x,zeros),axis=1).reshape(-1,3,3)
    angle = roll*np.diff(spin_phase)
    rotations = (np.eye(3)+np.sin(angle)[:,None,None]*skew+
                 (1.-np.cos(angle))[:,None,None]*(skew@skew))
    increments = np.exp(-drag*dt)[:,None,None]*rotations
    velocity = np.eye(3)
    response = np.zeros((len(steps),3,3))
    for i,(factor,step) in enumerate(zip(increments,dt)):
        following = factor@velocity
        response[i+1] = response[i]+.5*step*(velocity+following)
        velocity = following
    return response[np.searchsorted(steps,elapsed)],response[-1]


def _free_flight(cameras,times,start,end,release,bite,incoming,first,last):
    """Infer launch, drag and rotational lift with fixed contact endpoints."""
    duration = bite-release
    elapsed = np.clip(times-release,0.,duration)
    chord = end-start
    with Path(__file__).with_name('tracking').joinpath('shoal-prey.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if release<int(r['frame'])/24<bite]
    indices = np.array([np.argmin(abs(times-int(r['frame'])/24)) for r in rows],dtype=int)
    pixels = np.array([[float(r['x'])*1080,float(r['y'])*1920-312.] for r in rows]).reshape(-1,2)
    weights = np.sqrt([float(r['confidence']) for r in rows])
    image_axes = []
    for i,(x,y) in zip(indices,pixels):
        cam = cameras[i]
        image_axes.append([cam.right-(x-540.)/cam.focal*cam.look,
                           cam.up-(cam.principal_y-y)/cam.focal*cam.look])
    measure = np.array(image_axes).reshape(-1,2,3)
    origins = np.array([c.location for c in cameras])
    identity = np.eye(3)
    best = None
    # The release leaves room for either roll direction. The largest tested
    # lift rate turns the incident flow by less than half a revolution before
    # the bite. Anisotropic damping alone did not improve held-out locations.
    for drag in (1.,1.5,2.,2.5,3.25,4.):
        for roll in (-6.,-4.,-2.,0.,2.,4.,6.):
            response,final = _water_response(elapsed,duration,drag,roll,first,last)
            inverse = np.linalg.inv(final)
            travel = response@inverse
            calm = start+travel@chord
            gain = elapsed[:,None,None]*identity-duration*travel
            matrix = (weights[:,None,None]*(measure@gain[indices])).reshape(-1,3)
            rhs = (weights[:,None]*np.einsum('nij,nj->ni',measure,origins[indices]-calm[indices])).ravel()
            inertia = .045
            matrix = np.vstack((matrix,inertia*(identity-duration*inverse)))
            rhs = np.r_[rhs,inertia*(incoming-inverse@chord)]
            normal, moment = matrix.T@matrix+.00025*identity, matrix.T@rhs
            def current(damping):
                return np.linalg.solve(normal+damping*identity,moment)
            flow = current(0.)
            if np.linalg.norm(flow)>.48:
                low,high = 0.,2.
                for _ in range(25):
                    mid = .5*(low+high)
                    if np.linalg.norm(current(mid))>.48:
                        low = mid
                    else:
                        high = mid
                flow = current(high)
            # For this flow the launch velocity follows directly from the final
            # displacement integral. The bite introduces no position correction.
            points = calm+gain@flow
            kick = flow+inverse@(chord-duration*flow)
            predicted = np.array([cameras[i].project(points[i]) for i in indices]).reshape(-1,2)
            error = np.linalg.norm(predicted-pixels,axis=1)
            score = np.sum(weights**2*(np.sqrt(1.+(error/30.)**2)-1.))
            score += .22*np.sum((kick-incoming)**2)
            if best is None or score<best[0]:
                best = (score,points)
    return best[1]


def _prey_motion(poses,cameras,school,original,axes,prey,events):
    times = np.array([p.t for p in poses])
    dt = np.median(np.diff(times))
    first = next(i for i,p in enumerate(poses) if p.prey==prey)
    attached = np.array([p.caught==prey for p in poses])
    contact = events.get('contact',times[first])
    # At the first touch the marlin accelerates the sardine. Before that it
    # swims through the neighbour group under its own power.
    connect = max(0,first-round(1.25/dt))
    duration = contact-times[connect]
    if duration>0.:
        a = school[connect,prey].copy()
        b = _at(times,original[:,prey],contact)
        va = (a-school[max(0,connect-1),prey])/dt
        vb = poses[max(0,first-1)].velocity[prey]
        u = np.clip((times[connect:first,None]-times[connect])/duration,0.,1.)
        school[connect:first,prey] = ((1.-3*u**2+2*u**3)*a+(3*u**2-2*u**3)*b+
                                      duration*((u-2*u**2+u**3)*va+(u**3-u**2)*vb))
    school[first:,prey] = original[first:,prey]
    swallowed = np.flatnonzero([p.remaining<1. for p in poses])
    if not len(swallowed) or not np.any(attached):
        return
    last = np.flatnonzero(attached)[-1]
    release = events.get('release',times[last]+.5*dt)
    bite = events.get('bite',times[swallowed[0]]-.5*dt)
    if bite<=release:
        return
    # The last loaded station moves rigidly on the skull until release.
    station = (original[last,prey]-poses[last].center)@poses[last].axes.T
    bill = np.array([p.center+station@p.axes for p in poses])
    start = _at(times,bill,release)
    mouths = np.array([p.center+mouth_local(p.jaw_open)@p.axes for p in poses])
    body_length = poses[first].lengths[prey]
    # The end still outside the mouth points outwards along the sardine.
    k = min(len(poses)-1,np.searchsorted(times,bite-1e-7))
    outward = np.sign(axes[k]@poses[k].axes[0]) or 1.
    exposed = np.array([p.remaining for p in poses])
    captured = mouths+outward*axes*(.5*body_length*exposed[:,None])
    end = _at(times,captured,bite)
    free = (times>release+1e-7)&(times<bite-1e-7)
    incoming = (bill[last]-bill[max(0,last-2)])/max(dt,times[last]-times[max(0,last-2)])
    first_axis = _at(times,axes,release)
    first_axis /= max(1e-8,np.linalg.norm(first_axis))
    last_axis = axes[k]
    school[free,prey] = _free_flight(cameras,times,start,end,release,bite,
                                      incoming,first_axis,last_axis)[free]
    landed = times>=bite-1e-7
    school[landed,prey] = captured[landed]
    fraction = np.expm1(-1.2*(times[free]-release))/np.expm1(-1.2*(bite-release))
    axes[free] = _tumble_direction(first_axis,last_axis,fraction)
