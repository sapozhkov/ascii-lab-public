"""Fit the five visible fin blades to one view with fixed skull, trunk and lens."""
from dataclasses import replace
import json

import cv2
import numpy as np

from .body import (CAUDAL_LOWER, CAUDAL_UPPER, DORSAL, PECTORAL,
                   PECTORAL_ATTACHMENTS, _lower_jaw, _mesh, _rotate_pectoral,
                   dorsal_hinges, fin_vectors, fold_dorsal, pose_dorsal)
from .fin_attitude import load_fins
from .observations import load_track
from .overlay import MASKS, reference_mask
from .registration import CROP, SENSOR, rotate, skin, smooth_solve
from .spine import LENGTHS
from .tracking.silhouette import SIZE, extremity_anchors, seeds


# The left flank faces the camera through the bill flick. Only the left
# pectoral can be traced in these source exposures.
FLICK_OCCLUSION = range(128, 149)


def edge_samples(stations):
    """Material samples on both blade edges, starting at the labelled free tip."""
    ribs = np.asarray(stations)
    rays = np.linspace(ribs[:-1],ribs[1:],4,endpoint=False,axis=1).reshape(-1,3)
    return np.vstack((ribs[-1][0],rays))


def normalized(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)


class FinFit:
    def __init__(self, poses, cameras):
        self.poses = poses
        self.frames = np.array([round(p.t*24) for p in poses])
        self.initial = np.array([[*p.pectoral,p.spine.caudal_twist,p.spine.dorsal_rake,
                                  *p.spine.angles[-1]] for p in poses])
        self.angles = np.array([p.spine.angles for p in poses])
        self.nodes = np.array([p.spine.nodes for p in poses])
        self.roll = np.array([p.spine.thoracic_roll for p in poses])
        self.order = np.array([p.fin_order for p in poses])
        self.ids = np.arange(len(poses))[:,None]
        # The extrinsics stay fixed. Convert local model coordinates directly
        # to the recorded camera axes to evaluate the same projection in bulk.
        view = np.array([np.stack((c.right,-c.up,c.look),axis=1) for c in cameras])
        self.view = np.array([p.axes for p in poses])@view
        self.offset = np.einsum('ni,nij->nj',[p.center-c.location for p,c in zip(poses,cameras)],view)
        self.focal = np.array([c.focal for c in cameras])
        self.principal = np.array([c.project(c.location+c.look) for c in cameras])

        dorsal = edge_samples(DORSAL)
        hinges = dorsal_hinges(dorsal)
        def deform(rest):
            return np.stack([p.spine.deform(rest) for p in poses])
        self.dorsal = deform(dorsal)
        self.hinges,self.right = deform(np.stack((hinges,hinges+[0,1,0]))).swapaxes(0,1)
        self.right -= self.hinges
        self.pectorals = []
        for sign in (-1,1):
            points = deform(edge_samples(PECTORAL)*[1,sign,1])
            base,rear,sky = deform(PECTORAL_ATTACHMENTS[[0,1,3]]*[1,sign,1]).transpose(1,0,2)
            axis = normalized(base-rear)[:,None,:]
            offsets = points-base[:,None,:]
            blend = np.clip(np.linalg.norm(np.cross(axis,offsets),axis=2)/.056,0.,1.)
            self.pectorals.append((base[:,None,:],axis,normalized(sky-base)[:,None,:],offsets,
                                   blend**2*(3.-2.*blend)))
        upper,lower = edge_samples(CAUDAL_UPPER),edge_samples(CAUDAL_LOWER)
        self.tail = np.vstack((upper,lower))
        widths = [len(dorsal),len(offsets[0]),len(offsets[0]),len(upper),len(lower)]
        self.tips = np.r_[0,np.cumsum(widths)[:-1]]
        self.parts = np.repeat(np.arange(5),widths)
        self.measure()

    def measure(self):
        rows = json.loads(MASKS.read_text())['frames']
        fins,track = load_fins(),load_track()
        anchors,details = extremity_anchors()
        n = len(self.frames)
        w,h = SIZE
        self.fields = np.zeros((n,h,w),np.float32)
        self.target = np.zeros((n,5,2))
        self.weights = np.zeros((n,5))
        self.rim_weight = np.zeros((n,5))
        self.hidden_pec = np.zeros((n,2))
        self.clear = np.zeros(n,bool)
        for j,i in enumerate(self.frames):
            row = rows[i]
            confidence = row['part_confidence']
            parts = ('dorsal','pec_a','pec_b','caudal_upper','caudal_lower')
            for k in range(3):
                source = fins[i]
                side = self.order[j,k]
                if source.weights[k]>0:
                    self.target[j,side] = source.ends[k,1]*SIZE
                    self.weights[j,side] = source.weights[k]
            close = row['visibility'] in ('clear','cropped')
            self.clear[j] = close
            extra = seeds(i,anchors,details)
            for k,name in ((3,'upper_tip'),(4,'lower_tip')):
                point = extra.get(name)
                reliability = confidence[parts[k]]
                if k==3 and 'explicit_upper' not in extra and track[i].tail_tip is not None:
                    point = track[i].tail_tip*SIZE
                    reliability = track[i].point_confidence[3]
                if point is not None and 2<point[0]<w-3:
                    self.target[j,k] = point
                    self.weights[j,k] = reliability*(1. if i%4==0 or name in details.get(i,{}) else .78)
            if close:
                mask = reference_mask(row,tuple(SIZE))
                self.fields[j] = cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
                for k,name in enumerate(parts):
                    side = self.order[j,k] if k<3 else k
                    self.rim_weight[j,side] = np.sqrt(confidence[name]*row['confidence'])
                    if k in (1,2) and not confidence[name]:
                        # A free pectoral disappearing into the flank can still
                        # be contained by the visible body silhouette.
                        self.rim_weight[j,side] = .55*row['confidence']
                        self.hidden_pec[j,2-side] = row['confidence']
        self.rim_weight = self.rim_weight[:,self.parts]

    def skeleton(self,state):
        angles = self.angles.copy()
        angles[:,-1] = state[:,6:8]
        nodes = self.nodes.copy()
        yaw,pitch = angles[:,-1].T
        forward = np.column_stack((np.cos(yaw)*np.cos(pitch),-np.sin(yaw)*np.cos(pitch),-np.sin(pitch)))
        nodes[:,-1] = nodes[:,-2] - LENGTHS[-1]*forward
        return angles,nodes

    def image(self,state):
        angles,nodes = self.skeleton(state)
        tail = skin(nodes,angles,self.roll,self.tail,state[:,4])
        dorsal = fold_dorsal(self.dorsal,self.hinges,self.right,state[:,5,None,None])
        blades = [dorsal]
        for (base,axis,up,offset,blend),sign,joint in zip(self.pectorals,(-1,1),(1,0)):
            swept = rotate(offset,up,-sign*state[:,joint+2,None]*blend)
            blades.append(base+rotate(swept,axis,sign*state[:,joint,None]))
        local = np.concatenate((*blades,tail),axis=1)
        q = local@self.view + self.offset[:,None,:]
        xy = self.principal[:,None,:]+self.focal[:,None,None]*q[:,:,:2]/np.maximum(q[:,:,2:],.20)
        return (xy+[0,CROP])*SIZE/SENSOR

    def residual(self,state,containment):
        xy = self.image(state)
        errors = (xy[:,self.tips]-self.target)*self.weights[:,:,None]
        x,y = xy.transpose(2,0,1)
        w,h = SIZE
        on = (x>=0)&(x<w-1)&(y>=0)&(y<h-1)
        x,y = np.clip(x,0,w-1.01),np.clip(y,0,h-1.01)
        i,j = x.astype(int),y.astype(int)
        a,b = x-i,y-j
        f = self.fields
        dist = ((1-b)*((1-a)*f[self.ids,j,i]+a*f[self.ids,j,i+1])+
                b*((1-a)*f[self.ids,j+1,i]+a*f[self.ids,j+1,i+1]))
        outside = np.maximum(dist-.9,0.)*on*self.rim_weight
        return np.column_stack((2.8*errors.reshape(len(state),-1),containment*outside,
                                3.2*self.hidden_pec*(state[:,2:4]+.48)))

    def solve(self,containment=1.):
        state = self.initial.copy()
        # Weak restoring torque to the incoming physical pose. Temporal terms
        # act on absolute hinge angles and carry the motion through occlusions.
        prior = np.array([2.4,2.4,2.4,2.4,2.8,2.2,3.8,3.8])
        speed = np.array([13,13,14,14,15,11,14,14])
        inertia = np.array([70,70,75,75,68,58,58,58])
        lower = np.array([-1.3,-1.3,-.62,-.62,-1.55,-.4,-np.inf,-np.inf])
        upper = np.array([1.3,1.3,1.55,1.55,1.55,.75,np.inf,np.inf])
        # Bound the blade's extra elastic deflection relative to its
        # registered attitude even during an edge-on or obscured tail stroke.
        lo = np.maximum(lower,self.initial- [3.,3.,3.,3.,3.1,1.2,.86,.73])
        hi = np.minimum(upper,self.initial+ [3.,3.,3.,3.,3.1,1.2,.86,.73])
        def loss(r,s):
            return (64*np.sum(np.sqrt(1+(r/8)**2)-1)+.5*np.sum(((s-self.initial)*prior)**2)+
                    .5*np.sum((np.diff(s,axis=0)*speed)**2)+.5*np.sum((np.diff(s,n=2,axis=0)*inertia)**2))
        for _ in range(17):
            r = self.residual(state,containment)
            jac = np.stack([(self.residual(state+.001*d,containment)-r)*1000 for d in np.eye(8)],axis=2)
            jt = jac.transpose(0,2,1)/np.sqrt(1+(r[:,None,:]/8)**2)
            hessian = np.einsum('nim,nmj->nij',jt,jac) + np.diag(prior**2+3.)
            gradient = -np.einsum('nij,nj->ni',jt,r)-(state-self.initial)*prior**2
            delta = smooth_solve(hessian,gradient,state,speed,inertia)
            prev = loss(r,state)
            for step in (1.,.5,.25,.125,.0625):
                trial = np.clip(state+step*delta,lo,hi)
                if loss(self.residual(trial,containment),trial)<prev:
                    state = trial
                    break
            else:
                break
        return state

    def select(self,candidates,cameras):
        """Choose smooth hinge trajectories using projected blade area as well as tips."""
        images = np.array([self.image(s) for s in candidates])
        n = len(self.poses)
        # Split the independently actuated blades, keeping the two caudal
        # lobes coupled to the same three physical degrees of freedom.
        groups = [([0],[5]),([1],[1,3]),([2],[0,2]),([3,4],[4,6,7])]
        costs = np.zeros((len(groups),n,len(candidates)))
        rest,_,_,jaw,_,pec,dorsal = _mesh()
        fixed = np.ones(len(rest),bool)
        fixed[dorsal.start:pec[0].stop] = False
        fixed[pec[1]] = False
        w,h = SIZE
        for i,(pose,cam) in enumerate(zip(self.poses,cameras)):
            backdrop = np.zeros((h,w),np.uint8)
            if self.clear[i]:
                xyz = pose.spine.deform(rest)
                xyz[jaw] = _lower_jaw(xyz[jaw],pose.jaw_open)
                uv = np.rint((cam.body_projection(pose)(xyz[fixed])+[0,CROP])*SIZE/SENSOR).astype('int32')
                for face in uv:
                    cv2.fillConvexPoly(backdrop,face,1)
            for g,(parts,_) in enumerate(groups):
                # An unobserved lower lobe has no rim in the measurement.
                # Its position still follows the shared physical fork hinge.
                parts = [p for p in parts if self.rim_weight[i,self.tips[p]] or self.weights[i,p]]
                if not parts:
                    continue
                for p in parts:
                    ends = images[:,i,self.tips[p],:]
                    errors = np.linalg.norm(ends-self.target[i,p],axis=1)
                    costs[g,i] += 1.05*self.weights[i,p]*errors
                if not self.clear[i]:
                    continue
                mask = np.isin(self.parts,parts)
                projected = images[:,i,mask].reshape(-1,2)
                lo = np.maximum(0,np.floor(projected.min(axis=0)-2).astype(int))
                hi = np.minimum(SIZE,np.ceil(projected.max(axis=0)+3).astype(int))
                if np.any(lo>=hi):
                    continue
                section = np.s_[lo[1]:hi[1],lo[0]:hi[0]]
                water = self.fields[i][section]
                occupied = backdrop[section].astype(bool)
                for k,img in enumerate(images[:,i]):
                    plate = np.zeros(water.shape,np.uint8)
                    for p in parts:
                        span = img[self.parts==p]-lo
                        contour = np.concatenate((span[1::2],span[:1],span[2::2][::-1]))
                        cv2.fillPoly(plate,[np.rint(contour).astype('int32')],1)
                    visible = plate.astype(bool)&~occupied
                    outside = water[visible & (water>2.)]
                    if parts == [2] and self.frames[i] in FLICK_OCCLUSION and self.hidden_pec[i,0]:
                        # The far pectoral is behind the flank here. Do not let
                        # its blade fill unrelated gaps in the source outline.
                        costs[g,i,k] += .72 * np.sqrt(np.count_nonzero(visible))
                        continue
                    # Actual area gained over the fixed trunk, distant
                    # protrusion, and the visible blade's measured direction.
                    area = (.24*np.count_nonzero(visible&(water>0))-
                            .24*np.count_nonzero(visible&(water==0))+
                            .70*outside.size)
                    proportion = max(1.,np.sqrt(np.count_nonzero(visible))*.38)
                    costs[g,i,k] += area/proportion
                    if outside.size:
                        costs[g,i,k] += .46*np.percentile(outside,95)
        output = self.initial.copy()
        candidates = np.asarray(candidates)
        for (_,cols),cost in zip(groups,costs):
            # Viterbi transitions penalise sudden changes between two
            # solutions. When the fin is hidden there is no image cost.
            q = candidates[:,:,cols].transpose(1,0,2)
            history = np.empty(cost.shape,dtype=int)
            best = cost[0].copy()
            for i in range(1,n):
                jumps = np.sum((q[i-1,:,None,:]-q[i,None,:,:])**2,axis=2)
                c = best[:,None]+48.*jumps
                history[i] = c.argmin(axis=0)
                best = cost[i]+c.min(axis=0)
            route = np.empty(n,int)
            route[-1] = np.argmin(best)
            for i in range(n-1,0,-1):
                route[i-1] = history[i,route[i]]
            # Crossfade candidate contributions over five frames. Preserve
            # the rapid motion already present in each continuous trajectory.
            weights = np.eye(len(candidates))[route]
            padded = np.pad(weights,((2,2),(0,0)),mode='edge')
            weights = sum(coef*padded[k:k+n] for k,coef in enumerate((.07,.24,.38,.24,.07)))
            output[:,cols] = np.einsum('nk,nkj->nj',weights,q)
        return output

    def apply(self,state):
        angles,nodes = self.skeleton(state)
        velocity = np.gradient(nodes[:,-1], [p.t for p in self.poses],axis=0)
        result = []
        for i,pose in enumerate(self.poses):
            yaw = angles[i,-1,0]
            spine = replace(pose.spine,nodes=nodes[i],angles=angles[i],tail_position=nodes[i,-1],
                            tail_velocity=velocity[i],tail_normal=np.array([np.sin(yaw),np.cos(yaw),0.]),
                            caudal_twist=state[i,4],dorsal_rake=state[i,5])
            result.append(replace(pose,spine=spine,pectoral=tuple(state[i,:4])))
        return result


def fit_articulations(poses,cameras):
    if len(poses)<3:
        return poses
    fit = FinFit(poses,cameras)
    gentle = fit.solve()
    contained = fit.solve(4.5)
    candidates = [fit.initial,(fit.initial+gentle)/2,gentle,
                  (fit.initial+contained)/2,contained,(gentle+contained)/2]
    hidden_right = np.isin(fit.frames, FLICK_OCCLUSION) & (fit.hidden_pec[:,0] > 0)
    for trim, sweep in ((-.60, -.78), (.60, .35)):
        folded = contained.copy()
        folded[np.ix_(hidden_right, [0, 2])] = trim, sweep
        candidates.append(folded)
    return fit.apply(fit.select(candidates,cameras))


def fit_release_bank(poses, cameras, release):
    """Resolve the shoulder roll from the labelled rays around prey release.

    The free silhouette alone lets the far pectoral occupy the dorsal lobe.
    Use anatomical ray identities and estimate both hinges with the roll.
    """
    data = json.loads(MASKS.read_text())
    size = np.array([data["width"], data["height"]])
    frames = [i for i, p in enumerate(poses) if release - .28 <= p.t <= release + .66]
    fins = load_fins()
    dorsal = edge_samples(DORSAL)
    pectoral = edge_samples(PECTORAL)
    initial = np.array([[poses[i].spine.thoracic_roll, poses[i].spine.dorsal_rake,
                         *poses[i].pectoral] for i in frames])
    fields = []
    confidence = []
    for i in frames:
        mask = reference_mask(data["frames"][i], tuple(size))
        fields.append(cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5))
        t = poses[i].t - release
        confidence.append(np.clip((t + .12) / .24, 0., 1.) * np.clip((.54 - t) / .20, 0., 1.))

    def apply(pose, angles):
        spine = replace(pose.spine, thoracic_roll=angles[0], dorsal_rake=angles[1])
        return replace(pose, spine=spine, pectoral=tuple(angles[2:]))

    def residual(j, delta):
        i = frames[j]
        pose = apply(poses[i], initial[j] + delta)
        project = cameras[i].body_projection(pose)
        source = fins[i]
        field = fields[j]
        weight = confidence[j]

        def on_source(points):
            return (project(points) + [0, CROP]) * size / SENSOR

        rays = on_source(fin_vectors(pose.spine, pose.pectoral))[list(pose.fin_order)]
        errors = rays - source.ends * size
        tip = np.nan_to_num(errors[:, 1]) * source.weights[:, None]
        direction = np.nan_to_num(errors[:, 1] - errors[:, 0]) * source.weights[:, None]
        clearance = []
        for measured, fin in enumerate(pose.fin_order):
            if fin == 0:
                samples = pose_dorsal(pose.spine, dorsal)
            else:
                side = 2 * fin - 3
                points = pose.spine.deform(pectoral * [1, side, 1])
                root = pose.spine.deform(PECTORAL_ATTACHMENTS[[0, 1, 3]] * [1, side, 1])
                samples = _rotate_pectoral(points, root[:2], root[2] - root[0], side, pose.pectoral)
            x, y = np.clip(on_source(samples), 0, size - 1.001).T
            u, v = x.astype(int), y.astype(int)
            a, b = x - u, y - v
            distance = (1 - b) * ((1 - a) * field[v, u] + a * field[v, u + 1]) + b * (
                (1 - a) * field[v + 1, u] + a * field[v + 1, u + 1])
            scale = .48 if source.weights[measured] else 1.6
            clearance.extend(np.maximum(distance - 1., 0.) * scale)
        # The recorded shoulder is dorsal-up before the bite. This is a
        # one-sided attitude prior, since depth cannot be recovered from one camera.
        root = pose.spine.deform([[.11, 0, 0], [.11, 0, .08]])
        dorsal_up = normalized((root[1] - root[0]) @ pose.axes)[2]
        return np.r_[np.sqrt(weight) * np.r_[2.15 * tip.ravel(), .7 * direction.ravel(), clearance,
                                            135. * max(0., .92 - dorsal_up)],
                     35. * (1 - weight)**2 * delta]

    prior = np.array([2.5, 2.5, 3., 3., 3., 3.])
    speed = np.array([20., 17., 14., 14., 14., 14.])
    inertia = np.array([110., 85., 85., 85., 85., 85.])
    lower = np.minimum(initial, [-1.4, -.92, -1.3, -1.3, -.80, -.80]) - initial
    upper = np.maximum(initial, [1.4, .75, 1.3, 1.3, 1.55, 1.55]) - initial
    state = np.zeros_like(initial)

    def evaluate(x):
        return np.stack([residual(j, row) for j, row in enumerate(x)])

    def loss(x, errors):
        return (np.sum(errors**2) + np.sum((x * prior)**2) +
                np.sum((np.diff(x, axis=0) * speed)**2) + np.sum((np.diff(x, n=2, axis=0) * inertia)**2))

    for _ in range(14):
        errors = evaluate(state)
        jac = np.stack([(evaluate(state + .001 * d) - errors) * 1000 for d in np.eye(6)], axis=-1)
        jt = jac.transpose(0, 2, 1)
        gradient = -np.einsum("nij,nj->ni", jt, errors) - state * prior**2
        step = smooth_solve(jt @ jac + np.diag(prior**2 + 1), gradient, state, speed, inertia)
        previous = loss(state, errors)
        for scale in (1., .5, .25, .125, .0625):
            trial = np.clip(state + scale * step, lower, upper)
            trial[[0, 1, -2, -1]] = 0.
            if loss(trial, evaluate(trial)) < previous:
                state = trial
                break
        else:
            break

    result = list(poses)
    for i, angles in zip(frames, initial + state):
        result[i] = apply(poses[i], angles)
    return result
