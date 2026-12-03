"""Continue the registered encounter after the sardine is swallowed."""
from dataclasses import replace

import numpy as np

from .tail_reaction import tail_reaction
from .body import mouth_local
from .fin_attitude import frame_at
from .model import unit
from .spine import AxialSwimmer, U, _neutral


def _angles(pose):
    forward, right, dorsal = pose.axes
    return np.array([np.arctan2(forward[1], forward[0]), np.arcsin(forward[2]),
                     np.arctan2(right[2], dorsal[2])])


def continue_departure(poses, cameras, events, fps):
    """Release the camera while the powered fish settles onto a fixed course."""
    start = next(i for i,p in enumerate(poses) if p.t >= events["swallow"] + .44)
    initial = poses[start]
    previous = poses[start-1]
    camera = cameras[start]
    dt = 1 / fps
    duration = 9.75
    center = initial.center.copy()
    velocity = (center - previous.center) / dt
    attitude = _angles(initial)
    turn_rate = np.angle(np.exp(1j*(attitude - _angles(previous)))) / dt
    material = initial.spine
    swimmer = AxialSwimmer.resume(material.skeleton, previous.spine.skeleton, initial.phase, dt)
    phase = initial.phase
    amplitude = initial.amplitude
    thrust = initial.thrust
    turn_trim = -.062*turn_rate[0]
    pitch_trim = -.026*turn_rate[1]
    current_pose = material.skeleton.angles[:-1]
    free_pose = np.cumsum(_neutral(phase, amplitude, turn_trim, pitch_trim, glide=.18), axis=0)
    muscle_bias = (current_pose-free_pose)/(1. - .48*.18*(1.-U))[:, None]

    # The diver's motion coasts to a stop. The fish heads towards a fixed
    # bearing slightly below the optical axis, remaining clear of the surface.
    course = unit(camera.look + .12*camera.right - .29*camera.up)
    yaw = np.arctan2(course[1], course[0])
    pitch = np.arcsin(course[2])
    drift = (camera.location - cameras[start-4].location) / (4*dt)
    pan = (camera.look - cameras[start-4].look) / (4*dt)
    current = np.array([.010, -.003, .004])
    result, views = list(poses[:start+1]), list(cameras[:start+1])
    for frame in range(start+1, round(duration*fps)):
        elapsed = (frame-start)*dt
        for _ in range(4):
            substep = dt/4
            target = np.array([yaw, pitch, np.clip(-.21*turn_rate[0], -.28, .28)])
            error = np.angle(np.exp(1j*(target-attitude)))
            turn_rate += substep*(14.*error - 6.2*turn_rate)
            attitude += substep*turn_rate
            forward, _, _ = frame_at(*attitude)
            amplitude += -np.expm1(-4*substep)*(.093 - amplitude)
            phase += 2*np.pi*1.63*substep
            muscle_bias *= np.exp(-4.2*substep)
            bone = swimmer.step(phase, amplitude, -.062*turn_rate[0], substep,
                                pitch_bend=-.026*turn_rate[1], trim=muscle_bias, glide=.18)
            sweep = bone.tail_velocity[1]
            slope = -bone.tail_normal[0]/max(.45, bone.tail_normal[1])
            water_velocity = velocity - current
            speed = np.linalg.norm(water_velocity)
            advance = water_velocity @ forward
            load = np.clip(5.5*tail_reaction(sweep, slope, advance), 0., 2.4)
            drive = np.clip(.78 + .55*load + 2.2*(1.07-speed), 0., 3.)
            thrust += -np.expm1(-8*substep)*(drive-thrust)
            stream = unit(water_velocity)
            lift = 1.2*speed**2*(course - (stream@course)*stream)
            cross_flow = water_velocity - advance*forward
            force = thrust*forward + lift - 1.03*speed*water_velocity - 3.7*cross_flow
            velocity += substep*force
            center += substep*velocity

        # Keep individual sardines advecting outside the shot. The consumed
        # sardine stays with the now closed mouth.
        travel = -np.expm1(-1.6*elapsed)/1.6
        school = initial.school + initial.velocity*travel
        school_velocity = initial.velocity*np.exp(-1.6*elapsed)
        attitude_frame = frame_at(*attitude)
        school[initial.consumed] = center + mouth_local(0.) @ attitude_frame
        state = material.state.copy()
        state[:-2] *= np.exp(-4.5*elapsed)
        rake = .23 + (material.dorsal_rake-.23)*np.exp(-4.5*elapsed)
        spine = replace(material, skeleton=replace(bone, dorsal_rake=rake,
                        thoracic_roll=material.thoracic_roll*np.exp(-3.6*elapsed),
                        caudal_twist=material.caudal_twist*np.exp(-4.5*elapsed)),
                        state=state, fork_velocity=None)
        stow = (np.array(initial.pectoral) - [.04,.04,-.20,-.20])*np.exp(-4.5*elapsed)
        result.append(replace(initial, t=frame*dt, center=center.copy(), axes=attitude_frame,
                              spine=spine, school=school, velocity=school_velocity,
                              phase=phase, amplitude=amplitude, thrust=thrust, sweep=sweep,
                              jaw_open=initial.jaw_open*np.exp(-8.*elapsed), mode="retreat",
                              pectoral=tuple(stow+[.04,.04,-.20,-.20]),
                              speed=float(np.linalg.norm(velocity))))
        coast = -.22*np.expm1(-elapsed/.22)
        look = unit(camera.look + coast*pan)
        right = unit(camera.right - look*(camera.right@look))
        views.append(replace(camera, location=camera.location + coast*drift,
                             right=right, up=np.cross(right, look), look=look))
    return result, {**events, "retreat": result[start+1].t}, views
