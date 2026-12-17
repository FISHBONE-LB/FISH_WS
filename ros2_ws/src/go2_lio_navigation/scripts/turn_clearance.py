"""Check a padded rectangular Go2 envelope along a commanded turning arc."""

import math
import numpy as np


MINIMUM_TURN_SPEED = .50


def braking_horizon(vx, vy, wz, scan_age=0., reaction=.25,
                    linear_decel=.90, angular_decel=1.50):
    """Equivalent arc time for reaction followed by uniform braking to rest.

    Scaling both axes together retains curvature. The travelled arc during
    linear deceleration is half the stopping time, not an arbitrary 1.5 s
    constant-speed turn beyond the controller's intended manoeuvre.
    """
    stop_time = max(math.hypot(vx, vy)/linear_decel, abs(wz)/angular_decel)
    return max(0., scan_age)+reaction+.5*stop_time


def braking_ratios(vx, vy, wz, minimum_translation=.22):
    """Include the exact gait boundary without ever rounding a command up."""
    speed = math.hypot(vx, vy)
    pivot = speed < .01
    boundary = (MINIMUM_TURN_SPEED / max(MINIMUM_TURN_SPEED, abs(wz))
                if pivot else minimum_translation / speed)
    ratios = (1., .85, .70, .55, .40, .25)
    if 0. < boundary < 1. and boundary not in ratios:
        ratios = sorted((*ratios, boundary), reverse=True)
    for ratio in ratios:
        yield ratio
        if pivot and ratio <= boundary:
            break


def braking_speed_scale(points, vx, vy, wz, half_length, half_width, scan_age=0.,
                        minimum_translation=.22):
    for ratio in braking_ratios(vx, vy, wz, minimum_translation):
        x, y, angular = ratio*vx, ratio*vy, ratio*wz
        horizon = braking_horizon(x, y, angular, scan_age)
        if turn_is_clear(points, x, y, angular, half_length, half_width, horizon):
            return ratio
    return 0.


def arc_collision_time(points, vx, vy, wz, front, half_width, horizon, closing_other=0.,
                       point_closing=None, *, point_velocity=None, first_hit=None):
    """Predict contact along the commanded arc in the acquisition frame.

    Forward closing rates apply only in the frontal corridor. An independent
    crossing check supplies measured XY velocities in the same frame.
    Optionally append the original endpoint index and time of first contact
    for diagnostics, using the same samples as the safety decision.
    """
    cloud = np.asarray(points, dtype=float).reshape(-1, 2)
    if point_velocity is not None:
        velocity = np.asarray(point_velocity, dtype=float)
        if velocity.shape != cloud.shape or not np.isfinite(velocity).all():
            raise ValueError('Expected one finite XY velocity per crossing point')
        fastest = float(np.max(np.hypot(*velocity.T), initial=0.))
    else:
        rates = (np.full(len(cloud),closing_other,dtype=float) if point_closing is None
                 else np.asarray(point_closing,dtype=float))
        fastest=float(np.max(rates)) if len(rates) else 0.
        count = min(len(cloud), len(rates))
        cloud, rates = cloud[:count], rates[:count]
    radius = math.hypot(front, half_width)+(math.hypot(vx, vy)+fastest)*horizon
    nearby = np.sum(cloud*cloud,axis=1) <= radius*radius
    cloud = cloud[nearby]
    if not len(cloud):return math.inf
    steps = max(1, math.ceil(horizon/.04), math.ceil(abs(wz)*horizon/.025))
    if point_velocity is not None:
        steps = max(steps, math.ceil((fastest+math.hypot(vx,vy))*horizon/.025))
    t = horizon*np.arange(steps+1)/steps
    c,s = np.cos(wz*t)[:,None],np.sin(wz*t)[:,None]
    if abs(wz)<1.e-6:
        dx,dy=vx*t,vy*t
    else:
        dx=(vx*s[:,0]+vy*(c[:,0]-1.))/wz
        dy=(vx*(1.-c[:,0])+vy*s[:,0])/wz
    if point_velocity is None:
        closing=np.where((cloud[:,0]>0.)&(np.abs(cloud[:,1])<=.50),rates[nearby],0.)
        px=cloud[None,:,0]-t[:,None]*closing-dx[:,None]
        py=cloud[None,:,1]-dy[:,None]
    else:
        ux, uy = velocity[nearby].T
        px=cloud[None,:,0]+t[:,None]*ux-dx[:,None]
        py=cloud[None,:,1]+t[:,None]*uy-dy[:,None]
    contact = ((np.abs(c*px+s*py) <= front+1.e-12) &
               (np.abs(-s*px+c*py) <= half_width+1.e-12))
    found = np.flatnonzero(contact.any(axis=1))
    if not len(found):
        return math.inf
    at = float(t[found[0]])
    if first_hit is not None:
        column = np.argmax(contact[found[0]])
        first_hit.append((int(np.flatnonzero(nearby)[column]), at))
    return at


def turn_is_clear(points, vx, vy, wz, half_length, half_width, horizon):
    """Return false for even one observed obstacle in the swept rectangle.

    Points and velocities are in base_link at the scan time. This checks known
    returns only; a blind sector is not a source of free-space evidence.
    """
    values = (vx, vy, wz, half_length, half_width, horizon)
    point_model = half_length == 0. and half_width == 0.
    if (not all(math.isfinite(v) for v in values) or horizon <= 0. or
            (not point_model and min(half_length, half_width) <= 0.)):
        return False
    speed = math.hypot(vx, vy)
    radius = math.hypot(half_length, half_width) + speed * horizon
    cloud=np.asarray(points,dtype=float).reshape(-1,2)
    nearby=np.isfinite(cloud).all(axis=1)&(np.hypot(cloud[:,0],cloud[:,1])<=radius)
    cloud=cloud[nearby]
    if not len(cloud):
        return True
    steps = max(1, math.ceil(horizon / .05),
                math.ceil(abs(wz) * horizon / .025), math.ceil(speed * horizon / .02))
    t=horizon*np.arange(steps+1)/steps
    c,s=np.cos(wz*t)[:,None],np.sin(wz*t)[:,None]
    if abs(wz)<1.e-6:
        dx,dy=vx*t,vy*t
    else:
        dx=(vx*s[:,0]+vy*(c[:,0]-1.))/wz
        dy=(vx*(1.-c[:,0])+vy*s[:,0])/wz
    x,y=cloud[None,:,0]-dx[:,None],cloud[None,:,1]-dy[:,None]
    return not bool(np.any((np.abs(c*x+s*y)<=half_length+1.e-12)&
                          (np.abs(-s*x+c*y)<=half_width+1.e-12)))
