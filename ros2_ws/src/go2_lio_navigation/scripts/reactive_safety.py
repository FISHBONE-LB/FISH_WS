"""Immediate scan braking and bounded recovery after a safety intervention."""

import math
from collections import deque
import numpy as np

from turn_clearance import arc_collision_time, braking_horizon, braking_ratios, turn_is_clear


def measured_floor_rays(scan):
    """Internal scan: +inf range with negative intensity is measured floor range.

    Finite obstacle bins retain height metadata. Only actual floor endpoints
    from this same scan supply distance; absent metadata/infinity is unknown.
    """
    if (scan.header.frame_id!='base_link' or len(scan.intensities)!=len(scan.ranges) or
            not math.isfinite(scan.angle_min) or not math.isfinite(scan.angle_increment) or
            scan.angle_increment<=0. or not 0.<scan.range_min<scan.range_max):
        return []
    result=[]
    for i,(r,h) in enumerate(zip(scan.ranges,scan.intensities)):
        d=-h
        if math.isinf(r) and r>0. and math.isfinite(d) and scan.range_min<=d<=scan.range_max:
            a=scan.angle_min+i*scan.angle_increment
            result.append((d*math.cos(a),d*math.sin(a)))
    return result


class ObstacleGeometryCache:
    """Reuse geometry only while its exact scan, memory and accepted pose agree.

    Freshness is deliberately not cached: the caller must check message ages
    on every control tick. Sources are retained to prevent Python id reuse.
    """

    def __init__(self):
        self.scan = self.memory = self.pose = None
        self.supported = None
        self.remembered, self.combined = [], []
        self.remembered_array = np.empty((0, 2))
        self.combined_array = np.empty((0, 2))

    def update(self, scan, memory, pose, supported):
        if (scan is self.scan and memory is self.memory and pose == self.pose and
                supported == self.supported):
            return self.remembered, self.combined
        remembered = []
        if supported and pose is not None:
            px, py, yaw = pose
            c, s = math.cos(yaw), math.sin(yaw)
            delta = memory - (px, py)
            delta = delta[np.sum(delta * delta, axis=1) <= 2.25**2]
            dx, dy = delta[:, 0], delta[:, 1]
            remembered = np.column_stack((c * dx + s * dy, -s * dx + c * dy)).tolist()
        self.scan, self.memory, self.pose, self.supported = scan, memory, pose, supported
        self.remembered, self.combined = remembered, scan + remembered
        self.remembered_array = np.asarray(remembered, dtype=float).reshape(-1, 2)
        self.combined_array = np.asarray(self.combined, dtype=float).reshape(-1, 2)
        return self.remembered, self.combined


def motion_stop_reason(scan_valid, footprint_valid, memory_valid, command_fresh,
                       finite_command, hard_clear, turn_clear):
    """Describe the first blocking condition; idle input is reported separately."""
    for valid, reason in ((scan_valid, 'scan_unavailable'),
                          (footprint_valid, 'footprint_unavailable'),
                          (memory_valid, 'memory_unavailable'),
                          (finite_command, 'invalid_command'),
                          (hard_clear, 'occupied_footprint'),
                          (turn_clear, 'braking_arc_blocked'),
                          (command_fresh, 'command_timeout')):
        if not valid:
            return reason
    return 'none'


class GaitStartupWindow:
    """Bound a transient acceleration ramp; never authorize a steady crawl.

    The caller must additionally verify the full fresh upstream command with
    every live safety constraint. The actual emitted arc is still checked.
    """
    def __init__(self, minimum=.22, duration=.65):
        self.minimum,self.duration=minimum,duration
        self.since=None

    def eligible(self, input_speed, intent_speed, intent_fresh, now):
        if (not all(math.isfinite(v) for v in (input_speed,intent_speed,now)) or
                not intent_fresh or intent_speed<self.minimum or
                input_speed>=self.minimum):
            self.since=None
            return False
        if input_speed<=1.e-6:return False
        if self.since is None or now<self.since:self.since=now
        return now-self.since<=self.duration


def stop_zone_clear(points, front=.51, rear=.51, half_width=.33):
    cloud = np.asarray(points, dtype=float).reshape(-1, 2)
    return not bool(np.any((cloud[:, 0] >= -rear) & (cloud[:, 0] <= front) &
                          (np.abs(cloud[:, 1]) <= half_width)))


class CrossingPrediction:
    """Short-lived crossing evidence from scan-ordered measured returns.

    Associate compact segments in odometry, then express their velocity in
    the latest scan frame. Only the current endpoints are ever projected.
    """
    horizon = .90

    def __init__(self):
        self.reset()

    def reset(self):
        self.stamp = -math.inf
        self.pose = None
        self.segments = []
        self.points = []
        self.projected_points = self.projected_velocities = None
        self.world_motion = np.empty((0,4), dtype="<f4")

    def observe(self, points, heights, stamp, pose):
        dt = stamp - self.stamp
        old, last_pose = self.segments, self.pose
        self.reset()
        if (pose is None or heights is None or not len(points) or
                not all(math.isfinite(v) for v in (*pose, stamp))):
            return
        if (last_pose is None or not .025 <= dt <= .15 or
                math.hypot(pose[0]-last_pose[0], pose[1]-last_pose[1]) > .20 or
                abs(math.remainder(pose[2]-last_pose[2], 2*math.pi)) > .30):
            old = []
        self.stamp, self.pose = stamp, pose
        # Projection marks angular fill/spread with NaN. It remains in all
        # geometric checks but cannot establish the motion of a surface.
        measured = np.isfinite(heights) & (heights > 0.)
        xy = np.asarray(points, dtype=float)[measured]
        if len(xy) < 3:
            return
        z = heights[measured]
        gaps = np.diff(xy, axis=0)
        edges = np.r_[0, np.flatnonzero(np.sum(gaps*gaps, axis=1) > .11**2)+1, len(xy)]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rotation = np.array([[c, -s], [s, c]])
        groups = []
        for start, end in zip(edges, edges[1:]):
            if end-start < 3:
                continue
            group = xy[start:end]
            if not (0. < group[0,0] < 2.5 and abs(group[0,1]) < 1.8):
                continue
            world = group @ rotation.T + pose[:2]
            low, high = world.min(axis=0), world.max(axis=0)
            extent = high-low
            if not .06 <= max(extent) <= .65:
                continue
            groups.append((group, (low+high)*.5, extent, float(np.median(z[start:end]))))
            if len(groups) > 24:
                return
        # Mutual uniqueness prevents two nearby clusters borrowing one
        # another's motion when they merge or split.
        matches = []
        for _, center, extent, height in groups:
            matches.append([j for j,(prev, size, h, _) in enumerate(old)
                            if abs(height-h) <= .08 and
                            math.hypot(*(center-prev)) <= 2.5*dt and
                            max(abs(extent-size)) <= .08])
        owners = [j for choices in matches for j in choices]
        velocities = []
        for (group, center, extent, height), choices in zip(groups, matches):
            velocity = None
            if len(choices) == 1 and owners.count(choices[0]) == 1:
                prev, _, _, prior = old[choices[0]]
                velocity = (center-prev)/dt
                if prior is not None and math.hypot(*(velocity-prior)) <= .50:
                    ux, uy = rotation.T @ ((velocity+prior)*.5)
                    side = float(np.mean(group[:,1]))
                    # Both intervals must show inward motion. A receding
                    # object still receives the ordinary static checks.
                    if (abs(uy) >= .40 and side*uy < 0. and
                            all(math.copysign(1.,uy)*(rotation[:,1] @ v) >= .25
                                for v in (velocity,prior))):
                        self.points.extend(group)
                        velocities.extend([(ux,uy)]*len(group))
            self.segments.append((center, extent, height, velocity))
        # Report both measured and slower crossings in the contact diagnostic.
        # DWB receives only measured motion. Neither forecast caps the speed.
        if self.points:
            speeds = np.asarray(velocities)
            world = np.asarray(self.points) @ rotation.T + pose[:2]
            self.world_motion = np.column_stack((world, speeds @ rotation.T)).astype('<f4')
            self.projected_points = np.asarray(self.points*2)
            self.projected_velocities = np.vstack((speeds, speeds*.5))

    def contact(self, vx, vy, wz, front, width, horizon):
        if not self.points:
            return math.inf
        return arc_collision_time(self.projected_points, vx, vy, wz, front, width,
                                  min(self.horizon, horizon),
                                  point_velocity=self.projected_velocities)


class ClosingApproach:
    """Estimate surface-normal approach after measured ego-motion compensation.

    This is a conservative range-rate guard, not pedestrian identification or
    object tracking. A new nearby return is handled on its first frame too.
    """

    def __init__(self, stop_front=.51, half_width=.50, horizon=1.2):
        self.stop_front, self.half_width, self.horizon = stop_front, half_width, horizon
        self.distance = math.inf
        self.stamp = -math.inf
        self.closing = 0.
        self.points = []
        self.rates = []
        self.tracks = []
        self.pose = None
        self.track_heights = None
        self.crossing = CrossingPrediction()
        self.edge_history = deque(maxlen=3)
        self.edge_reassignments = 0

    def _pivot_edges(self, points, heights, pose, dt):
        """Short history of measured XYZ in odometry for edge correspondence."""
        if (heights is None or pose is None or not all(map(math.isfinite, pose)) or
                self.crossing.points):
            self.edge_history.clear()
            return None
        if self.pose is None or not .025 <= dt <= .11 or math.dist(pose[:2], self.pose[:2]) > .01:
            self.edge_history.clear()
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rotation = np.array([[c, s], [-s, c]])
        xy = np.asarray(points, dtype=float).reshape(-1, 2)
        measured = np.isfinite(heights) & (heights > 0.) & (xy[:,0] > 0.) & (xy[:,0] < 1.5)
        world = np.column_stack((xy[measured] @ rotation + pose[:2], heights[measured]))
        history = self.edge_history
        frames = None
        if (len(history) == 3 and
                .015 <= abs(math.remainder(pose[2]-self.pose[2], math.tau)) <= .18):
            frames = (*history, world, rotation)
        history.append(world)
        return frames

    @staticmethod
    def _reobserved_edges(frames, pose, near, far, height):
        # The far return still exists in this scan. Both endpoints must
        # also have coexisted in each of the two scans preceding the miss.
        first, second, _, current, rotation = frames
        a, b = np.asarray([near, far]) @ rotation + pose[:2]
        def seen(frame, xy):
            return np.any((np.abs(frame[:,2]-height) <= .025) &
                          (np.sum((frame[:,:2]-xy)**2, axis=1) <= .02**2))
        return (seen(current, b) and seen(first, a) and seen(second, a)
                and seen(first, b) and seen(second, b))

    def observe(self, points, stamp, ego_velocity=(0., 0., 0.), ego_pose=None, point_heights=None):
        self.points = list(points)
        distance = min((x for x, y in points if x > 0. and abs(y) <= self.half_width),
                       default=math.inf)
        dt = stamp-self.stamp
        rates, tracks = [], []
        previous = []
        if .02 <= dt <= .25 and all(math.isfinite(v) for v in ego_velocity):
            if (ego_pose is not None and self.pose is not None and
                    all(math.isfinite(v) for v in (*ego_pose,*self.pose))):
                ox,oy,old_yaw=self.pose;nx,ny,new_yaw=ego_pose
                co,so=math.cos(old_yaw),math.sin(old_yaw)
                cn,sn=math.cos(new_yaw),math.sin(new_yaw)
                for px,py,old_rate in self.tracks:
                    dx,dy=co*px-so*py+ox-nx,so*px+co*py+oy-ny
                    previous.append((cn*dx+sn*dy,-sn*dx+cn*dy,old_rate))
            else:
                vx, vy, wz = ego_velocity
                c, s = math.cos(wz*dt), math.sin(wz*dt)
                for px, py, old_rate in self.tracks:
                    px, py = px-vx*dt, py-vy*dt
                    previous.append((c*px+s*py, -s*px+c*py, old_rate))
        # Batch correspondence in NumPy and fit each 5 cm surface neighborhood
        # once per frame. Re-fitting a dense patch for every individual return
        # in Python can block the scan callback far beyond its 15 Hz budget.
        previous = np.asarray(previous, dtype=float).reshape(-1, 3)
        heights = (np.asarray(point_heights,dtype=float) if point_heights is not None else None)
        if heights is not None and heights.shape!=(len(self.points),):
            raise ValueError('Endpoint heights must match the observed points')
        self.crossing.observe(self.points, heights, stamp, ego_pose)
        pivot = self._pivot_edges(self.points, heights, ego_pose, dt)
        self.pose = ego_pose
        self.edge_reassignments = 0
        height_paired = (heights is not None and self.track_heights is not None and
                         len(self.track_heights)==len(previous))
        previous_heights = self.track_heights if height_paired else None
        nearest = {}
        models = {}
        eligible = [(i, x, y) for i, (x, y) in enumerate(self.points)
                    if x > 0. and abs(y) <= self.half_width]
        if eligible and len(previous):
            current = np.asarray([(x, y) for _, x, y in eligible])
            dx = previous[None, :, 0]-current[:, None, 0]
            dy = previous[None, :, 1]-current[:, None, 1]
            distances = dx*dx+dy*dy
            distances[(np.abs(dy) > .06) | (np.abs(dx) > 4.*dt+.03)] = np.inf
            if heights is not None:
                if height_paired:
                    current_heights = heights[[i for i,_,_ in eligible]]
                    dz = np.abs(current_heights[:,None]-previous_heights[None,:])
                    distances[~np.isfinite(dz) | (dz>.06)] = np.inf
                else:
                    distances[:]=np.inf  # First height-tagged observation starts a new track.
            indices = np.argmin(distances, axis=1)
            nearest = {index:int(j) for row, ((index, _, _), j) in
                       enumerate(zip(eligible, indices)) if math.isfinite(distances[row, j])}
        for index, (x, y) in enumerate(self.points):
            candidate = confirmed = 0.
            if index in nearest:
                px, py, old_rate = previous[nearest[index]]
                # Nonrepetitive scanning can slide along a static slanted
                # surface. Nearest-point longitudinal differences then
                # invent incoming motion. Measure normal displacement of
                # a locally supported line instead; reject noisy corners
                # and extrapolation beyond the observed surface.
                key = (math.floor(px/.05), math.floor(py/.05))
                if height_paired:key += (math.floor(heights[index]/.06),)
                if key not in models:
                    cx, cy = (key[0]+.5)*.05, (key[1]+.5)*.05
                    nearby = previous[(previous[:, 0]-cx)**2+
                                      (previous[:, 1]-cy)**2 <= .25**2]
                    if height_paired:
                        spatial = (previous[:,0]-cx)**2+(previous[:,1]-cy)**2<=.25**2
                        nearby = previous[spatial & (np.abs(previous_heights-heights[index])<=.06)]
                    models[key] = (len(nearby), self.surface_model(nearby))
                count, model = models[key]
                candidate = self.model_rate(model, x, y, dt)
                # A single newly close return must still trigger imminent
                # braking without waiting for a supported surface track.
                raw_rate = max(0., (px-x)/dt) if px-x > .03 else 0.
                # A missed edge can otherwise borrow the speed of a different
                # return in a pivot. Never override a fitted moving surface,
                # an existing approach track or an unmatched new hazard.
                if (pivot is not None and candidate is None and old_rate <= .2 and
                        raw_rate > 1. and px-x > .08 and height_paired and
                        abs(previous_heights[nearest[index]]-heights[index]) <= .025 and
                        self._reobserved_edges(pivot, ego_pose, (x,y), (px,py), heights[index])):
                    candidate = 0.
                    self.edge_reassignments += 1
                # Preserve tracking of an isolated thin return if its
                # lateral correspondence is stable. Ambiguous pairs and
                # corners cannot fall back to longitudinal nearest-point
                # motion. As below, a non-imminent rate needs confirmation.
                if candidate is None and count == 1 and abs(py-y) <= .015:
                    candidate = raw_rate
                if (candidate is None and abs(y) <= .25 and
                        x <= self.stop_front+.35 and raw_rate > 1. and
                        (x-self.stop_front)/raw_rate < .25):
                    candidate = raw_rate
                candidate = candidate or 0.
                # Two consistent intervals reject a newly sampled static
                # edge without delaying first-frame geometric braking.
                imminent = candidate > 1. and (x-self.stop_front)/candidate < .25
                if candidate > .2 and (imminent or (
                        old_rate > .2 and abs(candidate-old_rate) < 1.0)):
                    confirmed = max(candidate, old_rate)
            rates.append(float(confirmed))
            if x > 0. and abs(y) <= self.half_width:
                tracks.append((x, y, candidate))
        self.rates, self.tracks = rates, tracks
        self.track_heights = (np.asarray([heights[i] for i,(x,y) in enumerate(self.points)
            if x>0. and abs(y)<=self.half_width]) if heights is not None else None)
        self.closing = max(rates, default=0.)
        self.distance, self.stamp = distance, stamp

    @staticmethod
    def surface_model(points):
        if len(points) < 3:
            return None
        points = np.asarray(points)[:, :2]
        mx, my = points.mean(axis=0)
        centered = points-(mx, my)
        xx, yy = np.mean(centered*centered, axis=0)
        xy = np.mean(centered[:, 0]*centered[:, 1])
        delta = math.hypot(xx-yy, 2*xy)
        major, minor = .5*(xx+yy+delta), max(0., .5*(xx+yy-delta))
        if major < .0003 or minor > .10*major:
            return None
        tangent = .5*math.atan2(2*xy, xx-yy)
        tx, ty = math.cos(tangent), math.sin(tangent)
        nx, ny = -ty, tx
        if nx < 0.:
            nx, ny = -nx, -ny
        if nx < .5:
            return None
        support = centered[:, 0]*tx+centered[:, 1]*ty
        return (mx, my, tx, ty, nx, ny, max(.025, 3*math.sqrt(minor)),
                float(support.min())-.03, float(support.max())+.03)

    @staticmethod
    def model_rate(model, x, y, dt):
        if model is None:
            return None
        mx, my, tx, ty, nx, ny, noise, low, high = model
        along = (x-mx)*tx+(y-my)*ty
        if not low <= along <= high:
            return None
        displacement = nx*(mx-x)+ny*(my-y)
        if displacement <= noise:
            return 0.
        return max(0., nx*displacement/dt)

    @classmethod
    def surface_rate(cls, points, x, y, dt):
        return cls.model_rate(cls.surface_model(points), x, y, dt)

    def scale(self, vx, now, vy=0., wz=0., path_half_width=.33, *, first_hit=None):
        if vx <= 1.e-6 or not math.isfinite(self.distance):
            return 1.
        age = max(0., now-self.stamp)
        contact = arc_collision_time(
            self.points, vx, vy, wz, self.stop_front, path_half_width,
            age+.20+self.horizon, point_closing=self.rates, first_hit=first_hit)
        if not math.isfinite(contact):
            return 1.
        # Reserve 0.20 s before predicted contact for command/physical response.
        available_time = contact-age-.20
        return max(0., min(1., available_time/self.horizon))

    def moving_clear(self, vx, vy, wz, age, front, half_width):
        horizon = age+.25+max(math.hypot(vx,vy)/.90,abs(wz)/1.50)
        if self.closing <= 0.:
            return True
        moving = [(p, rate) for p, rate in zip(self.points,self.rates) if rate > 0.]
        return not math.isfinite(arc_collision_time(
            [p for p,rate in moving],vx,vy,wz,front,half_width,horizon,
            point_closing=[rate for p,rate in moving]))

    def braking_scale(self, vx, vy, wz, now, front, half_width, minimum_translation=.22):
        """Hard recheck after recovery; do not compound the soft TTC fraction.

        Static returns use the existing decelerating swept arc. Longitudinal
        motion covers the response/stopping interval. Lateral forecasts
        only inform DWB steering and diagnostics. Every emitted
        ratio is checked itself, rather than multiplying another soft limit
        into the already limited acceleration ramp on every 20 ms tick.
        """
        age = max(0., now-self.stamp)
        for ratio in braking_ratios(vx, vy, wz, minimum_translation):
            x,y,w = ratio*vx,ratio*vy,ratio*wz
            if not turn_is_clear(self.points,x,y,w,front,half_width,
                                 braking_horizon(x,y,w,age)):
                continue
            if self.moving_clear(x,y,w,age,front,half_width):
                return ratio
        return 0.


def reverse_space_observed(points, half_length, half_width, distance=.15):
    """Finite rear returns must cover all five sectors beyond the swept box.

    NaN/unseen and infinite ranges do not establish how far the rear was
    observed. This is visibility evidence, not a replacement collision check.
    Keep the geometry matched to motion_geometry.hpp.
    """
    cloud=np.asarray(points,dtype=float).reshape(-1,2)
    cloud=cloud[np.isfinite(cloud).all(axis=1)&(cloud[:,0]<0.)]
    if not len(cloud):return False
    angle=np.arctan2(cloud[:,1],-cloud[:,0]);inside=np.abs(angle)<=.75
    cloud,angle=cloud[inside],angle[inside]
    required=np.minimum((half_length+distance+.03)/np.cos(angle),
                        (half_width+.03)/np.maximum(1.e-6,np.abs(np.sin(angle))))
    bins=np.minimum(4,((angle[np.hypot(cloud[:,0],cloud[:,1])>=required]+.75)/.30).astype(int))
    return bool(np.all(np.bincount(bins,minlength=5)>=2))


def _clearance_speed_limits(gap, pure_turn):
    """Match motion_geometry.hpp, retaining the existing near-obstacle curve."""
    start, end = (.06, .20) if pure_turn else (.10, .35)
    blend = max(0., min(1., (gap - start) / (end - start)))
    extra = max(0., min(1., (gap - end) / .20))
    return .40 * (1. + blend) + .10 * extra, .70 * (1. + blend) + .15 * extra


OPEN_SPEED_LIMITS = _clearance_speed_limits(math.inf, False)


def close_clearance_scale(points, vx, vy, wz, half_length=.51, half_width=.33):
    """Keep passing a nearby obstacle slow, without declaring its side unsafe."""
    cloud = np.asarray(points, dtype=float).reshape(-1, 2)
    if math.hypot(vx,vy)<.01 and abs(wz)>1.e-6:
        # A pure turn stays inside the padded body's circumscribed circle.
        # Use its actual clearance, rather than repeatedly throttling because
        # an object is near the front rectangle but outside the whole sweep.
        radius=math.hypot(half_length,half_width)
        clearance=float(np.min(np.hypot(cloud[:, 0],cloud[:, 1])-radius,initial=np.inf))
        _, limit = _clearance_speed_limits(clearance, True)
        return min(1.,limit/abs(wz))
    # Forward passing caution concerns the approaching half of the body.
    # Returns already behind the centre must not hold an otherwise clear
    # departure at minimum gait. Full-body braking still checks rear corners.
    cloud = cloud[(cloud[:, 0] >= 0.) & (cloud[:, 0] <= 1.0)]
    clearance = float(np.min(np.hypot(np.maximum(np.abs(cloud[:, 0])-half_length, 0.),
                                    np.maximum(np.abs(cloud[:, 1])-half_width, 0.)),
                             initial=np.inf))
    # Preserve curvature and never amplify a slower input.
    linear_limit, angular_limit = _clearance_speed_limits(clearance, False)
    speed = math.hypot(vx, vy)
    return min(1., linear_limit/speed if speed > linear_limit else 1.,
               angular_limit/abs(wz) if abs(wz) > angular_limit else 1.)


def anticipated_clearance_limits(points, half_length, half_width, vx, vy, wz, pure_turn=False,
                                 *, allow_straight_pass=True):
    """Soft envelope at current pose and 0.2/0.4/0.6 s along measured motion.

    Match motion_geometry.hpp. Preview changes preference only; it does not
    replace freshness, observed-space, braking or full-body collision checks.
    """
    cloud=np.asarray(points,dtype=float).reshape(-1,2)
    straight_pass = (allow_straight_pass and not pure_turn and math.isfinite(vx+vy+wz) and vx >= .22
                     and abs(vy) <= .03 and abs(wz) <= .10)
    def limits(p):
        if pure_turn:
            gap=float(np.min(np.hypot(p[:,0],p[:,1])-math.hypot(half_length,half_width),initial=np.inf))
        else:
            p=p[(p[:,0]>=0.)&(p[:,0]<=1.)]
            lateral = np.maximum(np.abs(p[:,1])-half_width, 0.)
            gaps = np.hypot(np.maximum(np.abs(p[:,0])-half_length, 0.), lateral)
            gap = float(np.min(gaps, initial=np.inf))
            if straight_pass:
                passing = np.maximum(gaps, lateral + np.clip(lateral-.25, 0., .15))
                forward = float(np.min(passing, initial=np.inf))
                return _clearance_speed_limits(forward, False)[0], _clearance_speed_limits(gap, False)[1]
        return _clearance_speed_limits(gap, pure_turn)
    result=limits(cloud)
    if pure_turn or vx<.10 or not math.isfinite(vx+vy+wz):return result
    for t in (.20,.40,.60):
        angle=wz*t;c,s=math.cos(angle),math.sin(angle)
        dx=vx*t if abs(wz)<1.e-6 else (vx*s-vy*(1.-c))/wz
        dy=vy*t if abs(wz)<1.e-6 else (vx*(1.-c)+vy*s)/wz
        x,y=cloud[:,0]-dx,cloud[:,1]-dy
        future=np.column_stack((c*x+s*y,-s*x+c*y))
        result=tuple(min(a,b) for a,b in zip(result,limits(future)))
    return result


class SmoothCautionLimits:
    """Slew soft limits only. Emergency stop decisions bypass this state."""
    def __init__(self):
        self.value=OPEN_SPEED_LIMITS
        self.target=self.value
        self.last_time=-1.e30

    def update(self,target,now,speed,yaw,ready=True):
        dt=now-self.last_time;self.target=tuple(target)
        if (not ready or not math.isfinite(speed+yaw+now) or
                (abs(speed)<.10 and abs(yaw)<.20) or not 0.<dt<=.15):
            self.value=self.target
        else:
            def axis(wanted,previous,measured,fall,rise):
                if wanted<previous:
                    return max(wanted,min(previous,max(wanted,abs(measured)))-fall*dt)
                return min(wanted,previous+rise*dt)
            self.value=(axis(target[0],self.value[0],speed,.60,.45),
                        axis(target[1],self.value[1],yaw,1.20,.80))
        self.last_time=now
        return self.value


class RejectedGaitEvidence:
    """Report repeated vetoes of the same planned and smoothed body twist."""
    def __init__(self):
        self.stamp = None
        self.command = None

    @staticmethod
    def matches(a, b):
        return (math.hypot(a[0]-b[0], a[1]-b[1]) <= .035 and
                abs(a[2]-b[2]) <= .12 and
                (math.hypot(a[0], a[1]) < .01) == (math.hypot(b[0], b[1]) < .01))

    @classmethod
    def same_attempt(cls, a, b):
        if cls.matches(a, b):
            return True
        # A straight sample and its adjacent shallow steering sample can
        # strike the same post during acceleration. Only join plans already
        # vetoed on separate scans. Never relax the plan vs smoother check.
        return (min(a[0], b[0]) >= .22 and
                math.hypot(a[0]-b[0], a[1]-b[1]) <= .035 and
                max(abs(a[2]), abs(b[2])) <= .16 and
                abs(a[2]-b[2]) <= .16 and a[2]*b[2] >= 0.)

    def observe(self, stamp, planned, smoothed, *, plan_blocked=False):
        if not all(math.isfinite(v) for v in (stamp, *planned, *smoothed)):
            return False
        # A blocked pure pivot on the way up to the planned yaw rate
        # also vetoes that faster pivot. Never transfer a veto between
        # opposite directions, a stopped smoother or a translating arc.
        if math.hypot(*planned[:2]) < .01:
            if (math.hypot(*smoothed[:2]) >= .01 or planned[2]*smoothed[2] <= 0.
                    or abs(smoothed[2]) > abs(planned[2]) + .12):
                return False
        elif not self.matches(planned, smoothed):
            # Smoothing can hold an older twist. Transfer its veto only
            # after the actual planned gait independently failed the gate.
            if (not plan_blocked or math.hypot(*smoothed[:2]) < .01 or
                    planned[0]*smoothed[0] + planned[1]*smoothed[1] <= 0.):
                return False
        if self.stamp is not None and stamp <= self.stamp:
            return False
        confirmed = (self.stamp is not None and 0. < stamp-self.stamp <= .25
                     and self.same_attempt(planned, self.command)
                     and (math.hypot(*planned[:2]) >= .01 or planned[2]*self.command[2] > 0.))
        self.stamp, self.command = stamp, planned
        return confirmed


class GaitTransitionWindow:
    """Permit a brief checked slowdown after established walking, never creep.

    This is only a gait policy exception. The caller still enforces current
    sensing, hard stops and the exact braking arc, without raising any speed.
    Re-arm only after sustained full-gait output, not one oscillating sample.
    """
    def __init__(self, minimum=.22, duration=.12, settle=.10):
        self.minimum,self.duration,self.settle=minimum,duration,settle
        self.reset()

    def reset(self):
        self.above_since=self.below_since=self.last_time=None
        self.armed=False

    def turning_away(self, speed, hit_y, requested, planned, previous, measured):
        """Allow a strong approach reduction only on an established away turn.

        The first reduced sample must still carry 90% of walking speed.
        Subsequent ticks share the original timer in eligible().
        A centred return, yaw reversal or a new turn cannot start this dip.
        """
        if not self.armed or not math.isfinite(speed + hit_y) or abs(hit_y) < .04:
            return False
        if self.below_since is None and speed < .90 * self.minimum:
            return False
        for vx, vy, wz in (requested, planned, previous):
            if (not math.isfinite(vx + vy + wz) or vx <= 0. or abs(vy) > 1.e-6 or
                    wz * hit_y >= 0.):
                return False
        # The previous output already includes approach scaling. It can
        # be smaller than the requested turn as the robot exits an S bend.
        return (planned[0] >= self.minimum and requested[0] >= self.minimum and
                abs(planned[2]) >= .05 and abs(requested[2]) >= .05 and
                measured[0] >= .10 and measured[2] * hit_y < 0.)

    def eligible(self, speed, now, permitted, previous_speed, *, allow_dip=True,
                 finishing_scan=False):
        # Only the final tick of an already reduced away turn may decay
        # another 5% of gait speed. Never increase a capped command or
        # allow a second such tick, even if a timer fires early.
        tail = (finishing_scan and self.below_since is not None and
                .8*self.minimum <= previous_speed < self.minimum and speed <= previous_speed)
        if (not permitted or not math.isfinite(speed) or speed<(.75 if tail else .8)*self.minimum or
                (self.last_time is not None and (now<self.last_time or now-self.last_time>.10))):
            self.reset()
            return False
        self.last_time=now
        if speed>=self.minimum-1.e-6:
            if previous_speed<self.minimum-1.e-6:
                self.above_since=None
                return False
            if self.above_since is None:self.above_since=now
            if now-self.above_since>=self.settle:
                self.armed=True
                self.below_since=None
            return False
        if not allow_dip:
            self.reset()
            return False
        self.above_since=None
        if not self.armed:return False
        if self.below_since is None:self.below_since=now
        return now-self.below_since<self.duration


class ClearanceRecoveryHold:
    """Require sustained clearance after a blocked motion."""

    def __init__(self, clear_seconds=.10):
        self.clear_seconds = clear_seconds
        self.required_seconds = clear_seconds
        self.blocked = False
        self.clear_since = None
        self.last_clear = None

    def block(self, minimum_clear=0.):
        self.required_seconds = max(self.required_seconds, minimum_clear)
        self.blocked = True
        self.clear_since = None

    def allows(self, moving, permitted, now, observed=True):
        if not moving:
            self.clear_since = None
            return True
        if not permitted:
            self.block()
            return False
        if not self.blocked:
            return True
        if not observed:
            self.clear_since = None
            return False
        if (self.clear_since is None or now < self.last_clear or
                (self.required_seconds > self.clear_seconds and now-self.last_clear > .12)):
            self.clear_since = now
        self.last_clear = now
        if now - self.clear_since < self.required_seconds:
            return False
        self.blocked = False
        self.required_seconds = self.clear_seconds
        self.clear_since = None
        return True


class SafetyRecoveryRamp:
    """Apply safety reductions immediately; ramp only recovery accelerations.

    Limit recovery per axis so a small yaw reversal cannot collapse a steady
    forward command. The caller MUST collision-check the resulting arc again:
    independently bounded components can change its curvature. Safety
    reductions and zero commands are never delayed.
    """

    def __init__(self, linear_accel=.70, angular_accel=1.20):
        self.accels = (linear_accel, linear_accel, angular_accel)
        self.previous = (0., 0., 0.)
        self.last_time = None
        self.armed = False

    def preview(self, requested, now, limited):
        dt = 0. if self.last_time is None else max(0., min(.05, now-self.last_time))
        armed = self.armed or limited
        if not all(math.isfinite(x) for x in requested):
            requested, armed = (0., 0., 0.), True
        bounded = list(requested)
        if armed:
            for i, (value, old, acceleration) in enumerate(zip(
                    requested, self.previous, self.accels)):
                if abs(value) > 1.e-6:
                    initial = abs(old) if value*old > 0. else 0.
                    bounded[i] = math.copysign(min(abs(value), initial+acceleration*dt), value)
            if not limited and tuple(bounded) == requested and any(
                    abs(x) > 1.e-6 for x in requested):
                armed = False
        return tuple(bounded), armed

    @staticmethod
    def same_arc(requested, bounded):
        """Recover along the already selected curve within all axis limits.

        Separately ramping yaw and translation can turn a curve into a
        straighter line or a tighter pivot. Only reduce components, and
        leave direction reversals to the ordinary checked transition.
        """
        if not all(math.isfinite(v) for v in (*requested,*bounded)):
            return (0.,0.,0.)
        scale=1.
        for target,limit in zip(requested,bounded):
            if abs(target)>1.e-9:
                scale=min(scale,max(0.,limit/target))
        return tuple(v*scale for v in requested)

    def commit(self, command, now, armed):
        self.previous, self.last_time, self.armed = command, now, armed

    def apply(self, requested, now, limited):
        command, armed = self.preview(requested, now, limited)
        self.commit(command, now, armed)
        return command

    def commit_checked(self, command):
        """Record the command actually emitted after the final arc check."""
        self.previous = tuple(command)
