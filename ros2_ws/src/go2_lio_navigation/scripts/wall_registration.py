"""Register overlapping stationary L1 views for a reversible wall projection.

Input is measured obstacle XYZ in odom_lio. Never modify odometry, collision
points, ray evidence or the underlying obstacle memory. Only coalesce an old
wall sample with an already occupied surface closer to the current viewpoint.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


# A sparse side/rear sector can disappear in a short L1 sweep. Accumulate
# landmarks at one stop, without extending the age of wall witnesses.
WALL_FRAMES = 32
LANDMARK_FRAMES = 3 * WALL_FRAMES
MAX_FRAME_GAP = .4


def local_xy(points, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return (points[:, :2] - pose[:2]) @ np.array([[c, -s], [s, c]])


def stable_points(frames):
    """Give each 5 cm voxel one vote and require support in both half windows."""
    def voxels(group):
        points = np.concatenate(group)
        return (np.unique(np.floor(points / .05), axis=0) + .5) * .05

    middle = len(frames) // 2
    first, second = voxels(frames[:middle]), voxels(frames[middle:])
    return first[cKDTree(second).query(first, distance_upper_bound=.08)[0] < .08]


def estimate_shift(old, new, pose):
    """Bounded XY registration. Reserve the forward wall for validation."""
    def landmarks(points):
        x, y = local_xy(points, pose).T
        return points[(x < -.25) | (np.abs(y) > 1.35)]

    def spectrum(points):
        # Zero padding exceeds the search radius, so opposite edges cannot meet.
        ij = np.floor((points[:, :2] - pose[:2]) / .04).astype(int) + 144
        ij = ij[np.all((ij >= 12) & (ij < 276), axis=1)]
        image = np.bincount(ij[:, 0]*288 + ij[:, 1], minlength=288*288)
        return rfft2(gaussian_filter(np.sqrt(image.reshape(288, 288)), .95))

    a, b = landmarks(old), landmarks(new)
    if min(len(a), len(b)) < 100:
        return None
    corr = irfft2(spectrum(b) * spectrum(a).conj())
    offsets = np.arange(-9, 10)
    scores = corr[np.ix_(offsets, offsets)]
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    shift = np.array([i-9, j-9]) * .04
    if not .09 <= np.linalg.norm(shift) <= .30 or scores[i, j] < 1.22*scores[9, 9]:
        return None
    # Repeated shelves and long featureless walls can have many similar peaks.
    u, v = np.indices(scores.shape)
    if scores[(u-i)**2 + (v-j)**2 >= 9].max() > .94*scores[i, j]:
        return None
    tree = cKDTree(b)
    before = tree.query(a, distance_upper_bound=.07)[0] < .07
    after = tree.query(a + np.r_[shift, 0.], distance_upper_bound=.07)[0] < .07
    x, y = local_xy(a, pose).T
    sector = np.floor((np.arctan2(y, x) + np.pi) * (4./np.pi)).astype(int) % 8
    previous = np.bincount(sector[before], minlength=8)
    matched = np.bincount(sector[after], minlength=8)
    improved = (matched >= 15) & (matched >= previous + 8) & (matched >= 1.25*previous)
    if improved.sum() < 3 or after.sum() < max(80, 1.3*before.sum()):
        return None
    support = a[after & improved[sector], :2]
    # Require independent directions and a non-collinear spatial baseline.
    if np.linalg.eigvalsh(np.cov(support.T))[0] < .12:
        return None
    return shift


def wall_patch(tree, points, xy, normal, low, high):
    """Require a continuous, vertically supported face, not a post or an edge."""
    patch = points[tree.query_ball_point(xy, .28)]
    if len(patch) < 12:
        return False
    delta = patch[:, :2] - xy
    lateral = delta @ np.array([-normal[1], normal[0]])
    # Reject gaps across a doorway and isolated columns.
    keep = (np.abs(delta @ normal) < .10) & (np.abs(lateral) < .21)
    z = patch[keep, 2]
    if len(z) < 12 or np.ptp(z) < .10 or z.min() > high+.03 or z.max() < low-.03:
        return False
    bins = np.floor(lateral[keep] / .07).astype(int)
    return len(np.unique(bins)) >= 5 and np.any(bins == -1) and np.any(bins == 0)


@dataclass
class Match:
    shift: tuple
    # Original key, original hit time and the occupied cells supporting its new location.
    pairs: dict


def register_walls(old_frames, frames, pose, geometry, since, resolution, sensor,
                   stop_start=None):
    """Worker input is immutable. Missing evidence selects the original map."""
    old, new = stable_points(old_frames), stable_points(frames)
    shift = estimate_shift(old, new, pose)
    if shift is None or not len(geometry):
        return Match((), {})
    # Only registration may use the wider baseline. The current wall must
    # still be visible in both halves of the most recent short window.
    if len(frames) > WALL_FRAMES:
        new = stable_points(frames[-WALL_FRAMES:])
    if not len(new):
        return Match(tuple(shift), {})
    old_tree, new_tree = cKDTree(old[:, :2]), cKDTree(new[:, :2])
    observed = cKDTree(np.concatenate(frames)[:, :2])
    x, y = local_xy(geometry, pose).T
    valid = np.isfinite(geometry[:, [0, 1, 2, 5, 6]]).all(axis=1)
    cutoff = since if stop_start is None else stop_start
    candidates = geometry[valid & (geometry[:, 2] < cutoff) & (x > .65) & (x < 2.4)
                          & (np.abs(y) < .85)]
    fresh = geometry[valid & (geometry[:, 2] >= since)]
    if not len(fresh) or not len(candidates):
        return Match(tuple(shift), {})
    targets = cKDTree(fresh[:, :2])
    in_old = old_tree.query(candidates[:, :2])[0] <= .065
    missing = observed.query(candidates[:, :2])[0] > .06
    normal = -shift / np.linalg.norm(shift)
    pairs = {}
    for cell in candidates[in_old & missing]:
        if len(pairs) >= 128:
            break
        xy = cell[:2]
        proposed = xy + shift
        distance, index = new_tree.query(proposed)
        if distance > .10:
            continue
        face = new[index, :2]
        if np.linalg.norm(face-pose[:2]) + .10 > np.linalg.norm(xy-pose[:2]):
            continue
        if not (wall_patch(old_tree, old, xy, normal, *cell[5:7]) and
                wall_patch(new_tree, new, face, normal, *cell[5:7])):
            continue
        # Also require observed surface between this sensor and the old
        # height band. A similar panel across an open doorway is insufficient.
        panel = new[new_tree.query_ball_point(face, .30)]
        ray = xy - sensor[:2]
        length = np.linalg.norm(ray)
        if length < .3:
            continue
        delta = panel[:, :2] - sensor[:2]
        fraction = delta @ ray / length**2
        cross = np.abs(delta @ np.array([-ray[1], ray[0]])) / length
        blocked = ((fraction > 0.) & (fraction < 1.-.08/length) & (cross < .045) &
                   (panel[:, 2] >= sensor[2]+fraction*(cell[5]-sensor[2])-.04) &
                   (panel[:, 2] <= sensor[2]+fraction*(cell[6]-sensor[2])+.04))
        if np.count_nonzero(blocked) < 2:
            continue
        keys = []
        for row in fresh[targets.query_ball_point(face, .085)]:
            if (row[5] <= cell[6]+.04 and row[6] >= cell[5]-.04 and
                    np.linalg.norm(row[:2]-pose[:2]) + .08 < np.linalg.norm(xy-pose[:2])):
                keys.append(tuple(np.floor(row[:2]/resolution).astype(int)))
        if len(keys) >= 2:
            key = tuple(np.floor(xy/resolution).astype(int))
            pairs[key] = (cell[2], tuple(keys))
    return Match(tuple(shift), pairs)


class WallRegistration:
    """Bounded two-stop registration. Called after publishing the current scan."""

    def __init__(self):
        self.pending = None
        self.frames = deque(maxlen=LANDMARK_FRAMES)
        self.reset()

    def reset(self):
        self.reference = self.latest = None
        self.stamp = None
        self._begin(None)

    def _begin(self, pose):
        self.frames.clear()
        self.origin = pose
        self.generation = object()
        self.next_run = -math.inf
        self.valid_until = -math.inf
        self.match = Match((), {})

    def observe(self, executor, points, pose, sensor, stamp, memory, geometry):
        if self.pending is not None and self.pending.done():
            future, self.pending = self.pending, None
            if self.job_generation is self.generation and stamp <= self.job_stamp + .75:
                self.match = future.result()
                self.valid_until = self.job_stamp + 3.5
        if self.stamp is not None and not 0 < stamp-self.stamp <= MAX_FRAME_GAP:
            self.reset()
        self.stamp = stamp
        if (self.origin is None or math.dist(pose[:2], self.origin[:2]) > .035 or
                abs(math.remainder(pose[2]-self.origin[2], math.tau)) > .045):
            self._begin(tuple(pose))
            self.stop_start = stamp
        if len(points) > 5000:
            self.reset()
            return
        self.frames.append((stamp, points))
        while self.frames and stamp - self.frames[0][0] > 6.5:
            self.frames.popleft()
        if len(self.frames) < WALL_FRAMES or stamp < self.next_run:
            return
        since = self.frames[-WALL_FRAMES][0]
        if not 1.5 <= stamp-since <= 3.:
            return
        batch = tuple(p for _, p in self.frames)
        if self.latest is not None and math.dist(pose[:2], self.latest[0][:2]) >= .32:
            self.reference = self.latest
        self.latest = (tuple(pose), stamp, batch)
        self.next_run = stamp + 2.
        if not self.reference or self.pending is not None:
            return
        previous, at, old_batch = self.reference
        # Bound the trip between stops, not the duration of a stationary
        # observation. After two minutes only an unbroken chain of verified
        # matches may renew; a missing fit, motion or timeout ends the chain.
        renewing = self.match.pairs and stamp <= self.valid_until
        if ((stamp-at > 120. and not renewing) or
                not .32 <= math.dist(pose[:2], previous[:2]) <= 2.
                or abs(math.remainder(pose[2]-previous[2], math.tau)) > .80):
            return
        self.job_generation = self.generation
        self.job_stamp = stamp
        self.pending = executor.submit(register_walls, old_batch, batch, pose, geometry(),
                                       since, memory.resolution, sensor, self.stop_start)

    def merged_keys(self, memory, motion, *, now):
        # The publication timer continues even when observe() stops entirely.
        if (self.stamp is None or not -.05 <= now-self.stamp <= MAX_FRAME_GAP or
                max(now, self.stamp) > self.valid_until):
            return set()
        evidence_time = max(now, self.stamp)
        # Dynamic labels also persist on past trails. A recent coherent
        # displacement vetoes matching, including a person beside a wall.
        active = {}
        for identity, track in motion.tracks.items():
            if not track['dynamic'] or self.stamp-track['stamp'] > .60:
                continue
            trail = [(t, p) for t,p,_ in track['trail'] if self.stamp-t <= .75]
            # Persistent labels can refer to an old trail or a single
            # fragment of a static panel. Require current motion evidence.
            if len(trail) < 4 or trail[-1][0]-trail[0][0] < .18:
                continue
            centers = [p for _, p in trail]
            net = math.dist(centers[-1], centers[0])
            steps = [math.dist(u, v) for u, v in zip(centers, centers[1:])]
            travel = sum(steps)
            # One centroid jump as another part of a wall comes into view
            # does not constitute a moving face. Live hits always veto a merge.
            if net >= .08 and net >= .80*travel and max(steps) <= .75*travel:
                active[identity] = centers

        def moving(key):
            centers = active.get(motion.dynamic_cells.get(key))
            return centers is not None and any(
                math.dist(p, memory.cells[key][:2]) < .65 for p in centers)

        merged = set()
        for key, (original_hit, witnesses) in self.match.pairs.items():
            old = memory.cells.get(key)
            if old is None or old[2] != original_hit or moving(key):
                continue
            hits = 0
            for other in witnesses:
                cell = memory.cells.get(other)
                if (cell is not None and not moving(other) and
                        cell[2] <= self.stamp and evidence_time-cell[2] <= 1.2 and
                        cell[5] <= old[6]+.04 and cell[6] >= old[5]-.04):
                    hits += 1
                    if hits >= 2:
                        merged.add(key)
                        break
        return merged
