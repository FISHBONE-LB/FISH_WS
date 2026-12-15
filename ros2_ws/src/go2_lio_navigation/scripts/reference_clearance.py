"""Bounded measured-ray clearing for reference geometry, independent of Nav2 memory."""
import numpy as np
from obstacle_memory_model import MovingRayEvidence


class _RayBatch:
    """Rotate a bounded group independently of the other distance band."""
    def __init__(self, max_points):
        self.max_points = max_points
        self.batch_keys = []
        self.batch_started = None
        self.cursor = 0

    def select(self, points, ids, stamp):
        # Deduplicate before budgeting. Hold a batch long enough to confirm
        # several frames, then rotate so uncleared near points cannot starve
        # the trail behind the robot. The ray test remains equally strict.
        keys,first=np.unique(np.floor(points[ids]/.04).astype(np.int64),axis=0,return_index=True)
        ids=ids[first]
        if len(ids)>self.max_points:
            available={tuple(key):i for key,i in zip(keys,ids)}
            active=[key for key in self.batch_keys if key in available]
            if not active or self.batch_started is None or stamp-self.batch_started>=1.2:
                start=self.cursor%len(ids)
                indices=(np.arange(self.max_points)+start)%len(ids)
                active=[tuple(key) for key in keys[indices]]
                self.cursor=(start+self.max_points)%len(ids)
                self.batch_started=stamp
            self.batch_keys=active
            ids=np.array([available[key] for key in active],dtype=int)
        else:
            self.batch_keys = []
        return ids


class ReferenceRayCleaner:
    def __init__(self, max_points=512, extra_points=128):
        self.near = _RayBatch(max_points)
        self.extra = _RayBatch(extra_points)
        self.pending = {}
        self.last_stamp = None

    def update(self, points, heights, endpoints, origins, plane, center, stamp):
        empty = np.empty((0, 5), dtype=np.float32)
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return empty
        if self.last_stamp is not None and stamp-self.last_stamp > .6:
            self.pending.clear()
        self.last_stamp = stamp
        points, heights = np.asarray(points), np.asarray(heights)
        distance = np.linalg.norm(points[:, :2]-np.asarray(center)[:2], axis=1)
        # Reserve the original near budget. Use a separate batch for the
        # trail and lower returns. Both require identical measured crossings.
        candidate = (np.isfinite(heights) & (heights >= .06-1.e-6) &
                     (heights <= .50) & (distance <= 5.))
        near = (distance <= 3.) & (heights >= .10-1.e-6)
        ids = np.concatenate((
            self.near.select(points, np.flatnonzero(candidate & near), stamp),
            self.extra.select(points, np.flatnonzero(candidate & ~near), stamp)))
        p = points[ids]
        if not len(p):
            self.pending.clear()
            return empty
        evidence = MovingRayEvidence(endpoints, origins)
        free, hit, occluded = evidence.classify_many(
            p[:, :2], p[:, 2]-.04, p[:, 2]+.04, plane, minimum_crossings=2,
            report_occlusion=True)
        keys = np.floor(p/.04).astype(np.int64)
        next_pending, cleared = {}, []
        # The native scan pattern intermittently misses small historical
        # floor echoes. Keep only already measured votes for up to 4 s,
        # never add a vote on a miss. A return, occlusion, empty scan,
        # changed point, graph correction or source gap cancels the series.
        # This is exclusive to reference geometry, never obstacle memory.
        sparse = (heights[ids] >= .10 - 1.e-6) & (heights[ids] <= .13) & (distance[ids] <= 2.)
        for i in np.flatnonzero(free | (sparse & ~hit & ~occluded)):
            key = tuple(keys[i])
            # Several points in one voxel are one observation, never multiple
            # votes. Any current endpoint near the candidate vetoes clearing.
            if key in next_pending:
                continue
            previous = self.pending.get(key)
            if previous is not None and (stamp - previous[0] > 4. or
                    np.max(np.abs(previous[2] - p[i])) > .005):
                previous = None
            if not free[i]:
                if previous is not None:
                    next_pending[key] = previous
                continue
            first, count = (stamp, 1) if previous is None else (previous[0], previous[1]+1)
            next_pending[key] = (first, count, p[i].copy())
            if count >= 3 and stamp-first >= .4:
                cleared.append([p[i, 0], p[i, 1], p[i, 2]-.03, p[i, 2]+.03, .02])
        self.pending = next_pending
        return np.asarray(cleared, dtype=np.float32).reshape(-1, 5)
