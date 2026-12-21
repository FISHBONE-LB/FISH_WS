"""Stable height-coloured voxel clouds shared by the navigation displays."""

import numpy as np
from scipy.spatial import cKDTree
from rclpy.time import Time
from sensor_msgs.msg import PointField
from sensor_msgs_py.point_cloud2 import create_cloud, dtype_from_fields, read_points
from std_msgs.msg import Header
from tf2_ros import TransformException


STRUCTURE_SIZE = .08
STRUCTURE_LOD_SIZES = (.08, .16, .32)
LIVE_SIZE = .08
FIELDS = [PointField(name=name, offset=4 * index, datatype=datatype, count=1)
          for index, (name, datatype) in enumerate((
              ('x', PointField.FLOAT32), ('y', PointField.FLOAT32),
              ('z', PointField.FLOAT32), ('rgb', PointField.UINT32)))]


def cloud_coordinates(message, fields=('x', 'y', 'z')):
    data = read_points(message, field_names=fields)
    points = np.column_stack(tuple(data[field] for field in fields))
    return points[np.isfinite(points[:, :3]).all(axis=1)]


def reference_voxel_indices(points, size=STRUCTURE_SIZE, limit=16000, vertical_size=.05):
    """Bound the transmitted reference before it reaches the UI callback."""
    keys = np.floor(points / np.float32([size, size, vertical_size])).astype(np.int64)
    if len(keys):
        lower = keys.min(axis=0)
        extent = keys.max(axis=0) - lower + 1
        # Normal mapping extents fit an exact integer key. Avoid NumPy's
        # expensive structured XYZ sort on each historical display update.
        if int(extent[0])*int(extent[1])*int(extent[2]) <= np.iinfo(np.int64).max:
            shifted = keys-lower
            packed = (shifted[:, 0]*extent[1]+shifted[:, 1])*extent[2]+shifted[:, 2]
            _, indices = np.unique(packed, return_index=True)
            cells = keys[indices]
        else:
            cells, indices = np.unique(keys, axis=0, return_index=True)
    else:
        cells, indices = keys, np.empty(0, dtype=np.int64)
    if len(cells) > limit:
        # Spatially sorted samples cover the entire reference map. Selecting
        # nearest to world (0,0,0) permanently hid newly explored distant areas.
        selected = np.linspace(0, len(cells)-1, limit, dtype=np.int64)
        cells, indices = cells[selected], indices[selected]
    return cells, indices


def height_voxels(header, points, heights, size, limit, *, measured_xy=False):
    cells, indices = reference_voxel_indices(points, size, limit)
    centers = (cells.astype(np.float32) + .5) * size
    if measured_xy:
        # Keep voxel keys for deduplication only. A wall straddling a cell
        # edge should not gain a full voxel of thickness from XY rounding.
        centers[:, :2] = points[indices, :2]
    # RViz centres its boxes. Align their top surfaces with the measured Z.
    centers[:, 2] = points[indices, 2] - size / 2
    display = np.empty(len(centers), dtype=dtype_from_fields(FIELDS))
    display['x'], display['y'], display['z'] = centers.T
    levels = [0., .08, .10, .30, .65, 1.35]
    height = heights[indices]
    known = np.isfinite(height)
    height = np.where(known,height,0.)
    red = np.where(known,np.interp(height, levels, [47,79,219,245,249,222]),97).astype(np.uint32)
    green = np.where(known,np.interp(height, levels, [136,160,178,204,135,70]),126).astype(np.uint32)
    blue = np.where(known,np.interp(height, levels, [111,112,74,81,83,140]),142).astype(np.uint32)
    display['rgb'] = (red << 16) | (green << 8) | blue
    return create_cloud(header, FIELDS, display)


def historical_voxels(message):
    ground, raised, heights = reference_geometry(message)
    keep=reference_structure_keep(ground,raised,heights)
    raised,heights=raised[keep],heights[keep]
    points = np.concatenate((ground, raised))
    heights = np.concatenate((np.zeros(len(ground)), heights))
    points,heights,_=flat_reference_display(points,heights)
    # A single 3-D box cloud keeps the original map style. Only supported
    # duplicate floor observations are merged; navigation data is untouched.
    return height_voxels(message.header, points, heights, STRUCTURE_SIZE, 16000)


def reference_samples(message):
    fields = ('x', 'y', 'z')
    if any(field.name == 'height_above_ground' for field in message.fields):
        fields += ('height_above_ground',)
    samples = cloud_coordinates(message, fields)
    points = samples[:, :3]
    floor = round(float(np.quantile(points[:, 2], .20)) / .05) * .05 if len(points) else 0.
    heights = points[:, 2] - floor
    if samples.shape[1] == 4:
        # Missing local floor support is unknown, not a height above the
        # lowest part of the entire map. That fallback coloured sloping or
        # drifted floor patches as obstacles as the mapped area grew.
        heights = samples[:, 3].copy()
    return points, heights


def xy_keys(points, size=STRUCTURE_SIZE):
    cells = np.floor(points[:, :2]/size).astype(np.int64)
    if len(cells):
        lower=cells.min(axis=0)
        extent=cells.max(axis=0)-lower+1
        if int(extent[0])*int(extent[1]) <= np.iinfo(np.int64).max:
            shifted=cells-lower
            # Call-local exact lexicographic keys. All comparisons below use
            # subsets of this same array; no structured per-field sort needed.
            return shifted[:,0]*extent[1]+shifted[:,1]
    return np.ascontiguousarray(cells).view([('x', '<i8'), ('y', '<i8')]).ravel()


def reference_geometry(message):
    """Merge low display duplicates only over a measured fitted floor column.

    Metric XYZ remains attached to actual observations. Raised structures and
    samples without fitted-floor support survive. No occupancy data is edited.
    """
    points, heights = reference_samples(message)
    if not any(f.name == 'height_above_ground' for f in message.fields):
        return np.empty((0, 3)), points, heights
    return reference_geometry_arrays(points, heights)


def reference_geometry_arrays(points, heights):
    """Same supported merge before the source's display budget is applied."""
    if not len(points):return np.empty((0,3)), points, heights
    keys = xy_keys(points)
    _, index = np.unique(keys, return_inverse=True)
    reported = heights
    support = np.isfinite(reported) & (np.abs(reported) <= .01)
    # A duplicate low band often falls across a rendering-cell boundary.
    # Require two distinct measured floor columns nearby and agreement with
    # its already fitted plane; retain >=10 cm objects and unknowns.
    floor_indices = np.flatnonzero(support)
    _,first = np.unique(keys[floor_indices],return_index=True)
    floor_indices = floor_indices[first]
    unknown=np.flatnonzero(~np.isfinite(reported))
    if len(floor_indices)>=4 and len(unknown):
        # Late/missing acquisition labels can leave grey speckles on measured
        # ground. Reclassify only an EXISTING point within 2 cm of a broad,
        # coherent patch of four independently observed floor columns.
        # Do not fill empty space, bridge a step, or relabel raised unknowns.
        distance,near=cKDTree(points[floor_indices,:2]).query(
            points[unknown,:2],k=4,distance_upper_bound=.18)
        valid=np.isfinite(distance).all(axis=1)
        ids=unknown[valid];patch=points[floor_indices[near[valid]]]
        if len(ids):
            floor_z=np.median(patch[:,:,2],axis=1)
            xy=patch[:,:,:2]-patch[:,:,:2].mean(axis=1,keepdims=True)
            broad=np.linalg.eigvalsh(np.einsum('nki,nkj->nij',xy,xy)/4.)[:,0]>=.0005
            matched=(np.ptp(patch[:,:,2],axis=1)<=.025)&broad&(
                np.abs(points[ids,2]-floor_z)<=.02)
            ids=ids[matched]
            if len(ids):
                points=points.copy();heights=heights.copy();reported=reported.copy()
                points[ids,2]=floor_z[matched]
                heights[ids]=reported[ids]=0.;support[ids]=True
    candidates = np.flatnonzero(np.isfinite(reported) &
                                (reported > .01) & (reported < .10-1.e-6))
    if len(floor_indices)>=2 and len(candidates):
        distance,neighbours = cKDTree(points[floor_indices,:2]).query(
            points[candidates,:2],k=2,distance_upper_bound=.15)
        neighbours = floor_indices[np.minimum(neighbours,len(floor_indices)-1)]
        expected = points[candidates,2]-reported[candidates]
        coherent = np.isfinite(distance) & (np.abs(points[neighbours,2]-expected[:,None])<=.03)
        snapped = candidates[coherent.all(axis=1)]
        points = points.copy();heights = heights.copy();reported = reported.copy()
        points[snapped,2] -= reported[snapped]
        heights[snapped] = reported[snapped] = 0.
        support[snapped] = True
    floor = np.full(index.max()+1, np.inf)
    np.minimum.at(floor, index[support], points[support, 2])
    floor_at = floor[index]
    low_band = support | (np.isfinite(floor_at) & np.isfinite(reported) &
                (reported >= -.05) & (reported < .10-1.e-6) &
                (np.abs(points[:, 2]-floor_at) < .10-1.e-6))
    chosen = np.flatnonzero(support)
    chosen = chosen[np.lexsort((points[chosen,2],index[chosen]))]
    _, first = np.unique(index[chosen], return_index=True)
    return points[chosen[first]], points[~low_band], heights[~low_band]


def reference_structure_keep(ground,raised,heights):
    """Suppress isolated low history speckles over observed floor for display.

    This never changes reference storage, live sensing or occupancy. Distinct
    occupied voxels (not repeated point density) provide structure support.
    Unknown, tall, connected and unsupported low geometry remains visible.
    """
    keep=np.ones(len(raised),dtype=bool)
    candidates=np.flatnonzero(np.isfinite(heights)&(heights>.08)&(heights<=.15))
    if len(ground)<4 or not len(candidates):return keep
    cells,first=reference_voxel_indices(raised,.08,len(raised),.08)
    neighbours=cKDTree(raised[first]).query_ball_point(raised[candidates],.18,return_length=True)
    candidates=candidates[neighbours<=2]
    if not len(candidates):return keep
    _,unique=np.unique(xy_keys(ground),return_index=True)
    floor=ground[unique]
    if len(floor)<4:return keep
    distance,indices=cKDTree(floor[:,:2]).query(raised[candidates,:2],k=4,distance_upper_bound=.24)
    valid=np.isfinite(distance).all(axis=1)
    candidates=candidates[valid];patch=floor[indices[valid]]
    if not len(candidates):return keep
    expected=raised[candidates,2]-heights[candidates]
    coherent=np.all(np.abs(patch[:,:,2]-expected[:,None])<=.03,axis=1)
    xy=patch[:,:,:2]-patch[:,:,:2].mean(axis=1,keepdims=True)
    covariance=np.einsum('nki,nkj->nij',xy,xy)/4.
    broad=np.linalg.eigvalsh(covariance)[:,0]>=.001
    keep[candidates[coherent&broad]]=False
    return keep


def reference_display_samples(points, heights, center, limit=16000,
                              structure_confirmed=False):
    """Bound total history while keeping dense, observed near-field coverage.

    Coarsen distant geometry into larger boxes instead of dropping arbitrary
    fine floor cells across the whole map. Never invent missing floor returns.
    """
    ground,raised,h = reference_geometry_arrays(points,heights)
    # Multi-view confirmation already rejects isolated transient structure.
    keep = (np.ones(len(h), dtype=bool) if structure_confirmed
            else reference_structure_keep(ground, raised, h))
    # Occlusion and distance are not observations of free space. Only
    # measured clearance at the mapper may remove a confirmed obstacle.
    raised,h=raised[keep],h[keep]
    points = np.concatenate((ground,raised));heights = np.r_[np.zeros(len(ground)),h]
    distance = np.linalg.norm(points[:,:2]-np.asarray(center)[:2],axis=1)
    level = np.where(distance<=3.,0,np.where(distance<=8.,1,2))
    groups=[]
    for i,size in enumerate(STRUCTURE_LOD_SIZES):
        candidates = np.flatnonzero(level==i)
        # Preserve the most raised/unsupported return when coarse geometry
        # shares a voxel with ground; a floor sample cannot hide that object.
        candidates = candidates[np.argsort(-np.nan_to_num(heights[candidates],nan=np.inf),kind='stable')]
        floor=np.isfinite(heights[candidates])&(np.abs(heights[candidates])<=.01)
        observed_floor=candidates[floor]
        _,first=np.unique(xy_keys(points[observed_floor],size),return_index=True)
        observed_floor=observed_floor[first]
        structure=candidates[~floor]
        _,first=reference_voxel_indices(points[structure],size,len(structure),size)
        # Keep both a measured floor and a low object in a coarse cell. They
        # remain separate height-coloured boxes, not a second 2-D overlay.
        groups.append(np.r_[observed_floor,structure[first]])
    counts=np.array([len(g) for g in groups]);quotas=counts.copy()
    if counts.sum()>limit:
        quotas=np.minimum(counts,np.array([int(limit*.65),int(limit*.25),int(limit*.10)]))
        remaining=limit-int(quotas.sum())
        for i in range(3):
            extra=min(remaining,int(counts[i]-quotas[i]));quotas[i]+=extra;remaining-=extra
    selected=[];sizes=[]
    for group,quota,size in zip(groups,quotas,STRUCTURE_LOD_SIZES):
        if len(group)>quota:
            # Preserve observed floor columns before thinning vertical stacks.
            # Keep at least half of a crowded level for actual structures;
            # a large wall must not punch random holes in a measured floor.
            floor=group[np.isfinite(heights[group])&(np.abs(heights[group])<=.01)]
            raised=group[~(np.isfinite(heights[group])&(np.abs(heights[group])<=.01))]
            floor_quota=min(len(floor),max(int(quota)//2,int(quota)-len(raised)))
            if len(floor)>floor_quota:
                floor=floor[np.linspace(0,len(floor)-1,floor_quota,dtype=np.int64)]
            raised_quota=int(quota)-len(floor)
            if len(raised)>raised_quota:
                raised=raised[np.linspace(0,len(raised)-1,raised_quota,dtype=np.int64)]
            group=np.r_[floor,raised]
        selected.extend(group);sizes.extend([size]*len(group))
    selected=np.asarray(selected,dtype=np.int64)
    # Keep the distance-dependent sampling budget, but only enlarge ground
    # tiles. An isolated object must not grow from 8 cm to a 32 cm cube.
    sizes=np.asarray(sizes,dtype=np.float32)
    sizes[~(np.isfinite(heights[selected]) & (np.abs(heights[selected])<=.01))]=STRUCTURE_SIZE
    return points[selected],heights[selected],sizes


def flat_reference_display(points,heights):
    """Flat reference presentation; metric map and navigation stay untouched.

    A shared measured-floor datum removes historic floor bands in rendering.
    Known obstacles retain their height above that floor, not a guessed floor
    label. Unknown geometry stays unknown and uses the datum only for clipping.
    """
    points=np.asarray(points).copy();heights=np.asarray(heights)
    ground=np.isfinite(heights)&(np.abs(heights)<=.01)
    if not ground.any():
        keep=~np.isfinite(heights)|(heights<=2.)
        return points[keep],heights[keep],keep
    floor=float(np.median(points[ground,2]))
    known=np.isfinite(heights)
    keep=np.where(known,heights,points[:,2]-floor)<=2.+1.e-6
    points[known,2]=floor+heights[known]
    points[ground,2]=floor
    return points[keep],heights[keep],keep


def projected_history(data, cells, transform):
    """Coalesce only the measured XYZ portion of a registered old wall cell."""
    if not len(cells) or not len(data):
        return data
    # Match in odometry BEFORE flattening or quantising the historical view.
    # Keep the floor, unclassified geometry and all other height bands.
    candidates = np.flatnonzero(np.isfinite(data[:, 3]) & (data[:, 3] >= .10))
    points = data[candidates, :3]
    q, p = transform.rotation, transform.translation
    axis = np.array([q.x, q.y, q.z])
    cross = np.cross(axis, points)
    points = points + 2 * (q.w * cross + np.cross(axis, cross)) + [p.x, p.y, p.z]
    keys = xy_keys(np.vstack((cells[:, :2], points[:, :2])), .05)
    occupied, lookup = np.unique(keys[:len(cells)], return_index=True)
    wanted = keys[len(cells):]
    idx = np.minimum(np.searchsorted(occupied, wanted), len(occupied)-1)
    bounds = cells[lookup[idx]]
    duplicate = ((occupied[idx] == wanted) & (points[:, 2] >= bounds[:, 2] - .001) &
                 (points[:, 2] <= bounds[:, 3] + .001))
    keep = np.ones(len(data), dtype=bool)
    keep[candidates[duplicate]] = False
    return data[keep]


class WallHistoryView:
    """Re-render the original latched cloud when a reversible merge changes."""
    def __init__(self):
        self.source = None
        self.key = None

    def update(self, message, memory, now, buffer):
        if message is not None:
            self.source = message
        if self.source is None:
            return None
        projection = None
        key = None
        if (memory is not None and memory.header.frame_id == 'odom_lio' and
                memory.width and any(f.name == 'merged_wall' for f in memory.fields) and
                -.05 <= (now.nanoseconds-Time.from_msg(memory.header.stamp).nanoseconds)/1.e9 <= .4):
            try:
                tf = buffer.lookup_transform('odom_lio', self.source.header.frame_id, Time())
                stamp = Time.from_msg(tf.header.stamp)
                if not stamp.nanoseconds or abs(now.nanoseconds-stamp.nanoseconds) <= 400_000_000:
                    rows = cloud_coordinates(memory, ('x','y','z_min','z_max','merged_wall'))
                    cells = rows[(rows[:, 4] == 1.) & np.isfinite(rows).all(axis=1), :4]
                    if len(cells):
                        projection = (cells, tf.transform)
                        key = (cells.tobytes(), tf.transform)
            except TransformException:
                pass  # Restore the original view when the frames cannot be related.
        if message is None and key == self.key:
            return None
        layers = historical_layers(self.source, projection)
        self.key = key
        return layers


def historical_layers(message, projection=None):
    """Three disjoint 3-D detail levels; old publishers remain supported."""
    if not any(f.name=='display_size' for f in message.fields):
        first=historical_voxels(message)
        return [first]+[height_voxels(message.header,np.empty((0,3)),np.empty(0),s,0)
                        for s in STRUCTURE_LOD_SIZES[1:]]
    data=cloud_coordinates(message,('x','y','z','height_above_ground','display_size'))
    if projection is not None:
        data = projected_history(data, *projection)
    points,heights,keep=flat_reference_display(data[:,:3],data[:,3])
    data=data[keep].copy();data[:,:3]=points;data[:,3]=heights
    layers=[]
    for size in STRUCTURE_LOD_SIZES:
        selected=np.isclose(data[:,4],size)
        layers.append(height_voxels(message.header,data[selected,:3],data[selected,3],size,16000))
    return layers


def live_scan_stamp(message, ground, now):
    stamp = Time.from_msg(message.header.stamp)
    age = (now - stamp).nanoseconds / 1e9
    if age > .4 or any(f.name == 'unclassified' for f in message.fields):
        return None, True
    if (age < -.05 or ground is None or ground.header.frame_id != message.header.frame_id or
            abs((Time.from_msg(ground.header.stamp) - stamp).nanoseconds) > 200_000_000):
        return None, False
    return stamp, False


def live_samples(message, ground, transform):
    points = cloud_coordinates(message)
    points = points[np.sum(points[:, :2] ** 2, axis=1) <= 6.0 ** 2]
    p, q = ground.pose.position, ground.pose.orientation
    normal = np.array([2 * (q.x * q.z + q.y * q.w), 2 * (q.y * q.z - q.x * q.w),
                       1 - 2 * (q.x * q.x + q.y * q.y)])
    heights = (points - [p.x, p.y, p.z]) @ normal
    above_ground = (heights >= .05 - 1.e-6)&(heights<=2.+1.e-6)
    points, heights = points[above_ground], heights[above_ground]
    q, p = transform.rotation, transform.translation
    axis = np.array([q.x, q.y, q.z])
    cross = np.cross(axis, points)
    points = points + 2 * (q.w * cross + np.cross(axis, cross)) + [p.x, p.y, p.z]
    return points, heights


def live_voxels(message, ground, transform):
    points, heights = live_samples(message, ground, transform)
    header = Header(stamp=message.header.stamp, frame_id='odom_lio')
    return height_voxels(header, points, heights, LIVE_SIZE, 1800, measured_xy=True)


class RollingLiveVoxels:
    """Keep actual coloured samples only while their 3-D cells are supported.

    All rendering runs in the viewer. Neither cached measurements nor their
    colours feed back into the controller or the historical map.
    """
    def __init__(self, window=.25):
        self.window = window
        self.frames = []
        self.reset()

    def on_memory(self, message):
        self.memory = message if message.header.frame_id == 'odom_lio' else None
        if self.memory is None or not message.width:
            self.confirmed = np.empty((0, 4))

    def reset(self):
        self.frames.clear()
        self.last_stamp = None
        self.memory = None
        self.confirmed = np.empty((0, 4))

    def _retain(self, samples, stamp):
        previous = self.confirmed
        self.confirmed = np.empty((0, 4))
        memory = self.memory
        if memory is None or not memory.width:
            return np.empty((0, 4))
        age = stamp - Time.from_msg(memory.header.stamp).nanoseconds
        if abs(age) > 400_000_000:
            return np.empty((0, 4))
        names = ('x','y','z_min','z_max')
        if any(field.name == 'merged_wall' for field in memory.fields):
            names += ('merged_wall',)
        cells = cloud_coordinates(memory, names)
        if not len(cells):
            return np.empty((0, 4))
        # Match the original endpoints, before rounding to RViz box centres.
        # Empty vertical space between returns must never become a solid wall.
        candidates = np.concatenate((samples, previous))
        keys = xy_keys(np.vstack((cells[:, :2], candidates[:, :2])), .05)
        occupied, lookup = np.unique(keys[:len(cells)], return_index=True)
        wanted = keys[len(cells):]
        idx = np.minimum(np.searchsorted(occupied, wanted), len(occupied)-1)
        bounds = cells[lookup[idx]]
        supported = ((occupied[idx] == wanted) &
                     (candidates[:, 2] >= bounds[:, 2] - .001) &
                     (candidates[:, 2] <= bounds[:, 3] + .001))
        retained = candidates[supported]
        _, first = reference_voxel_indices(retained[:, :3], LIVE_SIZE, 6000)
        # A wall merge only affects rendering of retained samples. Preserve
        # the original measurements for immediate restoration and always
        # draw the recent scans, even if an older projection is in flight.
        self.confirmed = retained[first]
        if len(names) == 5:
            return self.confirmed[bounds[supported, 4][first] == 0.]
        return self.confirmed

    def update(self, message, ground, transform):
        stamp = Time.from_msg(message.header.stamp).nanoseconds
        if self.last_stamp is not None and stamp <= self.last_stamp:
            self.reset()
        self.last_stamp = stamp
        xyz, heights = live_samples(message, ground, transform)
        _, first = reference_voxel_indices(xyz, LIVE_SIZE, 1800)
        current = np.column_stack((xyz[first], heights[first]))
        self.frames = [(s,a) for s,a in self.frames if stamp-s <= self.window*1.e9]
        self.frames.append((stamp,current))
        self.frames = self.frames[-8:]
        # Several recent frames bridge the delay until a second observation
        # confirms a cell. New measurements take precedence over old colours.
        recent = np.concatenate([a for _,a in reversed(self.frames)])
        visible = self._retain(recent, stamp)
        samples = np.concatenate((recent, visible))
        header = Header(stamp=message.header.stamp, frame_id='odom_lio')
        return height_voxels(header, samples[:, :3], samples[:, 3], LIVE_SIZE, 6000, measured_xy=True)

    def expire(self, now, force=False):
        if self.last_stamp is None or (not force and
                now.nanoseconds-self.last_stamp <= 400_000_000):
            return None
        header = Header(stamp=Time(nanoseconds=self.last_stamp).to_msg(),frame_id='odom_lio')
        self.reset()
        return create_cloud(header,FIELDS,np.empty(0,dtype=dtype_from_fields(FIELDS)))
