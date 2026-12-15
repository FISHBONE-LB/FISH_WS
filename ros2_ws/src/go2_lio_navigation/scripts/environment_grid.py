"""Bounded, metric 2.5-D reference-map construction (independent of ROS)."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree


def surface_slopes(elevation, resolution, baseline=.24):
    """Local least-squares planes, independent of adjacent step detection.

    Box sums compute each physical neighbourhood once per input grid, rather
    than solving a new point-cloud fit at every surface cell.
    """
    valid=np.isfinite(elevation)
    y,x=np.indices(elevation.shape,dtype=float);x*=resolution;y*=resolution
    z=np.where(valid,elevation,0.)
    size=2*max(1,int(np.ceil(baseline/resolution)))+1
    def total(values):
        return uniform_filter(values.astype(float),size=size,mode='constant')*size*size
    n=total(valid);safe=np.maximum(n,1.)
    sx,sy,sz=total(x*valid),total(y*valid),total(z)
    xx=total(x*x*valid)-sx*sx/safe;yy=total(y*y*valid)-sy*sy/safe
    xy=total(x*y*valid)-sx*sy/safe
    xz=total(x*z)-sx*sz/safe;yz=total(y*z)-sy*sz/safe
    determinant=xx*yy-xy*xy
    supported=(n>=6)&(np.minimum(xx,yy)/safe>=baseline*baseline/16.)&(determinant>1.e-12)
    denominator=np.where(supported,determinant,1.)
    return np.where(supported,np.degrees(np.arctan(np.hypot(
        (xz*yy-yz*xy)/denominator,(yz*xx-xz*xy)/denominator))),0.)


def cleared_point_mask(points, volumes, tree=None):
    """Re-use confirmed memory clearance on historical reference geometry.

    Volumes are x,y,z_min,z_max,radius in the same frame as the points. They
    contain measured free-space evidence, not a reference-point lifetime.
    """
    points=np.asarray(points).reshape(-1,3)
    volumes=np.asarray(volumes,dtype=float).reshape(-1,5)
    remove=np.zeros(len(points),dtype=bool)
    if not len(points) or not len(volumes):return remove
    if not np.isfinite(volumes).all() or (volumes[:,4]<=0).any():
        raise ValueError('Invalid clear volumes')
    tree=tree if tree is not None else cKDTree(points[:,:2])
    for volume,indices in zip(volumes,tree.query_ball_point(volumes[:,:2],volumes[:,4])):
        indices=np.asarray(indices,dtype=int)
        z=points[indices,2]
        remove[indices[(z>=volume[2])&(z<=volume[3])]]=True
    return remove


def voxel_filter(points, leaf, return_indices=False, prefer=None):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    valid = np.flatnonzero(np.isfinite(points).all(axis=1))
    points = points[valid]
    if len(points) == 0:
        return (points,valid) if return_indices else points
    priority=np.arange(len(points))
    if prefer is not None:
        flags=np.asarray(prefer,dtype=bool)[valid]
        priority=np.r_[np.flatnonzero(flags),np.flatnonzero(~flags)]
    keys = np.floor(points / leaf).astype(np.int64)
    lower, upper = keys.min(axis=0), keys.max(axis=0)
    extent = [int(hi) - int(lo) + 1 for lo, hi in zip(lower, upper)]
    if extent[0] * extent[1] * extent[2] <= np.iinfo(np.int64).max:
        # A single integer voxel id avoids NumPy's much slower three-field
        # structured sort. Preserve the original first point and output order.
        shifted = keys - lower
        packed = (shifted[:, 0] * extent[1] + shifted[:, 1]) * extent[2] + shifted[:, 2]
        _, indices = np.unique(packed[priority], return_index=True)
    else:
        # Keep equality exact even for an unusually large sparse extent.
        _, indices = np.unique(keys[priority], axis=0, return_index=True)
    indices = np.sort(priority[indices])
    return (points[indices],valid[indices]) if return_indices else points[indices]


def reference_floor_echoes(points, heights, floor, upper=.10):
    """Prevent sub-threshold floor echoes becoming raised by a lower historical fit.

    Use only the acquisition plane and nearby, distinct measured floor columns.
    Do not create floor or free space, or touch the live perception cloud.
    """
    discard = np.zeros(len(points), dtype=bool)
    if heights is None or floor is None:
        return discard
    candidates = np.flatnonzero((heights > 0.) & (heights < min(upper, .10) - 1.e-6)
                                & ~floor)
    if not len(candidates):
        return discard
    xy = points[floor, :2]
    if len(xy) < 4:
        return discard
    first = _first_xy_columns(xy, .05)
    xy = xy[first]
    if len(xy) < 4:
        return discard
    d, indices = cKDTree(xy).query(points[candidates, :2], k=8, distance_upper_bound=.22)
    observed = np.isfinite(d)
    ok = observed.sum(axis=1) >= 4
    if not ok.any():
        return discard
    # A single scan line can contain the four nearest returns. Include
    # adjacent lines within the same radius, without extrapolating a floor.
    valid = observed[ok, :, None]
    count = valid.sum(axis=1)
    patch = xy[np.minimum(indices[ok], len(xy)-1)]
    mean = (patch * valid).sum(axis=1) / count
    patch = (patch - mean[:,None,:]) * valid
    covariance = np.einsum('nki,nkj->nij', patch, patch) / count[:,:,None]
    broad = np.linalg.eigvalsh(covariance)[:, 0] >= .0002
    discard[candidates[ok][broad]] = True
    return discard


def reference_self_keep(body_points, heights, front_boundary=.19, ground_tolerance=.05):
    """Match the projector's acquisition-body mask, retaining measured ground.

    This selects new reference inputs only; it never clears a world-map region
    or supplies free-space evidence to navigation memory.
    """
    x,y=body_points[:,:2].T
    own=((x>-.40)&(x<min(.19,front_boundary))&(np.abs(y)<.24)) | (
         (x>=.19)&(x<front_boundary)&(np.abs(y)<.15))
    ground=np.zeros(len(body_points),dtype=bool) if heights is None else (
        np.isfinite(heights)&(heights<=ground_tolerance))
    return ~own | ground


def confirmed_reference_selection(points, ground, origins, selected, near_radius=1., baseline=.20,
                                  return_low_confirmation=False, precise=None):
    """Confirm near-body structure in world voxels using actual viewing origins.

    Far observations, measured ground and translated corroborating views are
    retained. Missing provenance retains geometry. This is static-reference
    admission, never a free-space test or a change to live obstacle sensing.
    """
    if not len(points):return (selected,selected) if return_low_confirmation else selected
    keys=np.floor(points/.08).astype(np.int64)
    low=keys.min(axis=0);extent=keys.max(axis=0)-low+1
    if int(extent[0])*int(extent[1])*int(extent[2])<=np.iinfo(np.int64).max:
        k=keys-low;packed=(k[:,0]*extent[1]+k[:,1])*extent[2]+k[:,2]
        order=np.argsort(packed,kind='stable');starts=np.r_[0,np.flatnonzero(np.diff(packed[order]))+1]
    else:
        order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]))
        starts=np.r_[0,np.flatnonzero(np.any(np.diff(keys[order],axis=0),axis=1))+1]
    inverse=np.empty(len(points),dtype=np.int64)
    inverse[order]=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(points)]))
    unknown=~np.isfinite(origins).all(axis=1)
    far=np.linalg.norm(points[:,:2]-np.nan_to_num(origins),axis=1)>=near_radius
    trusted=np.logical_or.reduceat((ground|unknown|far)[order],starts)
    minimum=np.minimum.reduceat(np.where(unknown[:,None],np.inf,origins)[order],starts,axis=0)
    maximum=np.maximum.reduceat(np.where(unknown[:,None],-np.inf,origins)[order],starts,axis=0)
    translated=np.max(maximum-minimum,axis=1)>=baseline
    if return_low_confirmation:
        # Use physical separation, not quantized observer bins: tiny origin
        # jitter across a bin edge must not manufacture an independent view.
        # A floor sample in the same 8 cm voxel is not corroboration
        # for a low obstacle. Only compare actual structure endpoints.
        valid = ~(ground | unknown)
        minimum=np.minimum.reduceat(np.where(valid[:,None],origins,np.inf)[order],starts,axis=0)
        maximum=np.maximum.reduceat(np.where(valid[:,None],origins,-np.inf)[order],starts,axis=0)
        span=np.max(maximum-minimum,axis=1)>=baseline
        axis=np.argmax(maximum-minimum,axis=1)
        safe=np.where(unknown[:,None],0.,origins)
        projection=safe[np.arange(len(points)),axis[inverse]]
        lo=minimum[np.arange(len(starts)),axis]
        hi=maximum[np.arange(len(starts)),axis]
        indices=np.arange(len(points))
        first=np.minimum.reduceat(np.where(valid & (projection==lo[inverse]),
            indices,len(points))[order],starts)
        last=np.minimum.reduceat(np.where(valid & (projection==hi[inverse]),
            indices,len(points))[order],starts)
        first=np.minimum(first,len(points)-1)
        last=np.minimum(last,len(points)-1)
        # A drifting return can traverse one whole voxel while the robot
        # moves. Require all three locations to agree within 6 cm in 3-D.
        span &= np.linalg.norm(points[first]-points[last],axis=1)<=.06
        from_first = np.linalg.norm(points-points[first[inverse]],axis=1)
        from_last = np.linalg.norm(points-points[last[inverse]],axis=1)
        middle=(valid & span[inverse] &
                (np.linalg.norm(safe-safe[first[inverse]],axis=1)>=.10-1.e-6) &
                (np.linalg.norm(safe-safe[last[inverse]],axis=1)>=.10-1.e-6) &
                (from_first <= .06) & (from_last <= .06))
        third=np.logical_or.reduceat(middle[order],starts)
        if precise is not None:
            # A multi-minute session supplies many opportunities for
            # unrelated low returns to fall in one 8 cm bucket. Record
            # which selected endpoints have a tighter three-view match.
            compact = middle & (from_first <= .03) & (from_last <= .03)
            tight = np.logical_or.reduceat(compact[order], starts)
            tight &= np.linalg.norm(points[first] - points[last], axis=1) <= .03
            group = inverse[selected]
            precise[selected] = tight[group] & (from_first[selected] <= .03) & (from_last[selected] <= .03)
    kept=selected[(trusted|translated)[inverse[selected]]]
    if return_low_confirmation:
        stable=selected[ground[selected] | unknown[selected] | third[inverse[selected]]]
        return kept,stable
    return kept


def _first_xy_columns(points, spacing):
    # One integer sort per local patch. Map coordinates fit in signed
    # 32-bit cell indices even at the finest reference spacing.
    xy = np.floor(points[:, :2] / spacing).astype(np.int64)
    return np.unique((xy[:,0] << 32) | (xy[:,1] & 0xffffffff), return_index=True)[1]


def isolated_floor_returns(points, heights, keep):
    """Only ambiguous low speckles over a broad measured patch need extra votes."""
    ids = np.flatnonzero(keep & (heights >= .10-1.e-6) & (heights <= .13))
    if not len(ids):
        return ids
    raised = points[keep & (~np.isfinite(heights) | (heights > .05))]
    # Count distinct horizontal columns. Protect connected objects as
    # well as any vertical return above the thin band (e.g. a chair leg).
    first = _first_xy_columns(raised, .08)
    tree = cKDTree(raised[first, :2])
    dist, neighbours = tree.query(points[ids,:2], k=3, distance_upper_bound=.18)
    connected = np.isfinite(dist[:,2])
    # Endpoints of a thin connected row can have only one neighbour.
    # Preserve them when that neighbour belongs to a longer structure.
    rows, slots = np.nonzero(np.isfinite(dist[:,:2]) & ~connected[:,None])
    if len(rows):
        adjacent = raised[first[neighbours[rows,slots]], :2]
        linked = tree.query_ball_point(adjacent, .18, return_length=True) >= 3
        connected[rows[linked]] = True
    ids = ids[~connected]
    taller = points[keep & (~np.isfinite(heights) | (heights > .13))]
    if len(taller) and len(ids):
        ids = ids[cKDTree(taller[:,:2]).query(points[ids,:2])[0] > .12]
    if not len(ids):
        return ids
    ground = points[keep & (heights == 0.)]
    columns = _first_xy_columns(ground, .06)
    floor = ground[columns]
    if len(floor) < 6:
        return ids[:0]
    dist, near = cKDTree(floor[:, :2]).query(points[ids, :2], k=6, distance_upper_bound=.22)
    ok = np.isfinite(dist).all(axis=1)
    ids = ids[ok]
    if not len(ids):
        return ids
    patch = floor[near[ok]]
    xy = patch[:,:,:2] - patch[:,:,:2].mean(axis=1,keepdims=True)
    broad = np.linalg.eigvalsh(np.einsum('nki,nkj->nij', xy, xy)/6.)[:,0] >= .0008
    floor_z = points[ids,2] - heights[ids]
    level = np.max(np.abs(patch[:,:,2] - floor_z[:,None]), axis=1) <= .025
    return ids[broad & level]


class ReferenceTileCache:
    """Rebuild only changed world tiles, including neighbouring floor support.

    Inputs are immutable world-cloud arrays indexed by observation identity.
    Replacing/removing one observation invalidates both its old and new tiles;
    loop correction and evidence-based clearing therefore cannot leave ghosts.
    """

    def __init__(self, leaf, tolerance, overlap, tile_size=2.0, near_radius=1., view_baseline=.20):
        self.leaf, self.tolerance, self.overlap = leaf, tolerance, overlap
        self.tile_size = tile_size
        # The anchored fit uses 20 cm seeds out to 65 cm; the legacy fit uses
        # 46 cm neighbourhoods. An 80 cm halo includes complete seed cells.
        self.halo = .80
        self.observations = {}
        self.raw_tiles = {}
        self.raw_mask_tiles = {}
        self.ground_masks = {}
        self.voxel_tiles = {}
        self.voxel_masks = {}
        self.voxel_low_confirmed = {}
        self.voxel_precise = {}
        self.tiles = {}
        self.last_rebuilt_tiles = 0
        self.anchored = None
        self.confirmation = None
        self.near_radius,self.view_baseline=near_radius,view_baseline
        self.observers={}
        self.raw_origin_tiles={}

    def update(self, observations, ground_masks=None, observers=None):
        anchored=ground_masks is not None
        confirmation=observers is not None
        mode_changed=(self.anchored is not None and self.anchored!=anchored) or (
            self.confirmation is not None and self.confirmation!=confirmation)
        self.anchored=anchored
        self.confirmation=confirmation
        observers={} if observers is None else observers
        ground_masks = {} if ground_masks is None else ground_masks
        dirty = set()
        for key in self.observations.keys() - observations.keys():
            _, old_tiles = self.observations.pop(key)
            self.ground_masks.pop(key,None)
            self.observers.pop(key,None)
            for tile in old_tiles:
                del self.raw_tiles[tile][key]
                del self.raw_mask_tiles[tile][key]
                del self.raw_origin_tiles[tile][key]
                dirty.add(tile)
                if not self.raw_tiles[tile]:
                    del self.raw_tiles[tile]
                    del self.raw_mask_tiles[tile]
                    del self.raw_origin_tiles[tile]
        for key, points in observations.items():
            old = self.observations.get(key)
            mask = ground_masks.get(key)
            origins=observers.get(key)
            if not mode_changed and old is not None and old[0] is points and self.ground_masks.get(key) is mask and self.observers.get(key) is origins:
                continue
            flags = np.zeros(len(points),dtype=bool) if mask is None else np.asarray(mask,dtype=bool)
            if flags.shape!=(len(points),):raise ValueError('Ground observations must match keyframe points')
            self.ground_masks[key] = mask
            self.observers[key]=origins
            origin_values=np.full((len(points),2),np.nan) if origins is None else np.asarray(origins)
            if origin_values.shape!=(len(points),2):raise ValueError('Viewing origins must match reference endpoints')
            if old is not None:
                for tile in old[1]:
                    del self.raw_tiles[tile][key]
                    del self.raw_mask_tiles[tile][key]
                    del self.raw_origin_tiles[tile][key]
                    dirty.add(tile)
                    if not self.raw_tiles[tile]:
                        del self.raw_tiles[tile]
                        del self.raw_mask_tiles[tile]
                        del self.raw_origin_tiles[tile]
            keys = np.floor(points[:, :2] / self.tile_size).astype(np.int64)
            order = np.lexsort((keys[:, 1], keys[:, 0]))
            groups = keys[order]
            starts = np.r_[0, np.flatnonzero(np.any(np.diff(groups, axis=0), axis=1)) + 1,
                           len(order)] if len(order) else np.array([0])
            new_tiles = set()
            for start, end in zip(starts[:-1], starts[1:]):
                tile = tuple(groups[start])
                self.raw_tiles.setdefault(tile, {})[key] = points[order[start:end]]
                self.raw_mask_tiles.setdefault(tile,{})[key] = flags[order[start:end]]
                self.raw_origin_tiles.setdefault(tile,{})[key] = origin_values[order[start:end]]
                new_tiles.add(tile)
            dirty.update(new_tiles)
            self.observations[key] = (points, new_tiles)

        # Collapse repeated observations once per raw tile, then share these
        # voxels between all neighbouring floor fits. Dense overlapping scans
        # otherwise get filtered repeatedly for each tile's support halo.
        for tile in dirty:
            if tile in self.raw_tiles:
                entries = list(self.raw_tiles[tile])
                flags = np.concatenate([self.raw_mask_tiles[tile][key] for key in entries])
                raw=np.concatenate([self.raw_tiles[tile][key] for key in entries])
                _,selected=voxel_filter(raw,self.leaf,True,flags)
                if confirmation:
                    origins=np.concatenate([self.raw_origin_tiles[tile][key] for key in entries])
                    precise = np.zeros(len(raw), dtype=bool)
                    selected,stable=confirmed_reference_selection(raw,flags,origins,selected,
                        self.near_radius,self.view_baseline,return_low_confirmation=True,
                        precise=precise)
                    self.voxel_precise[tile] = precise[selected]
                    low_confirmed=np.zeros(len(raw),dtype=bool);low_confirmed[stable]=True
                    self.voxel_low_confirmed[tile]=low_confirmed[selected]
                else:
                    self.voxel_low_confirmed[tile]=np.ones(len(selected),dtype=bool)
                self.voxel_tiles[tile]=raw[selected]
                self.voxel_masks[tile] = flags[selected]
            else:
                self.voxel_tiles.pop(tile, None)
                self.voxel_masks.pop(tile,None)
                self.voxel_low_confirmed.pop(tile,None)
                self.voxel_precise.pop(tile,None)

        # A changed seed can affect the fitted plane in a neighbouring tile.
        affected = {(x + dx, y + dy) for x, y in dirty
                    for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        self.last_rebuilt_tiles = 0
        active = affected & self.raw_tiles.keys()
        for tile in affected-active:self.tiles.pop(tile,None)
        if active:
            # Fit each supported ground neighbourhood once for the union of
            # changed tiles. Re-fitting overlapping halos separately made a
            # stationary refresh rebuild the same floor dozens of times.
            context = {(x+dx,y+dy) for x,y in active
                       for dx in (-1,0,1) for dy in (-1,0,1)} & self.voxel_tiles.keys()
            ordered = sorted(context)
            flags=np.concatenate([self.voxel_masks[t] for t in ordered])
            points,selected = voxel_filter(np.concatenate([self.voxel_tiles[t] for t in ordered]),self.leaf,True,flags)
            measured_floor = flags[selected]
            low_confirmed=np.concatenate([self.voxel_low_confirmed[t] for t in ordered])[selected]
            owned = np.floor(points[:,:2]/self.tile_size).astype(np.int64)
            points = fuse_observed_floor(points, measured_floor)
            if anchored:
                points,heights = anchored_reference_ground(points,measured_floor,self.tolerance,self.overlap)
            else:
                points,heights = flatten_reference_ground(points,self.tolerance,self.overlap)
            # Preserve classification made in the original scan, before
            # historic vertical drift superimposes several floor bands.
            # The flag belongs to the selected endpoint, not a nearby object.
            heights[measured_floor] = 0.
            # A single far view must not turn a near-body transient into a
            # permanent low yellow trail after the dog moves away. This only
            # gates static-reference admission; live obstacles stay immediate.
            keep=~(np.isfinite(heights)&(heights>=.06-1.e-6)&(heights<=.50)&~low_confirmed)
            if confirmation:
                isolated = isolated_floor_returns(points, heights, keep)
                if len(isolated):
                    precise = np.concatenate([self.voxel_precise[t] for t in ordered])[selected]
                    keep[isolated] &= precise[isolated]
            for tile in sorted(active):
                selected = (owned[:,0]==tile[0]) & (owned[:,1]==tile[1]) & keep
                self.tiles[tile] = (points[selected],heights[selected])
                self.last_rebuilt_tiles += 1

        if not self.tiles:
            return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.float32)
        return (np.concatenate([self.tiles[t][0] for t in sorted(self.tiles)]),
                np.concatenate([self.tiles[t][1] for t in sorted(self.tiles)]))


def xy_cell_groups(points, spacing):
    """Exact lexicographic XY groups using a one-dimensional integer sort."""
    keys = np.floor(points[:, :2] / spacing).astype(np.int64)
    lower = keys.min(axis=0)
    extent = keys.max(axis=0)-lower+1
    if int(extent[0])*int(extent[1]) > np.iinfo(np.int64).max:
        return np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    shifted = keys-lower
    packed = shifted[:, 0]*extent[1]+shifted[:, 1]
    codes, inverse, count = np.unique(packed, return_inverse=True, return_counts=True)
    cells = np.column_stack((codes//extent[1], codes%extent[1]))+lower
    return cells, inverse, count


def fuse_observed_floor(points, measured_floor, max_offset=.16):
    """Align conflicting measured floor bands only with broad overlap evidence.

    This changes reference geometry, never native scans, pose graph or safety
    observations. A single raised surface or step edge has no 2-D overlapping
    floor support and cannot activate the correction. Unknown/non-floor points
    retain their exact XYZ, including real low obstacles.
    """
    selected = np.flatnonzero(measured_floor)
    if len(selected) < 24:return points
    floor = points[selected]
    cells, index, _ = xy_cell_groups(floor, .08)
    low = np.full(len(cells), np.inf);high = np.full(len(cells), -np.inf)
    np.minimum.at(low,index,floor[:,2]);np.maximum.at(high,index,floor[:,2])
    overlap = np.flatnonzero((high-low>.06)&(high-low<=max_offset))
    if len(overlap)<6:return points
    centers = (cells[overlap]+.5)*.08
    distance, neighbours = cKDTree(centers).query(centers,k=12,distance_upper_bound=.30)
    valid = np.isfinite(distance)
    xy = centers[np.minimum(neighbours,len(centers)-1)]-centers[:,None,:]
    n = valid.sum(axis=1)
    mean = np.where(valid[:,:,None],xy,0.).sum(axis=1)/np.maximum(n,1)[:,None]
    xy = np.where(valid[:,:,None],xy-mean[:,None,:],0.)
    covariance = np.einsum('nki,nkj->nij',xy,xy)/np.maximum(n,1)[:,None,None]
    broad = (n>=6)&(np.linalg.eigvalsh(covariance)[:,0]>=.002)
    if not broad.any():return points
    supported = np.zeros(len(cells),dtype=bool);supported[overlap[broad]]=True
    fitted,height = flatten_reference_ground(floor,max_offset)
    # The accepted lower plane must itself agree with an actual low return in
    # this same column. Never extrapolate a neighbour over an unobserved hole.
    accept = supported[index] & (height==0.) & (np.abs(fitted[:,2]-low[index])<=.04)
    if not accept.any():return points
    result = points.copy();result[selected[accept],2] = fitted[accept,2]
    return result


def anchored_reference_ground(points, measured_floor, tolerance=.05, low_band=0.):
    """Measure reference heights against acquisition-confirmed ground only.

    An occluded floor must not make a tabletop or the lowest visible box into
    a new green floor. Unsupported/negative geometry remains unknown at its
    original XYZ; no clear rays or navigation occupancy are generated here.
    """
    heights=np.full(len(points),np.nan,dtype=np.float32)
    heights[measured_floor]=0.
    ground=points[measured_floor]
    if len(ground)<4:return points,heights
    spacing=.20
    cells,index,count=xy_cell_groups(ground,spacing)
    order=np.lexsort((ground[:,2],index));starts=np.cumsum(count)-count
    seeds=ground[order[starts+(count-1)//4]]
    if len(seeds)<4:return points,heights
    query,groups,_=xy_cell_groups(points,spacing)
    centers=(query+.5)*spacing
    distance,neighbours=cKDTree(seeds[:,:2]).query(centers,k=16,distance_upper_bound=.65)
    nearby=np.isfinite(distance)
    samples=seeds[np.minimum(neighbours,len(seeds)-1)]
    low=np.sort(np.where(nearby,samples[:,:,2],np.inf),axis=1)[
        np.arange(len(query)),nearby.sum(axis=1)//4]
    # Only use local confirmed-floor surfaces near the same low band. A step
    # or drop need not be interpolated into a ramp to colour an unknown point.
    inlier=nearby&(np.abs(samples[:,:,2]-low[:,None])<=.05)
    n=inlier.sum(axis=1);safe=np.maximum(n,1)
    reference=np.column_stack((centers,np.where(np.isfinite(low),low,0.)))
    local=samples-reference[:,None,:]
    mean=np.where(inlier[:,:,None],local,0.).sum(axis=1)/safe[:,None]
    x,y,z=np.where(inlier[:,:,None],local-mean[:,None,:],0.).transpose(2,0,1)
    xx,yy,xy=(x*x).sum(axis=1),(y*y).sum(axis=1),(x*y).sum(axis=1)
    xz,yz=(x*z).sum(axis=1),(y*z).sum(axis=1)
    determinant=xx*yy-xy*xy
    supported=(n>=4)&(determinant>=.001)&(distance[:,0]<=.30)
    denominator=np.where(supported,determinant,1.)
    sx=(xz*yy-yz*xy)/denominator;sy=(yz*xx-xz*xy)/denominator
    supported&=np.hypot(sx,sy)<=np.tan(np.radians(30.))
    dx,dy=(points[:,:2]-(centers+mean[:,:2])[groups]).T
    floor=(reference[:,2]+mean[:,2])[groups]+sx[groups]*dx+sy[groups]*dy
    residual=points[:,2]-floor
    known=supported[groups]&np.isfinite(residual)&(residual>=-tolerance)
    heights[known]=residual[known]
    flat=known&(np.abs(residual)<tolerance-1.e-6)
    # Only acquisition-confirmed, spatially supported floor establishes this
    # band. It must never promote an unseen surface into a new ground plane.
    flat |= known & (residual >= 0.) & (residual < low_band-1.e-6)
    result=points.copy();result[flat,2]=floor[flat];heights[flat]=0.
    heights[measured_floor]=0.
    return result,heights


def flatten_reference_ground(points, tolerance, overlapping_floor_tolerance=0.):
    """Snap small offsets to a supported local ground plane, in map coordinates."""
    if not len(points):
        return points, np.empty(0, dtype=np.float32)

    # One lower surface sample per 20 cm cell keeps walls and repeated scans
    # from dominating nearby floor returns. Use measured XY for the plane fit.
    spacing = .20
    cells, index, count = xy_cell_groups(points, spacing)
    order = np.lexsort((points[:, 2], index))
    starts = np.cumsum(count) - count
    low = points[order[starts + (count - 1) // 5], 2]
    floor_returns = points[:, 2] <= low[index] + .025
    floor_count = np.bincount(index[floor_returns], minlength=len(cells))
    seeds = points[order[starts + (floor_count - 1) // 2]]
    centers = (cells + .5) * spacing
    distance, neighbors = cKDTree(centers).query(centers, k=16, distance_upper_bound=.46)
    nearby = np.isfinite(distance)
    samples = seeds[np.minimum(neighbors, len(seeds) - 1)]
    local_low = np.sort(np.where(nearby, samples[:, :, 2], np.inf), axis=1)[
        np.arange(len(cells)), nearby.sum(axis=1) // 4]
    inlier = nearby & (np.abs(samples[:, :, 2] - local_low[:, None]) <= .035)
    support = inlier.sum(axis=1)
    local = samples - np.column_stack((centers, local_low))[:, None, :]
    total = np.where(inlier[:, :, None], local, 0.).sum(axis=1)
    mean = total / np.maximum(support, 1)[:, None]
    x, y, z = np.where(inlier[:, :, None], local - mean[:, None, :], 0.).transpose(2, 0, 1)
    xx, yy, xy = (x*x).sum(axis=1), (y*y).sum(axis=1), (x*y).sum(axis=1)
    xz, yz = (x*z).sum(axis=1), (y*z).sum(axis=1)
    determinant = xx*yy - xy*xy
    supported = (support >= 4) & (determinant >= .001)
    denominator = np.where(supported, determinant, 1.)
    slope_x = (xz*yy - yz*xy) / denominator
    slope_y = (yz*xx - xz*xy) / denominator
    supported &= np.hypot(slope_x, slope_y) <= np.tan(np.radians(30.))
    dx, dy = (points[:, :2] - (centers + mean[:, :2])[index]).T
    floor = (local_low + mean[:, 2])[index] + slope_x[index]*dx + slope_y[index]*dy
    height = points[:, 2] - floor

    # Leave unobserved ground and actual steps at their measured heights.
    supported = supported[index]
    flat = supported & (np.abs(height) < tolerance - 1.e-6)
    if overlapping_floor_tolerance > tolerance:
        # A second floor band can accumulate as the robot walks. Snap it
        # only where this same small XY patch also has a measured lower floor.
        # An isolated raised surface retains its measured height.
        _, patch, _ = xy_cell_groups(points, .075)
        floor_seen = np.bincount(patch[supported & (np.abs(height) <= .01)],
                                 minlength=patch.max() + 1) > 0
        flat |= supported & floor_seen[patch] & (height > 0.) & (
            height <= overlapping_floor_tolerance + 1.e-6)
    result = points.copy()
    result[flat, 2] = floor[flat]
    return result, np.where(flat, 0., np.where(supported, height, np.nan)).astype(np.float32)


def pose_matrix(pose):
    """Convert [x, y, z, qx, qy, qz, qw] to a normalized rigid transform."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Invalid mapping pose')
    q = pose[3:]
    norm = np.linalg.norm(q)
    if norm < 1.e-8:
        raise ValueError('Invalid mapping quaternion')
    x, y, z, w = q / norm
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ]
    matrix[:3, 3] = pose[:3]
    return matrix


def transform_points(points, matrix):
    # Reference geometry is already float32; avoid a full float64 cloud and
    # conversion for every keyframe. Tracker/calibration matrices stay double.
    points = np.asarray(points, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def build_layers(points, resolution=0.15, min_points=2, max_extent=60.0,
                 max_slope=30.0, max_step=0.15, max_roughness=0.10,
                 obstacle_height=0.22, previous_bounds=None, floor_noise_tolerance=.01):
    """Return observed heights in metres and terrain costs; unknown stays NaN/-1.

    These persistent layers are reference maps. Unobserved rays are never
    filled as free, and no interpolation fabricates measured terrain.
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return None
    if resolution <= 0 or min_points < 1 or max_extent < resolution:
        raise ValueError('Invalid mapping grid limits')
    lower = np.floor((points[:, :2].min(axis=0) - 0.3) / resolution) * resolution
    upper = np.ceil((points[:, :2].max(axis=0) + 0.3) / resolution) * resolution
    if previous_bounds is not None:
        # Retain grid bounds when a noisy extreme return moves across a cell.
        # Geometry/costs still rebuild, so a corrected pose leaves no obstacle ghost.
        lower = np.minimum(lower, np.asarray(previous_bounds[:2]))
        upper = np.maximum(upper, np.asarray(previous_bounds[2:]))
    lower = np.rint(lower / resolution) * resolution
    upper = np.rint(upper / resolution) * resolution
    span = upper - lower
    clipped = bool((span > max_extent).any())
    if clipped:
        # Bound allocation even if an upstream pose/cloud is corrupt.
        center = np.median(points[:, :2], axis=0)
        lower = np.maximum(lower, np.floor((center - max_extent / 2) / resolution) * resolution)
        upper = np.minimum(upper, lower + max_extent)
    width, height = np.maximum(1, np.ceil((upper - lower) / resolution - 1.e-6).astype(int))
    xy = np.floor((points[:, :2] - lower) / resolution).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    xy = xy[inside]
    z = points[inside, 2].astype(np.float64)
    index = xy[:, 1] * width + xy[:, 0]
    size = int(width * height)
    count = np.bincount(index, minlength=size)
    sums = np.bincount(index, weights=z, minlength=size)
    squares = np.bincount(index, weights=z*z, minlength=size)
    minimum = np.full(size, np.inf)
    maximum = np.full(size, -np.inf)
    np.minimum.at(minimum, index, z)
    np.maximum.at(maximum, index, z)
    known = count >= min_points
    mean = sums / np.maximum(count, 1)
    roughness = np.sqrt(np.maximum(0.0, squares / np.maximum(count, 1) - mean*mean))
    elevation = np.where(known, minimum, np.nan).reshape(height, width)
    step = np.zeros((height, width))
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        ya = slice(max(0, -dy), min(height, height - dy))
        xa = slice(max(0, -dx), min(width, width - dx))
        yb = slice(max(0, dy), min(height, height + dy))
        xb = slice(max(0, dx), min(width, width + dx))
        a = elevation[ya, xa]
        b = elevation[yb, xb]
        difference = np.where(np.isfinite(a) & np.isfinite(b), np.abs(a - b), 0.0)
        step[ya, xa] = np.maximum(step[ya, xa], difference)
        step[yb, xb] = np.maximum(step[yb, xb], difference)
    slope = surface_slopes(elevation,resolution).ravel()
    normalized = np.maximum.reduce([
        slope / max_slope, step.ravel() / max_step, roughness / max_roughness,
    ])
    # Measured differences of a few millimetres should have the same display
    # cost as a perfectly flat cell. Keep genuine steps, slopes and unknowns.
    flat = ((step.ravel() <= floor_noise_tolerance) &
            ((maximum - minimum) <= floor_noise_tolerance) &
            (np.tan(np.radians(slope)) * resolution <= floor_noise_tolerance))
    normalized[flat] = 0.
    normalized[(maximum - minimum) >= obstacle_height] = 1.0
    costs = np.full(size, -1, dtype=np.int8)
    costs[known] = np.where(normalized[known] >= 1.0, 100,
                            np.rint(normalized[known] * 90)).astype(np.int8)
    ys, xs = np.nonzero(known.reshape(height, width))
    surface = np.column_stack([
        lower[0] + (xs + 0.5) * resolution,
        lower[1] + (ys + 0.5) * resolution,
        elevation[ys, xs],
    ]).astype(np.float32)
    return dict(origin=lower, width=int(width), height=int(height), resolution=resolution,
                elevation=elevation.astype(np.float32), costs=costs.reshape(height, width),
                surface=surface, surface_costs=costs[known].astype(np.float32), clipped=clipped)
