import sys
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor, Future

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from go2_perception.unitree_navigation_source import (
    StationaryRegistration, UnitreeNavigationSource, interpolate_poses, near_clearance_rays,
    rotate, scan_geometry, yaw_of,
)
from go2_perception.unitree_cloud import ROTATION, TRANSLATION, l1_housing_returns


def test_documented_housing_mask_does_not_expand_to_surrounding_obstacles():
    raw=np.array([[0.,0.,.03],[.02,.02,.06],[.038,0.,.03],
                  [0.,0.,.066],[0.,0.,-.01],[.2,0.,.03],[np.nan,0.,0.]])
    np.testing.assert_array_equal(l1_housing_returns(raw),[True,True,False,False,False,False,False])
    for angle in np.linspace(-np.pi,np.pi,13):
        spun=rotate(np.array([0.,0.,np.sin(angle/2),np.cos(angle/2)]),raw[:6])
        np.testing.assert_array_equal(l1_housing_returns(spun),[True,True,False,False,False,False])


def test_housing_is_removed_before_deskew_without_losing_near_obstacle_or_point_times():
    external=np.column_stack((np.linspace(.43,2.,32),np.zeros(32),np.full(32,-.1)))
    housing=np.array([[0.,0.,.03],[.02,.01,.06]])@ROTATION.T+TRANSLATION
    body=np.vstack((external,housing));raw=(body-TRANSLATION)@ROTATION
    seconds=np.arange(len(body),dtype=np.float32)*.001
    keys=seconds.view(np.uint32).astype(np.uint64)
    points,times=scan_geometry((raw,keys),(body,keys))
    np.testing.assert_array_equal(points,external)
    np.testing.assert_array_equal(times,np.rint(seconds[:32].astype(float)*1e9).astype(np.int64))
    assert points[0,0]==.43  # A genuine near collision return stays present.



def test_missing_near_return_is_added_once_and_keeps_its_measurement_time():
    base = np.column_stack((np.linspace(1., 2., 32), np.zeros(32), np.zeros(32)))
    near = np.array([[.6, .1, -.1]])
    body_raw = np.vstack((base, near))
    raw = (body_raw - TRANSLATION) @ ROTATION
    seconds = (np.arange(33) * .001).astype(np.float32)
    keys = seconds.view(np.uint32).astype(np.uint64)
    points, offsets = scan_geometry((raw, keys), (base, keys[:32]))
    np.testing.assert_allclose(points, body_raw, atol=2e-6)
    assert offsets[-1] == pytest.approx(32_000_000, abs=2)
    points, _ = scan_geometry((raw, keys), (body_raw, keys))
    np.testing.assert_array_equal(points, body_raw)
    with pytest.raises(ValueError, match='transform'):
        scan_geometry((raw, keys), (base + .04, keys[:32]))


def test_deskew_uses_per_point_pose_and_rejects_pose_gaps():
    stamps = np.array([0, 25_000_000, 50_000_000])
    positions = np.array([[0., 0., 0.], [.02, 0., 0.], [.04, 0., 0.]])
    orientations = np.tile([0., 0., 0., 1.], (3, 1))
    orientations[1] *= -1
    query = np.array([10_000_000, 40_000_000])
    offset, rotation = interpolate_poses(stamps, positions, orientations, query)
    points = np.array([[1. - .008, 0., 0.], [1. - .032, 0., 0.]])
    np.testing.assert_allclose(rotate(rotation, points) + offset, [[1., 0., 0.]] * 2)
    with pytest.raises(ValueError, match='gap'):
        interpolate_poses(stamps * 3, positions, orientations, query)


def test_missing_rear_floor_and_obstacle_keep_actual_endpoints_without_body_duplicates():
    base=np.column_stack((np.linspace(1.,2.,32),np.zeros(32),np.zeros(32)))
    rear=np.array([[-.8,.1,-.3],[-1.,-.2,-.12],[-.3,.0,-.3],[-3.2,0.,-.3]])
    body_raw=np.vstack((base,rear))
    raw=(body_raw-TRANSLATION)@ROTATION
    keys=np.linspace(0.,.06,len(raw),dtype=np.float32).view(np.uint32).astype(np.uint64)
    points,offsets=scan_geometry((raw,keys),(base,keys[:32]))
    np.testing.assert_allclose(points,np.vstack((base,rear[:2])),atol=2e-6)
    np.testing.assert_array_equal(offsets,np.rint(keys[:34].astype(np.uint32).view(np.float32).astype(float)*1e9).astype(np.int64))
    points,_=scan_geometry((raw,keys),(body_raw,keys))
    np.testing.assert_allclose(points,body_raw,atol=2e-6)


def test_near_clearance_cloud_keeps_native_rays_only_with_covered_times_and_stable_origin():
    aligned = np.array([[-.8, .12, -.3], [.09, .01, -.35], [2.1, 0., -.3], [.4, 0., -.3]])
    seconds = np.array([.010, .040, .020, .070], dtype=np.float32)
    raw = (aligned @ ROTATION, seconds.view(np.uint32).astype(np.uint64))
    stamps = np.array([0, 25_000_000, 50_000_000])
    positions = np.zeros((3, 3))
    rotations = np.tile([0., 0., 0., 1.], (3, 1))
    args = (raw, 0, 0, stamps[-1], (stamps, positions, rotations))
    points = near_clearance_rays(*args, TRANSLATION, rotations[-1])
    np.testing.assert_allclose(points, aligned[:3], atol=1.e-8)

    positions[:, 0] = [0., .006, .014]
    assert near_clearance_rays(*args, TRANSLATION + positions[-1], rotations[-1]) is None


def test_pending_scan_burst_publishes_the_newest_pose_covered_pair(monkeypatch):
    monkeypatch.setattr('go2_perception.unitree_navigation_source.time.monotonic_ns',
                        lambda: 135_000_000)
    sent = []
    orientation = np.array([0., 0., 0., 1.])
    poses = [(stamp, np.zeros(3), orientation) for stamp in range(25_000_000, 126_000_000, 25_000_000)]
    pairs = {}
    for stamp, end in ((40_000_000, 60_000_000), (90_000_000, 105_000_000),
                       (120_000_000, 140_000_000)):
        pairs[stamp] = {'raw': None, 'body': None,
                        'geometry': (np.zeros((2, 3)), np.array([stamp, end]), stamp, end)}
    pool = ThreadPoolExecutor(max_workers=1)
    source = SimpleNamespace(clock_fault='', clock_offset=0, poses=poses, scans=pairs, last_scan=0,
                             pending_scan=None, scan_worker=pool,
                             pending_clearance=(0,Future()),
                             planar_frame='base_link', publish_geometry=lambda stamp, *_: sent.append(stamp))
    try:
        UnitreeNavigationSource.publish_scan(source)
        source.pending_scan[2].result(timeout=2)
        UnitreeNavigationSource.publish_scan(source)
    finally:
        pool.shutdown(wait=True)
    assert sent == [90_000_000]
    assert not source.pending_clearance[1].done()
    assert list(pairs) == [120_000_000]


def test_deskew_job_does_not_block_callback_polling(monkeypatch):
    from concurrent.futures import Future
    pending = Future()
    source = SimpleNamespace(clock_fault='', clock_offset=0, poses=[1, 2],
                             pending_scan=(42, 0., pending))
    # An unfinished expensive job is polled without reading/decoding clouds or
    # waiting for its result, leaving the executor free for native odometry.
    for _ in range(100):
        UnitreeNavigationSource.publish_scan(source)
    assert source.pending_scan[2] is pending
    assert not pending.done()


def test_moving_origin_skips_optional_ray_deskew_before_decoding_raw_points():
    poses = np.array([0, 25_000_000, 50_000_000])
    positions = np.array([[0., 0., 0.], [.01, 0., 0.], [.02, 0., 0.]])
    rotations = np.tile([0., 0., 0., 1.], (3, 1))
    # No raw array is accessed once the measured origin already moved >5 mm.
    assert near_clearance_rays(None, 0, 0, 50_000_000,
        (poses, positions, rotations), TRANSLATION+positions[-1], rotations[-1]) is None


def test_moving_clearance_preserves_each_origin_and_endpoint_under_turn_and_translation():
    times=np.array([0.,.025,.050],dtype=np.float32)
    stamps=np.rint(times.astype(float)*1e9).astype(np.int64)
    positions=np.array([[0.,0.,0.],[.02,.01,.005],[.04,.02,.01]])
    angles=np.array([0.,.10,.20])
    rotations=np.column_stack((np.zeros(3),np.zeros(3),np.sin(angles/2),np.cos(angles/2)))
    aligned=np.array([[1.,0.,-.3],[.5,.3,-.2],[-1.,.1,-.3]])
    raw=(aligned@ROTATION,times.view(np.uint32).astype(np.uint64))
    from go2_perception.unitree_navigation_source import rotate
    sensor=positions[-1]+rotate(rotations[-1],TRANSLATION)
    rays=near_clearance_rays(raw,0,0,int(stamps[-1]),(stamps,positions,rotations),
                             sensor,rotations[-1],with_origins=True)
    assert rays.shape==(3,6)
    world_origins=rotate(rotations[-1],rays[:,3:])+sensor
    world_ends=rotate(rotations[-1],rays[:,:3])+sensor
    np.testing.assert_allclose(world_origins,positions+rotate(rotations,TRANSLATION),atol=1e-8)
    np.testing.assert_allclose(world_ends,world_origins+rotate(rotations,aligned),atol=1e-8)
    assert np.linalg.norm(rays[0,3:])>.04


def test_stationary_registration_keeps_floor_aligned_and_releases_without_pose_jump():
    registration = StationaryRegistration()

    def update(index, x, z, angle, still):
        q = np.array([0., 0., np.sin(angle/2.), np.cos(angle/2.)])
        return registration.update(index*10_000_000, np.array([x, 0., z]), q, still)

    for index in range(46):
        anchored, heading = update(index, index*.00005, -.10, index*.0004, True)
    assert registration.anchor is not None
    for index in range(46,100):
        held, rotation = update(index, index*.00005, -.10+.0001*index, index*.0004, True)
        np.testing.assert_allclose(held[:2], anchored[:2], atol=1.e-10)
        assert yaw_of(rotation) == pytest.approx(yaw_of(heading))
    assert held[2] != anchored[2]
    released, rotation = update(100, .006, held[2], .041, False)
    assert np.linalg.norm(released[:2] - held[:2]) == pytest.approx(.006 - .00495)
    assert yaw_of(rotation) - yaw_of(heading) == pytest.approx(.041 - .0396)
    assert registration.anchor is None


def test_stationary_registration_does_not_hide_a_native_pose_jump():
    registration = StationaryRegistration()
    orientation = np.array([0., 0., 0., 1.])
    for index in range(47):
        registration.update(index * 10_000_000, np.zeros(3), orientation, True)
    assert registration.anchor is not None
    corrected, _ = registration.update(470_000_000, np.array([.30, 0., 0.]), orientation, True)
    assert registration.anchor is None
    assert corrected[0] == pytest.approx(.30)
