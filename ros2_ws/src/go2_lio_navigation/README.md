# Go2 2.5-D navigation

This package brings up the following online mapping and navigation chain:

```text
Unitree factory odometry + timed factory and raw LiDAR returns
        -> Unitree navigation source (odom_lio)
        -> Scan Context + GICP loop detection
        -> GTSAM iSAM2 pose graph (map -> odom_lio)
        -> 2.5-D elevation/traversability grids
        -> Nav2 SmacPlanner2D + DWB or MPPI
```

Both navigation costmaps and the local controller stay in `odom_lio`, while
loop corrections are applied only to `map -> odom_lio`. Map-frame goals and
terrain grids are transformed into that continuous frame. This also prevents
scan obstacle cells from remaining at their old map coordinates after a loop
correction. The saved environment map and RViz fixed frame remain `map`.
In LIO mode, `LatestGoalPose` transforms the clicked point into `odom_lio`
once at its click timestamp, then holds that same local position for the
action. Replans do not move it when the loop backend corrects the map. New
clicks create a new anchor. Stamp zero is used only on this spatial-reference
copy after conversion, so long actions do not expire with TF history. Original
input stays intact for goal-update detection. Non-LIO mode retains map goals.

`odom_lio -> base_link` is the planar navigation pose;
`odom_lio -> base_link_3d` retains the validated physical roll, pitch and height.
The sensor frame is `unitree_lidar_aligned` in Unitree mode and `livox_frame`
in HAP mode, each mounted from `base_link_3d`. The projectors
filter in `base_link_3d` and level only their LaserScan XY into `base_link` using
the matching validated attitude. Genuine obstacle XYZ and ground planes stay
in `base_link_3d`; memory uses their full acquisition pose. A missing fresh
attitude cannot produce a new levelled navigation scan. This keeps scan cells,
terrain, remembered cells, footprint and path at the same world XY during gait.
RViz starts close to an overhead view to prevent measured ground height versus
the planar navigation plane creating a misleading perspective offset. Actual
2.5-D heights remain in the terrain displays and can still be inspected in 3-D.

An unexpected localization source exit latches localization invalid, cancels the active
goal and pauses Nav2 while keeping the owning launch and RViz open. A red fault
message points to the LiDAR/USB connection. Restore the connection and restart
the launch to reinitialize localization; old goals are not resumed in a new
LIO coordinate session. Normal Ctrl+C still closes the whole launch.

The Unitree source pairs raw and factory body clouds by device timestamp.
It validates their factory transform and preserves measured near returns ahead
of the body. Per-point time offsets and bracketing factory odometry deskew
the cloud. Native odometry arrivals align the device clock to the host's
monotonic clock. A bounded correction follows clock drift. ROS timestamps
retain their monotonic ordering, including after host wall-clock changes.
The mapping estimates relative delay and does not measure absolute transport
delay independently.

The Unitree projector supplies `/scan` and `/scan_safety` from the same
ground fit and scan timestamp. The raw near-field stop check remains a direct
subscriber to native clouds. The source reports scan age, rejected frames and
clock state on `/unitree/navigation_source/status`. A cloud dropout suspends
localization and scan outputs. A confirmed clock reset requires a new session.

Unitree loop closure measures travel at the body center. An earlier view can
also be considered after a turn when the robot returns near it with a similar
heading. The independent submaps must still pass GICP overlap, surface-normal
and correction bounds. Accepted loops align the historical map and
`map -> odom_lio`. The local driving frame remains continuous.

Select `lidar_source:=hap` to use the HAP and its IMU with FAST-LIO2.
For a stationary 2.5-D preview use
`bash scripts/run_lio_navigation.sh enable_go2_base:=false enable_nav2:=false`.

## Dependencies and build

The Unitree build uses ROS 2 Humble and GTSAM. Run `bash scripts/build.sh`
from the repository root. Use `bash scripts/build.sh --hap` to also build
the Livox driver and FAST-LIO.

```bash
source /opt/ros/humble/setup.bash
source /home/fishbone/GO2/livox_ws/install/setup.bash
cd /home/fishbone/HAP_ws/ros2_ws
colcon build --symlink-install \
  --packages-up-to fast_lio go2_lio_navigation go2_navigation
source install/setup.bash
```

## Start

DWB is the lower-load default controller. Use the wrapper so CycloneDDS is
bound to the correct Go2 network interface:

Nav2 now starts as standalone servers by default. The optional composed
container reproducibly crashed during Humble lifecycle teardown; use
`nav2_use_composition:=true` only when testing that container. Discovery allows
up to 64 participant indices for the full standalone stack and the UI.

While stationary, the active reference keyframe is refreshed every 0.5 s from
the latest 0.6 s of validated, pose-aligned scans. This replaces the active
observation without growing the optimizer graph. Older keyframes retain their
loop corrections and measured clearing. The driving display processes up to
15 fresh scans per second and replaces one bounded 0.25 s voxel snapshot;
source loss clears that display after 0.4 s. Display accumulation never supplies
navigation clearance or changes sensor timestamps. Native supplemental ray
evidence now reaches 5.5 m; it still requires a stable acquisition origin, and
fast clearing of confirmed moving history out to 2.5 m requires distinct real
3-D crossings and no occupied return. Blind history is retained.

Restart the UI and navigation after updating these modules; an existing
Python process keeps its already imported callbacks and timers.

Operator views hide the loop-corrected travel history and retain only one
current robot marker and the latest `/plan`, alongside the reference map and
live LiDAR snapshot. SLAM keyframes and corrected poses remain available to
mapping and saved maps; hiding the display does not discard that geometry.

In LIO mode the global planner first checks a straight route against the live
grid, including its endpoints and diagonal corner cells. Only fully known,
low-cost space can use this shortcut; obstacles, unknown space and inflated
bands retain the normal Smac search. Route hysteresis now caches the actual
clearance-smoothed output, so a same-goal replan can retain the route that the
controller has been tracking. Walking candidates include a bounded local
speed/curvature neighbourhood to bridge the coarse velocity grid. Collision,
braking, minimum gait and sensor-freshness checks remain mandatory.

Driving views use 8 cm boxes for raised geometry at all distances.
Ground tiles use 8 cm within 3 m, 16 cm up to 8 m and 32 cm beyond.
The three disjoint reference levels share a 16,000-point budget. The
6,000-point live view retains measured 3-D samples and their original
height colours. A separate 10 Hz display stream supplies confirmed 5 cm
cell centres and measured vertical bounds within 6 m. Only supported
samples in the current viewing session can survive the 0.25 s live
window. Missing or stale support drops the overlay. The independent
2 m safety snapshot and controller geometry remain unchanged.

For static history, known 6–50 cm structures need three translated views
with endpoints agreeing within 6 cm. Floor points cannot supply those votes.
For isolated 10–13 cm returns above a broad, level patch of six measured
floor columns, require three viewpoints to agree within 3 cm. Connected
rows, nearby vertical structures and areas without adequate floor support
keep the normal confirmation rule. This affects only static history.
Measured ray clearing reserves 512 candidates for nearby 10–50 cm returns
and 128 more for lower returns and residuals out to 5 m. Each removal
requires two distinct crossing directions on at least three observations
spanning 0.4 s. Current hits veto removal. For 10–13 cm historical
returns within 2 m, the mapper retains positive crossing votes through
intermittent misses for at most four seconds. A miss adds no evidence.
A hit, occluding return, empty scan or a frame gap above 0.6 s resets
the votes. This rule only updates reference geometry.

Ground classifications from the matching acquisition-time fitted plane stay
attached to their selected keyframe endpoints, including through voxelization,
loop correction and clearing. They prevent overlapping historic floor bands
from being recoloured as low obstacles. Unsupported height is neutral rather
than a height guessed from the lowest part of the whole map. Nearby confirmed
floor can merge a duplicate band below 10 cm. Before integrating native
scans, the mapper also excludes sub-threshold echoes above the 5 cm
floor band when at least four nearby floor columns support the same scan.
It retains endpoints at 10 cm and above and those without floor support.
This selection applies to late matching planes as well. The original
live cloud and the motion gate remain independent.
Changed reference tiles share one contextual floor fit instead of repeating
the same fit independently for every overlapping tile halo.

Broad conflicting acquisition-classified ground bands now receive a bounded
reference-only height correction (at most 16 cm). Correction requires multiple
overlapping XY columns spread in two dimensions, a supported local floor fit,
and agreement with an observed low return in the same column. Single-level
steps, narrow step edges, unsupported space and non-ground endpoints retain
their XYZ. This does not change odometry, pose-graph factors, native obstacle
scans or safety memory. A plane arriving late can classify its exact original
selected endpoints for up to two seconds, including frozen keyframes; absent
planes expire without acquisition-time labels while retaining their geometry.

Go2 launch also enables `reference_self_filter` for dense historical inputs.
It uses the same acquisition-body XY boundary as the obstacle projector
(`self_filter_front_x=0.3321600512` for the native L1 mount, 0.19 for HAP),
while retaining matching ground/below-ground returns. Exterior front/side
obstacles are retained. Applying this before keyframe transformation prevents
body-contained returns from accumulating as yellow trails during turns.
Unknown mounting transforms retain geometry. This is not a current-position
world-map eraser and supplies no free-space evidence to obstacle memory.
Direct generic mapper use leaves this robot-specific filter disabled.

The shared Go2 configuration enables `reference_structure_confirmation`.
Non-ground endpoints observed within 1 m of the acquisition body centre enter
the static reference only after an observation of the same 8 cm world voxel
from body positions separated by at least 20 cm in a horizontal axis, or a
view from beyond 1 m. Actual acquisition origins follow their selected dense
endpoints through keyframe refresh, correction and confirmed clearing. The
offset sensor's arc during an in-place body turn does not count as body
translation. Measured ground is immediate; unknown origin provenance retains
geometry. This defers genuine single-view near structures as well as possible
body-relative returns, so live sensing remains necessary. It does not remove
live obstacles or alter Nav2 sensing, memory, clearance or speed limits.
Confirmation is disabled for direct generic mapper use. Updated code/config
requires a mapper restart; no running navigation process is hot-reloaded.

Annotated reference-map inputs now fit local height models using only
acquisition-confirmed ground seeds. A locally lowest visible tabletop, box top
or wall fragment cannot bootstrap a new green floor. Unsupported height and
deep negative residuals stay neutral at their original XYZ. Unlabelled points
can share a ground model only with nearby spatially distributed measured-floor
support; this reference classification supplies no new free-ray evidence.
Voxel selection prefers an actual labelled floor endpoint over an earlier
unclassified endpoint in the same 5 cm voxel. The selected endpoint and its
metadata remain paired; a 10 cm raised return stays in its separate voxel.

Reference tile reconstruction runs on one background worker. There is at most
one in-flight immutable snapshot; new inputs stay in the ROS thread and the
next job takes the latest revision. Completed geometry revisions drive raster
cache invalidation, so an in-flight update cannot permanently hide its result.
Dense body input queues retain 30 samples and matching validated pose/ground
queues retain 64 samples; all original timestamp/freshness checks still apply.
Signal-driven shutdown drains the non-ROS worker before destroying the node.

The navigation display presents measured historical ground on one median
floor datum. Known structure keeps its measured height above that datum;
unknown points remain unknown. This is a visual simplification: metric map
storage, exports and navigation collision geometry retain actual elevations.
Historical and live displays clip known returns above 2 m relative to ground.
Unknown historical heights use the measured datum for clipping only when a
floor is available. Restart both the UI and navigation to reload this display
code and the controller configuration.

The default LIO DWB controller prefers 0.85 m/s in open space. Passing
targets 0.65 m/s when clearance permits. Recovery spins remain capped at
1.0 rad/s. The usual forward ceiling rises from 0.80 to 0.90 m/s as clearance
increases from 35 to 55 cm. During established straight walking (measured
forward speed at least 0.22 m/s, lateral speed up to 0.03 m/s and yaw rate
up to 0.10 rad/s), an obstacle passing alongside can allow 0.80 m/s at
30 cm lateral clearance and 0.90 m/s at 40 cm. This affects only the soft
forward limit. The minimum across all obstacles and predicted poses still
applies. For pure turns the ceiling rises from 1.40 to
1.55 rad/s between 20 and 40 cm outside the padded pivot circle. Braking
and collision checks can slow or stop the robot at any time.

Internal Go2 projections enable `height_in_intensities`: LaserScan intensities
contain height above fitted ground only for the actual nearest endpoint.
Interpolated/spread bins and unsupported heights are NaN. The approach-rate
guard matches height-compatible endpoints, avoiding false incoming motion
between different static height slices. Geometry braking still checks all
scan ranges, including the expanded ranges; native near-field protection is
unchanged. Generic direct projector use keeps height metadata disabled by
default, and legacy scans retain the previous rate-estimation fallback.

```bash
cd /home/fishbone/HAP_ws
bash scripts/run_lio_navigation.sh
```

The DWB path now applies `GaitSafety` clearance/velocity limits before scoring,
keeps useful arc handovers across same-goal replans, and uses a supported
two-wall corridor to set the rectangular body's alignment tolerance. The
footprint critic retains its normal corner-clearance score outside corridors;
inside a supported corridor it suppresses duplicate soft inflation scores
while preserving collision rejection. Footprint, inflation radius and sensor
freshness limits remain unchanged. Diagnostic topics are
`/navigation/controller_diagnostics`, `/navigation/trajectory_diagnostics`,
and `/safety/motion_diagnostics`; the read-only trial recorder includes them.

Rebuild the changed packages with `bash scripts/build_navigation_fluency.sh`
from the project root. Run the synthetic controller/smoother/safety-chain
checks with `bash scripts/check_navigation_fluency.sh`. These tests do not
start a robot base or send robot motion requests. Real gait response, difficult
curved corridors and operation under actual LiDAR/LIO load still require
physical validation.

Use MPPI after the complete stack is stable at low speed:

```bash
bash scripts/run_lio_navigation.sh controller_mode:=mppi
```

For replay or when the HAP driver is already running, add
`start_hap_driver:=false`. To isolate the LIO front end before validating loop
closure, add `enable_loop_closure:=false`; this publishes a static identity
`map -> odom_lio` transform.

Keep the robot stationary through startup (usually 25-30 seconds including
driver discovery, eight seconds of IMU initialization, five seconds of initial
map collection, and the localization-health gate). Wait for a populated map,
healthy localization and active Nav2 before choosing a `Nav2 Goal`; elapsed
time alone does not mean the system is ready. The launch defaults Nav2 logs to `warn` to
avoid dynamic-grid INFO spam; use `nav2_log_level:=info` when debugging Nav2.

## Frames and mounting transform

The default physical transform is:

```text
base_link_3d -> livox_frame: xyz = [0.14, 0.00, 0.13] m, rpy = [0, 0, 0] rad
```

Override it at launch with `hap_x`, `hap_y`, `hap_z`, `hap_roll`, `hap_pitch`,
and `hap_yaw`. The translation and rotation must describe the sensor frame in
`base_link`, not the reverse transform. Measure and calibrate these values on
the actual bracket before autonomous operation.

FAST-LIO currently assumes the HAP LiDAR and its internal IMU are coincident
(`mapping.extrinsic_T/R` are identity). If the driver exposes different
physical LiDAR and IMU frames, replace those values with a calibrated
LiDAR-to-IMU extrinsic.

## Runtime interfaces

| Topic | Purpose |
| --- | --- |
| `/Odometry` | FAST-LIO sensor/IMU odometry |
| `/odom` | base-link odometry consumed by Nav2 |
| `/cloud_registered` | deskewed cloud in `odom_lio` |
| `/cloud_registered_body` | deskewed scan in the HAP body frame |
| `/scan` | deskewed obstacle scan for global geometry |
| `/scan_safety` | current raw HAP projection for local avoidance and emergency braking |
| `/obstacles/deskewed` | genuine filtered XYZ endpoints before scan gap fill or angular spread |
| `/safety/remembered_obstacles` | previously observed occupied cells in `odom_lio`; final motion gate also checks them |
| `/safety/navigation_local` | local terrain grid overlaid with retained obstacle cells |
| `/safety/navigation_global` | global terrain grid overlaid with retained obstacle cells |
| `/safety/obstacle_memory_status` | actual observation age, raw-frame pairing, processing time and memory faults |
| `/loop_closure/status` | accepted/rejected loop status |
| `/loop_closure/corrected_path` | GTSAM-optimized keyframe path |
| `/loop_closure/global_map` | optimized 3-D keyframe map |
| `/traversability/local` | rolling local terrain-cost grid in `odom_lio` |
| `/traversability/global` | recent terrain-cost grid in `odom_lio`; optional pose-graph mode uses `map` |
| `/traversability/terrain_surface` | live measured metric-height terrain with cost intensity |
| `/safety/cleared_obstacle_volumes` | confirmed free volumes shared with the environment reference |
| `/elevation/local` | encoded local relative-height grid |
| `/mapping/environment_map` | persistent reference terrain/occupancy grid |
| `/mapping/environment_cloud` | accumulated room/wall/furniture geometry |
| `/mapping/terrain_surface` | actual metric-height surface; intensity is terrain cost |
| `/mapping/save` | Trigger service exporting a unique session folder |

The Unitree projector checks low front returns again before publishing XYZ
to the display and obstacle memory. At heights of 10 to 12 cm and forward
distances over 53 cm through 1 m, within 27.5 cm of the centreline, a compact
group in a single frame can be a near-floor echo. A point in this region
must match within 4 cm in odometry in two of the three preceding accepted
scans within 240 ms. Empty frames count as misses.

On the L1, a surface can alternate between below-threshold and 10–14 cm
returns for one or two scans at a time. Within 19 cm to 1 m forward and
35 cm either side, three lower samples above 2.5 cm and up to 8.5 cm
trigger a stricter XYZ check. Samples must be within 5.5 cm in odometry XY
in the current or previous three scans. For the first two scans after a
reset the radius is 18 cm because the first sweep may already be high.
In this case the obstacle must match both preceding scans within 4 cm.
Flat floor alone does not trigger this check. A return above the applicable
band (14 cm or 12 cm) within 7 cm in XY preserves the base of a taller
object immediately. Missing pose or floor support bypasses the check.
For other front returns up to 18 cm high, an isolated hit over six
distinct 1 cm floor patches within a 5 cm radius needs one prior match
within 4 cm before entering XYZ. This applies from 19 cm to 1 m forward
within 27.5 cm of the centreline. A second distinct obstacle sample
within 7 cm horizontally bypasses this additional check.
Both live laser scans, the independent raw near guard and the original
ground threshold remain unchanged. The check creates no clearing rays and never deletes old cells.
The normal memory confirmation below still applies to the resulting XYZ.

Unitree LIO navigation enables obstacle memory by default. HAP retains
its previous opt-in setting. An explicit `use_obstacle_memory` launch argument
overrides either default. A new Unitree cell needs observations 35–300 ms
apart in the same 5 cm world cell with compatible height intervals.
Live braking still responds to the first hit. The raw `/scan_safety`
lane remains at 15 Hz. Occupied cells are written from genuine deskewed XYZ
endpoints, paired by acquisition timestamp with full 6-DoF `/Odometry_validated`
from the localization bridge. This stream is published only after the same
freshness, jump and startup checks that admit navigation odometry. Memory does
not wait for the equivalent dynamic TF to traverse a second callback queue.
Custom `full_pose_topic` inputs retain the independent timestamped TF check.

With the default Unitree input, `obstacle_memory` enables
`register_wall_history` on startup. After two stationary observations
0.32–2 m apart, a background worker compares 32 scans per stop. It estimates
a bounded horizontal translation from side and rear landmarks. At least
three angular sectors must improve, with spatially distributed support and
an unambiguous correlation peak. A single wall cannot provide this evidence.
The forward patch must independently match the old surface, including
measured height, lateral extent, ray occlusion and at least two recent
occupied cells. A new observation at the old cell overrides the match.

Only the local and global navigation grid overlays and retained live display
samples coalesce duplicates. An otherwise free cell at the old position
becomes unknown. Existing terrain costs and other occupied cells take
precedence. The optional `merged_wall` field on
`/visualization/confirmed_obstacle_cells` allows the viewer to restore
the original samples. Fresh hits always display. Moving away, invalid poses
or expired evidence withdraw the projection. No correction is applied to
TF, the pose stream, collision points, saved memory or exported reference
maps. Inspect `wall_shift_xy_m` and `merged_wall_cells` on
`/safety/obstacle_memory_status` for the estimate and active merge count.

The bridge keeps only the newest queued odometry. A timestamp-only delay still
closes the physical motion gate at the original 0.30-second age limit, without
cancelling the goal or clearing maps during the bounded input-timeout interval.
A new pose passing all geometry/jump checks can release that temporary hold
immediately. Persistent input loss, future timestamps and genuine localization
faults retain the cancellation/clear behavior. Rejected poses are never forwarded
or restamped.
The FAST-LIO synchronizer likewise discards an expired LiDAR frame before
consuming IMU. If a frame expires between synchronization and validation, its
unprocessed IMU prefix is returned ahead of newer samples. A scheduling spike
therefore cannot permanently stop localization just because one otherwise
valid frame crossed the 300 ms age limit. Future/invalid timestamps, IMU gaps,
non-finite measurements and estimator/matching failures retain their guards.
Latest-frame subscriptions and arrival-triggered processing avoid stale
observation queues. New occupied evidence publishes before motion classification;
tracking receives the original pre-hit memory snapshot. The 15 Hz
timer repeats its actual acquisition timestamp, and background clearing runs
separately from occupied writes. The final scan/memory gate also consumes only
the newest queued sensor message and transforms remembered points in a batch.
It reuses numeric obstacle arrays between source updates and skips predicted
motion arcs for zero commands while still checking freshness and publishing stop.
Artificial scan gap-fill/spread
points are never persisted. Each occupied cell retains measured world-height
bounds from its first observation; roll, pitch and height are included before
projecting into the XY grid. Writes do not wait for the clearing cloud worker.
The protective memory snapshot publishes
at 20 Hz by default with its actual scan timestamp. Expensive 3-D clearing runs
in a single spawned worker process with a default dispatch ceiling of 12 Hz,
isolating Python CPU work from the ROS
callback interpreter; stale results are discarded, and an old result
cannot erase or rewind a newer occupied hit. It retains obstacles
through unobserved sectors and missing returns, independently of terrain history
and Nav2 costmap clearing. Repeated matching 3-D rays passing through the
old obstacle's measured height volume clear static records. Raw returns still
supporting that volume veto clearing. Infinity in a ground-filtered 2-D scan
alone is not evidence that an obstacle has disappeared.

Within 1.8 m of the robot centre, cells with a clear ray through the measured
height volume use the near-priority clearing queue and the shorter confirmation
threshold. Confirmed moving obstacles use that queue for direct 3-D evidence
out to 2.5 m. A broad clearing job is followed by a dedicated near pass when
near candidates exist, even if the broad job ran past its scheduling deadline.
Fresh occupied returns and occlusions still prevent removal.

The `motion_evidence_v6` policy also tracks compact obstacle clusters in world
coordinates at the observation rate, up to 20 Hz. Four coherent positions spanning at least 0.18 s
and 20 cm confirm motion; robot rotation, shape changes and jitter cannot supply
that confirmation. For a confirmed moving object's previous positions, actual
farther background returns can prove clearance even when they hit only ground,
instead of crossing the former upper body's height. Three clear observations
spanning at least 0.35 s are required. Current occupied support or a nearer
non-ground occluder vetoes this clearing. Established static cells and thin
legs are not assigned a moving object's clearing policy. A strongly supported
current floor can separately correct old near-floor records whose entire
measured height lies within 6 cm of it. There is no time-only obstacle expiry.
Recently appearing geometry is separated from established static returns when
a person passes next to a box/wall and their XY components merge. Static cells
remain protected instead of being incorporated into the moving object's trail.
Track association bridges short observation gaps; a bounded motion corridor
includes fragmented tracked returns. Independent sparse landmarks and static
geometry confirmed before the moving track began remain protected. The bounded
raster and the per-frame voxel keys are reused within the tracking step.

Three-dimensional clearing accumulates at least eight genuine seen-through
observations inside a four-second confirmation window, spanning at least
0.5 seconds. A sparse frame without a matching ray preserves the partial
sequence inside that window; actual occupied support, a new occupied write,
or an observation gap longer than 0.6 seconds resets it. Expiring the window
only resets the evidence counter, never deletes the obstacle. The ROS
parameter `clearing_confirmation_window` controls this window. The original
two-dimensional model keeps its consecutive-frame semantics.

The clearing worker receives only in-range cells not occupied within the last
0.5 seconds. Other cells stay in the main memory. Completion is checked every
40 ms, with dispatch limited to 6 Hz and a single outstanding job. Sensor gaps
are measured between accepted observations, independently of worker scheduling.
An actual gap longer than 0.6 seconds also invalidates an older in-flight result.
Worker results allow up to 1.5 seconds of computation/dispatch latency, controlled
by `clearing_result_max_age` (strictly below the confirmation window), while
newer-hit merge protection remains active. Confirmed removals immediately publish
the protective cloud and navigation grids so Nav2 rebuilds their inflation halos.
Clearing can select a paired observation up to 0.75 seconds old, inside that
result limit; the raw-cloud cache retains sixteen frames for pairing. Continuity
is measured on the validated-pose stream instead of the slower processed-scan
subset. Motion freshness limits and the four-second evidence window are unchanged.
Short-lived groups of sparse returns can clear with eight repeated, measured
floor observations beyond their old positions, provided no occupied support or
occluder remains. Groups use actual distances rather than quantized bin adjacency;
isolated sparse landmarks and established static cells retain their normal guard.
A `positive_only` observation disables floor/column inference, but a timestamp-
paired raw cloud can still prove a 3-D beam segment through an old volume free.
The raw subscriber keeps eight queued frames for pairing; absent raw data never
supplies clearing evidence. No time-only expiry is used.
The Unitree adapter also supplies `/unitree/near_clearance_rays` to obstacle
memory. It uses the same timestamp and validated pose as the navigation cloud
and is available when the lidar origin changes by at most 5 mm during the scan.
Within 0.50 m of the body centre, these raw rays can confirm empty space through
old cells that the factory-filtered cloud cannot see. Rays ending on a
measured floor can use distance along the beam, including short oblique rays
at corridor exits. The endpoint must lie outside the old cell's ray corridor
and below its recorded height band. Nearer occluders and current occupied
returns still veto removal.
`unitree_ray_frame_paired` indicates that a clearing job used the additional rays.
`/safety/obstacle_memory_status` reports `clearing_policy`, candidate counts,
completed jobs, removed cells, `last_clearing_result_age` and
`clearing_observation_resets` for checking progress. The isolated ROS check
`check_obstacle_memory_ros.py --refresh-only` verifies that a removed box and
its complete inflation halo return to baseline while a stationary leg survives.
Motion diagnostics include `dynamic_tracks_confirmed` and
`dynamic_history_cells`. `/safety/save_obstacle_memory` exports a checkpoint of
occupied geometry and dynamic cell tags; `restore_state_file` accepts it only
in the exact same running FAST-LIO session and frame. The reload helper's
`--preserve-session-memory` mode uses this checkpoint before replacement.
Legacy nodes without this service require explicit `--reset-session-memory`.
For an operator-confirmed empty blind patch, the reload helper also supports
`--confirmed-right-clear --confirmed-region-reference FILE` together with a
preserved checkpoint. The reference binds the original pose, LIO session and
observed records: only old records in that confirmed region can be removed,
and any subsequent occupied observation survives. This is an explicit recovery
operation, not an automatic obstacle lifetime or whole-map reset.

The worker receives numeric cell arrays and returns only changed confirmation
counters/deletions. Main-process merges still reject updates to newer occupied
hits. The merged navigation grids have a scheduled publication ceiling of
15 Hz, reduced to 8 Hz under high CPU load. Proven removals publish immediately.
The mapper caches refinement of unchanged terrain messages. Aligned 8-to-4 cm
refinement repeats cells exactly, including
unknowns and thin obstacles. The `memory_publish_rate`, `navigation_publish_rate`
and `clearing_rate` parameters can be changed online without losing memory.
New terrain grids have cell-aligned world origins and retain the actual cloud
acquisition stamp; an old scan does not become fresh just because a timer runs.

With independent obstacle memory enabled, `CurrentObstacleLayer` rebuilds only
the current scan contribution and includes the previous bounds when updating
the master costmap. This releases vacated cells and their inflation, without
keeping a second obstacle history that can outlive proven memory clearance.
Blind obstacles remain in memory. Standalone navigation without that memory
retains the stock persistent ObstacleLayer. There is no extra scan raytrace in
the current-only layer; repeated protection heartbeats reuse serialized clouds.

The memory is scoped to the running LIO session, pruned beyond 20 m, and is
not a saved-map obstacle database. Localization or memory freshness failures
close the final motion gate. Conservative retention may leave a temporarily
blocked region when there is no suitable 3-D view to prove it clear; an unseen
obstacle is still dependent on current sensing. `record_navigation_trial.py
--raw-clouds` can save sampled nearby raw XYZ, odometry, static transforms and
memory diagnostics for a user-issued trial without publishing motion goals.

Memory points are added at 4 cm local / 8 cm global resolution, rather than
expanding each remembered point to the terrain source's 10 cm cell. Refinement
preserves overlapping source obstacle costs and retains unknown cells when no
positive cost evidence overlaps them. It does not remove terrain obstacles or
change the robot footprint/inflation settings.

The default DWB velocity grid uses 11 forward, 1 lateral and 25 yaw samples
(275 nominal combinations, previously 375), keeping the yaw spacing and 1.7 s
collision horizon. Rear-path alignment tests the other initial turn direction
when the preferred side is blocked, with the same full-footprint sweep check.
If neither side is clear, the footprint-checked DWB arc remains the fallback.
The no-progress interval is 6 seconds instead of 10; required translation and
rotation progress thresholds remain unchanged. No unchecked reverse motion or
obstacle clearing is introduced by the recovery behavior.

## Persistent environment mapping and display

The default `config/lio_environment.rviz` shows the original environment map,
measured reference terrain, accumulated structure, live 2.5-D terrain,
robot heading, gold navigation route, corrected path and padded footprint.
The live surface uses actual metres for Z and green-to-red cost colours;
it is not a grayscale costmap presented as room geometry. The transparent
local Nav2 clearance overlay is enabled so reference-green floor is not
mistaken for a safe goal inside a remembered obstacle's inflated footprint.
Global Nav2 costs and raw scans remain optional displays.
The Navigation 2 panel, goal tool and orbit view are included. Rendering
targets 15 FPS; changed reference clouds publish at up to 2 Hz and live terrain at 10 Hz.
Only the selected DWB or MPPI controller is constructed at startup.
`config/lio_environment_full.rviz` carries the same restored display layout:

```bash
bash scripts/run_lio_navigation.sh \
  rviz_config:=/home/fishbone/HAP_ws/ros2_ws/src/go2_lio_navigation/config/lio_environment_full.rviz
```

The mapper still computes the occupancy/elevation reference map and export
geometry. It serializes structure/terrain point clouds only when they have
subscribers and reuses voxelized reference clouds while geometry is unchanged.
IMU initialization (8 seconds), stationary bootstrap map collection (5 seconds)
and localization health validation are unchanged. A faster RViz window is not
permission to send goals before localization and Nav2 are ready.

Reference terrain cells are 0.10 x 0.10 m. The live traversability grid uses
0.08 m cells; LIO Nav2 uses 0.04 m local and global cells. Changing RViz's square size changes only its appearance.
Changing a grid's resolution changes geometry/detail, memory and processing:
halving the cell width gives about four times as many cells for the same area.
The stock Navigation 2 panel's `Localization: inactive` refers to AMCL, which
this FAST-LIO mapping launch does not start. Check `/lio/localization_valid`
instead; Nav2's `Navigation` status should be `active` before sending a goal.

`environment_mapper.py` pairs cached dense body scans with the timestamps in
the corrected keyframe path. History uses 2 m world tiles with an 80 cm floor-support halo. Only tiles
affected by changed observations and their neighbours are revoxelized and
flattened. A corrected pose invalidates both old and new tiles, so a loop
correction does not keep both copies. Proven clearance from obstacle memory removes matching
old above-floor points from these scans, so later pose correction cannot put
a departed moving object back. A newer keyframe may observe a real object in
the same place again. Floor points and unobserved volumes stay in the reference.
The coarse graph fallback is disabled by default: it lacks observation identity
and can repeatedly reinsert removed objects. `use_pose_graph_fallback:=true`
is an optional environment-mapper parameter for inspecting an old graph after
starting that node late. A fresh local scan provides a preview until dense keyframes are available.
Afterwards the reference raster updates only with changed history; current
scans continue through the independent live terrain/obstacle displays.

These reference layers retain history, unlike the 0.35-second recent-observation
window used by the live 2.5-D safety map. They deliberately do not feed old
dynamic obstacles back into Nav2. Bounds default to 400 keyframes, a 6 m
reference observation radius and at most 60 m grid extent. Changes are checked
at 4 Hz; historical structure/cloud publication is capped at 2 Hz. The 2-D
reference and terrain update on changed geometry, at up to 4 Hz. Recent live terrain uses at most three clouds,
reducing gait smear and duplicate ray-tracing work.
In the default recent-observation mode, the local grid is cropped from the
global live grid: classification, slope fitting and free-space raytracing run
once per observation. Slopes use a 24 cm neighbourhood plane instead of one
adjacent-cell difference; the independent 15 cm step and 22 cm vertical-extent
checks retain real discontinuities. Unknown cells are not filled by the fit.
Unknown terrain stays unknown. History integration pauses while localization
is invalid. Parameters are in `config/environment_mapping.yaml`.

This is online mapping and navigation: no prebuilt map is needed. The measured
heights and terrain costs form a 2.5-D representation, projected to Nav2's 2D
costmaps for SmacPlanner2D and DWB. Reference changes are checked at 4 Hz;
live terrain and the global costmap update at 10 Hz. Costmap publication ceilings
are 20 Hz. Local costmap processing and control run at 20 Hz; the smoother
and motion gate run at 50 Hz. The loop-closure global
cloud is keyframe-driven, not a fixed-frequency stream. Actual rates and latency
depend on sensor freshness, CPU scheduling, and growing-map size.

## Obstacle safety and runtime audit

The scan converter estimates a spatially supported near-field ground plane
instead of clipping at one fixed sensor height. Returns 10 cm or more above
that plane enter the obstacle scan. Lower returns do not become positive
2-D obstacle walls or free-ray evidence; the 2.5-D grid keeps step/drop geometry.
With `ground_pose_topic:=/Odometry_validated`, the converter tracks a stable
floor in continuous odometry and refines it against each current scan. This
separates body pitch/height changes from ground movement. A spatially supported
current floor can renew the model when a competing raised surface wins RANSAC;
an unobserved model cannot renew itself. A slightly delayed attitude may use
the measured plane only with a matching base-height. The raw safety lane still
works without this pose reference. Unsupported/expired ground estimation does not
clear unknown space. Angular sectors without observations remain NaN, not
infinite clearing rays. The converter library has a unique basename
`libgo2_pointcloud_to_laserscan.so`: the previous generic name could silently
load the apt-installed library instead of this workspace's implementation.
LIO mode projects the reliable FAST-LIO body cloud directly, with a depth-one
queue. It bypasses the legacy `/trans_cloud` copy/transfer hop, which could
drop large best-effort pointcloud frames. This deskewed lane feeds global
geometry. A separate depth-one projection of `/livox/lidar` produces
`/scan_safety` without waiting for FAST-LIO, so local costmaps, collision
monitoring and the final gate see a new moving obstacle sooner. Both lanes
use ground/self filtering, single-frame data and explicit unknown sectors.
Raw safety scans retain their actual acquisition timestamp; they are not
restamped or interpolated to manufacture freshness. A raw frame can have
motion distortion; deskewed scans still own the global geometry, and the
existing padded footprint/localization checks remain enabled.
Single-cell obstacles are retained:
a real thin chair leg must not be removed merely because it fits in one cell.

DWB uses the rectangular ObstacleFootprint critic and
`GaitTrajectoryGenerator` to reject nonzero translation below 0.22 m/s
before trajectory simulation. Humble's ordinary iterator accepts minimum
translation OR minimum yaw, which otherwise admits tiny walking arcs when
turning quickly. Genuine in-place turns and normal walking arcs remain;
all retained candidates still use the full trajectory footprint checks.
The LIO behavior tree checks the remaining four metres of its route at 5 Hz.
It retains a valid path to the current target until an obstacle blocks
the route, the clicked goal changes, or controller recovery requests a replan.
In position-only LIO navigation each retry starts at the original XY.
Within 80 cm, or within 4 m when the bearing differs from the current
heading by at least 0.10 rad, a fresh base transform permits a direct
candidate with a pivot sampled every 0.04 rad or less and a straight
approach sampled every 2 cm or less. The full path must pass IsPathValid.
If the direct candidate fails, lattice planning remains available. The
tree checks the direct sweep again before committing a curved route in
case the planner's costmap updated during the search. Near the goal, the
tree rejects a lattice route that enters the arrival disk and then leaves
by more than 40 cm from the endpoint before returning.
The embedded RViz gold line uses /visualization/navigation_active_path.
The UI forwards the suffix from /navigation/tracking_path only during an
active navigation goal and clears it on goal changes, termination, loss
of localization or 750 ms of silence. /plan remains available for diagnostics.
Each alternate heading uses an entry pose 72 cm before its endpoint to
align the approach. If four alternate headings at the original XY fail,
the planner can shift the endpoint towards the initial robot position by
half the arrival tolerance (capped at 5 cm). Alternate paths reserve this
offset by using a tighter controller tolerance (5 cm by default).
The lattice planner checks both legs, and the tree validates the final
cell-centre connection. Completion requires the actual base to be within
the configured tolerance of the original click. A final direct-plan check
before committing to a detour avoids unnecessary turns if an obstacle has
just cleared. The outer recovery allows up to 15 retries at one-second
intervals. When obstacle memory is enabled, the tree checks whether
occupied cells in /safety/navigation_global rule out all permitted arrival
poses. This check accounts for endpoint offsets, cell size and heading
sampling. If all orientations are blocked, the tree holds the original
goal and retries as soon as the obstruction clears during the wait.
The grid check can only veto planning. All ordinary path validation and
execution checks remain in effect. A missing or expired snapshot leaves
the decision to Nav2. The desktop reports the reason for the hold.

With independent braking enabled, the red dots in RViz show a sample of the latest native L1 near returns
at 2 Hz. The independent near guard uses every eligible return and retains
geometry for 200 ms. Its minimum half-length is 38 cm plus a 1 cm measurement
margin, even with the 60 cm yellow navigation footprint. Walking, turning
and recovery now check this geometry when selecting a command. A 150 ms
braking reserve influences the choice between feasible forward arcs.
The desktop starts Unitree L1 navigation in monitor-only mode on every
new launch. The map label `L1 NEAR BRAKE OFF` means the raw near returns
are used for diagnostics only by the independent guard. The
controller, spin behavior and final gate ignore those additional endpoints.
The measured scan, obstacle memory, collision monitor, sensor health and
pose validity checks remain active. A raw-only obstacle can go undetected
by these remaining checks. To restore independent braking, set
`GO2_L1_NEAR_BRAKING=on` in the desktop environment before launching the UI.
Direct ROS launches keep independent braking enabled by default. Connecting
to an existing navigation stack keeps its original mode. Verify the mode
using `unitree_near_braking` in `/safety/motion_diagnostics`.

Run `bash scripts/check_navigation_regressions.sh --only unitree_pole`
to check both passing directions and turning after a measured retreat.

Run `bash scripts/check_navigation_regressions.sh --only open_goal`
to exercise a covered off-axis click, clearance, a second obstruction
after the first step, and final arrival on the same action.
DWB gives more weight to following the current path
so it can take a detour that initially moves away from the goal. The controller
checks projected returns against the HAP near-contact region along its braking
arc. In a narrow passage, DWB navigation uses both measured walls to steer
the 60 × 35 cm configured footprint toward the middle. The stable-rotation shim
preserves its ramp and direction on replans to the same goal. A checked
reposition runs to its bounded endpoint while every remaining segment is
rechecked. Corridor and short detour commands limit acceleration during
established walking. During forward tracking, acceleration toward cruise
is limited to 0.60 m/s² when the adjusted trajectory passes the current
safety checks. Small steering corrections are filtered over 0.10 s.
Stops, pivots and reverse commands bypass this preference. For short detours
the steering ramp stays within 0.06 rad/s of the target yaw rate. If the
nominal arc grazes a post, the controller also tries two same-side bends
at the selected speed, adding up to 0.24 rad/s within the clearance limit.
Each adjusted path
must pass the execution and costmap checks. The independent collision
monitor and observation freshness gate check commands before reaching the base.

```text
controller -> smoother (/cmd_vel) -> collision monitor (/cmd_vel_safe)
           -> reactive scan gate (/cmd_vel_guarded) -> Go2 base
HAP -> raw projection (/scan_safety) -> local costmap / collision monitor / gate
HAP -> FAST-LIO -> deskewed projection (/scan) -> global costmap
```

The motion gate requires fresh forward observations (at most 0.35 seconds old),
a fresh published robot footprint (at most 0.5 seconds old), finite velocity
commands, and a command age below 0.2 seconds. This is necessary
because this Humble collision-monitor version ignores stale observation sources
rather than independently guaranteeing a stop. Existing localization/watchdog
guards remain enabled. These layers are not a substitute for a supervised
physical obstacle test, blind-sector awareness, or an emergency stop.

The driver defaults to `hap_publish_freq:=15.0`; FAST-LIO's scan-rate hint and
the converters' scan-period metadata follow this setting. This changes ROS
point-cloud batching, not the HAP's physical point sampling rate. Actual
frame rate must be measured under full load; setting a parameter to 15 does
not guarantee a sustained 15 Hz from every downstream node.

Large point clouds can overflow Linux's common 208 KiB UDP receive ceiling.
`scripts/env.sh` requests up to 8 MiB receive buffers for these CycloneDDS
participants while retaining the selected Go2 interface and robot discovery
peer. Install the prepared kernel upper-bound configuration once on the AGX:

```bash
sudo install -m 644 config/99-go2-lidar-buffers.conf /etc/sysctl.d/99-go2-lidar-buffers.conf
sudo sysctl -p /etc/sysctl.d/99-go2-lidar-buffers.conf
```

This increases only `rmem_max`/`wmem_max`; system default buffer sizes stay
unchanged. Restart navigation afterwards so existing DDS sockets request the
larger buffer. If the configuration cannot be installed, the stack still
accepts the OS default buffer, but a stable 15 Hz must not be assumed. Audit
without triggering optional 3D outputs:

```bash
source scripts/env.sh
/usr/bin/python3 scripts/check_navigation_runtime.py --seconds 30 --output /tmp/navigation_latency.json
```

The final gate also checks the hard-stop rectangle as soon as a scan arrives,
without waiting for the next upstream velocity command. A per-return
range-rate guard reserves 0.20 s response time. It matches nearby returns,
compensates fresh measured ego motion, and requires consistent approach
evidence across two intervals unless contact is imminent. A side-return
switch is not projected onto other frontal points, and lowering a recovery
command does not make static obstacles appear to approach faster. First-frame
geometric braking and the hard stop still run independently. This is not
person recognition or a guarantee of avoiding every moving person. A separate recovery ramp bounds acceleration after a safety
stop/slowdown independently on each axis. This avoids restarting the forward
gait whenever a small yaw command reverses. Since this can change curvature,
the gate rechecks the resulting braking arc and approaching-obstacle contact
before emission, then records the command actually permitted. New stops and
braking reductions apply immediately. The base receives depth-one velocity commands
so old ramp samples do not queue ahead of a stop.
After an obstacle blocks translation, restarting requires fresh forward scans
showing a safe command over at least 80 ms of scan time.
After a blocked pivot, including a veto of the final ramped turn, the gate
requires 100 ms of clear scan time. It rechecks the candidate while stopped.
A timer tick on an unchanged scan cannot advance the clearance interval.


The forward-observation gate retains the timestamp of the last actual forward
coverage across a sparse HAP frame. Empty/single-ray frames never refresh the
0.35-second observation deadline. During such a gap it can only continue the
previously safe command at equal/lower component magnitudes and unchanged
requested curvature; it cannot release a stop, reverse, or start a new axis.
An obstacle stop always resets this continuation budget to zero. New forward
observations are required before restarting. Scan reception, scan header age,
footprint and command deadlines remain independently enforced.

The stock LIO profile uses a 0.90 m/s forward ceiling and 1.55 rad/s yaw
ceiling across terrains. Fifty-Hz open-loop smoothing retains 0.85 m/s² forward
acceleration, 1.10 m/s² braking and 2.60 rad/s² yaw acceleration and deceleration.
Soft limits fall to 0.40 m/s and 0.70 rad/s in tight passages. Independent
collision and observation-freshness gates remain active. The controller slows
near the goal and accepts a position within 0.10 m without final yaw alignment.
Legacy terrain selection retains localization/progress settings, without separate
motion, inflation or costmap-size overrides.

In open space, LIO DWB applies a soft preference for 0.85 m/s when
clearance permits and the goal is more than 1 m away. This preference disappears
in tight clearance and never admits a rejected collision/gait candidate. While
measured translation is established, small same-goal replans can stay with the
checked walking controller up to 0.95 rad of heading error. Initial alignment,
narrow passages, stopped motion, stale commands, sharp turns and failed tracking
retain their alignment/recovery checks. Sensor-age limits remain unchanged.

The factory LiDAR adapter runs one latest-only deskew job outside its ROS
receive callbacks. Odometry retains a bounded burst buffer for time interpolation;
only validated, still-fresh results are published with their original acquisition
time. Optional single-origin clearance rays reject moving origins before doing
a second full per-point interpolation. `/unitree/navigation_source/status` includes
processing time and pending-job state. Motion-gate logs include raw/Unitree reasons
and the specific reason, input and output of a safety intervention.


The configured execution rectangle measures 0.60 x 0.35 m. LIO global
planning retains its physical-width hard band and 0.42 m soft inflation, while
local inflation remains 0.18 m. The local controller window is 5 x 5 m. Live
terrain grids are 6 x 6 m locally and 10 x 10 m globally, with a matching
10 x 10 m rolling Nav2 global window.
Targets must lie inside this current planning window, approximately 5 m per
axis from the robot with room for the route; long detours can require intermediate
goals. Saved reference-map extent is independent of this window. The raw lidar,
odometry, loop-closure descriptors and 5 m obstacle-observation range are retained.
Reference integration within 6 m does not crop the localization input. The 3-D
reference display samples across the whole map instead of favouring the origin;
its display budget does not remove observations from navigation or saved maps.
The historical display source merges supported floor duplicates before applying
its shared 16,000-point budget. Near, medium and far reference levels carry
their display size and height together; the UI renders three disjoint 3-D box
clouds, plus fresh live obstacle boxes. Distant geometry is coarsened before
budget truncation so growing wall detail does not uniformly remove nearby
floor cells. This display selection does not crop the saved reference geometry.
Raw planar terrain/cost overlays are hidden in this view. A low historical band
is merged for display only when its XY column contains a measured fitted floor
and its vertical difference is at most 8 cm. Unsupported low samples and raised
structures remain. Navigation grids, raw observations, saved geometry and
collision thresholds are unchanged.

RViz's box size changes glyph appearance, not the number of input points.
Display voxel sampling controls the number of distinct representatives before
the 16,000-point cap; increasing XY bins can reduce processing/rendering work
at the cost of visual detail. Display sampling and glyph sizes must agree.
Navigation cell resolution is an independent control and is unchanged here.
`/loop_closure/global_map` is assembled only with subscribers; a pending
reference is published when a subscriber attaches, including while stationary.


The fixed hard-stop rectangle and the yellow polygon on `/safety/body_footprint`
extend 0.30 m forward and backward and 0.175 m to either side of `base_link`.
Check the physical overhang of the head, tail and attachments before field use.
The independent Unitree near guard retains its 0.38 m front reference.
Protection beyond the fixed rectangle uses a speed-dependent braking arc,
including scan age, 0.25 s reaction allowance and uniform deceleration at
the configured 0.90 m/s² / 1.50 rad/s² limits. At 0.45 m/s with 80 ms scan
age, the scan-based forward checked extent is about 0.56 m. These are command-model
assumptions, not a measured
physical braking guarantee. Humble's
STOP condition uses `count > max_points`, so `EmergencyStop.max_points: 0`
stops for even one valid obstacle return. APPROACH keeps `max_points: 1`:
using zero there would stop an empty scene due to its different current-pose
comparison. It predicts the live protected footprint for 1 second.

The downstream gate checks every observed point through that braking arc,
including combined forward/turn motion and rear-corner sweep. If needed it
selects a slower checked arc, stopping when no usable command is clear. The
approach guard also follows the commanded arc instead of treating every side
return as a frontal collision. Within 20 cm of the protected footprint,
close-clearance translation/yaw caps remain 0.22 m/s and 0.65 rad/s. Across
the next 15 cm the caps continuously join normal speed, avoiding the former
binary boundary. Initial safety scaling preserves the requested arc; recovery
may change it only with a new collision check. A clear away-turn can continue.
It does not demand an arbitrary 1.5-second constant-speed turn past a short
manoeuvre. `/safety/turn_clearance_valid` reports the braking-envelope check.
Dimensions automatically grow to match larger rectangular published
footprints, with conservative handling of nonrectangular shapes. This assumes
the configured footprint is centered at base_link.

The progress allowance is 6 seconds for a cautious manoeuvre. The independent
base execution watchdog still rejects sustained non-executed commands.

The rotation shim checks its requested maximum yaw rate during ramp-up, instead
of testing only the tiny first velocity sample. Its lookahead is 1.8 seconds
and orientation samples are at most 0.02 rad apart. If a full-rate sweep is
blocked, it first tries slower complete sweeps down to the configured gait
minimum, retaining turn direction; it does not immediately abandon alignment
for an unstable forward arc. The common checked sweep is not computed twice.
Pure-turn caution uses clearance to the padded body's entire swept circle;
translation and final collision/braking checks retain their own constraints.
These protections cover
observed/mapped obstacles; HAP's side/rear blind sectors and localization drift
still limit real-world safety. Narrow spaces may now require stopping or be
rejected rather than fitting the former smaller envelope.

Rebuild/install and use the supported LIO wrapper to load all safety stages:

```bash
cd /home/fishbone/HAP_ws
bash scripts/run_lio_navigation.sh
```

Unit and isolated pipeline checks (the latter never drives the physical robot):

```bash
PYTHONNOUSERSITE=1 /usr/bin/python3 \
  ros2_ws/src/go2_lio_navigation/test/test_turn_clearance.py -v
source scripts/env.sh
ROS_DOMAIN_ID=83 ROS_LOCALHOST_ONLY=1 ROS_LOG_DIR=/tmp/go2_obstacle_pipeline_logs \
  /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py
```

Blocked-path recovery waits briefly and replans without clearing real obstacles
from the costmaps. The project-root `navigation_tuning_comparison_20261023.json`
contains the earlier tuning attempt and isolated validation results. The later
`navigation_drift_fix_20261023.json` records the subsequent drift investigation
and active parameters.
The later `navigation_close_obstacle_display_20261023.json` records the
near-person/display adjustment and measured render performance. Humble's Wait
action stores integer seconds, so recovery now requests one second explicitly;
the old fractional 0.25-second setting became zero and aborted too quickly.
Reference-map voxel grouping uses a collision-free packed integer key when
the extent fits int64, retaining the same first points and output order.
Point transforms also avoid a temporary float64 copy of complete reference
clouds. Tracking state and calibration precision remain unchanged.

FAST-LIO now discards stale startup packets and requires one second of
continuous fresh input before its eight-second IMU initialization. Keep the
robot still through IMU initialization, initial-map collection and validation.
During tracking, stale scans or IMU gaps over 50 ms stop the frontend and require
a restart. A scan update needs at least 50 plane matches, a 5% match ratio and
mean residual no larger than 0.15 m. Rejected updates do not publish clouds or
odometry and do not extend the map; three consecutive weak matches stop the
frontend. These checks detect several failure conditions, but a good match
count alone does not establish full geometric observability or eliminate drift.
The base bridge separately rejects odometry timestamps over 0.3 seconds old.

Read-only measurement, without submitting any motion goal:

```bash
cd /home/fishbone/HAP_ws
source scripts/env.sh
python3 scripts/check_navigation_runtime.py --seconds 12
```

The report separates configured update frequencies, observed publication rates,
header-age latency, lifecycle/health flags, whole-machine CPU usage and per-process
single-core CPU usage. `/plan` and controller-command rates cannot be measured
from an idle robot; a zero-message count is not a planner failure. Full costmap
publication also differs from the internal update rate and incremental updates.

Save the current session:

```bash
cd /home/fishbone/HAP_ws
bash scripts/save_environment_map.sh
```

The response gives a new `maps/environment_YYYYMMDD_HHMMSS_...` directory:
`environment.pcd` stores geometry, `elevation.npz` stores floating-point heights
in metres plus terrain costs and grid origin, and `map.pgm`/`map.yaml` provide
a reference occupancy image. `metadata.json` records the reference frame and
whether the grid was bounded. Saving is a snapshot, not automatic saved-map
relocalization; restarting the full LIO stack begins a new coordinate frame.

Useful checks before sending a navigation goal:

```bash
ros2 topic hz /livox/lidar
ros2 topic hz /livox/imu
ros2 topic hz /Odometry
ros2 topic hz /cloud_registered_body
ros2 run tf2_ros tf2_echo odom_lio base_link
ros2 run tf2_ros tf2_echo map odom_lio
ros2 topic echo /loop_closure/status
```

First validate stationary drift, then walk a closed loop while recording a
rosbag, and finally command short low-speed goals. A loop-closure event should
change `map -> odom_lio` and the corrected global path, but it must not jump
`odom_lio -> base_link`.

## Tuning entry points

Loop verification registers recent body scans against a historical submap in
the candidate keyframe's coordinates. Neighboring historical poses come from
the optimized graph; current source scans cannot appear in their own target.
LIO's relative pose is the first GICP seed. Scan Context yaw is an alternative
relative heading seed, rather than a second world-frame rotation.

HAP descriptors require at least six shared sectors and 50% angular coverage.
Up to three descriptor candidates receive geometric verification. A loop needs
at least 100 correspondences within 0.30 m, 45% source coverage, and no more
than 0.20 m inlier RMS error (`gicp_fitness_threshold: 0.04` is in square metres).
Independent matched surface normals must constrain all translation directions;
a floor-only or parallel-wall match is rejected even if its distance is low.
Vertical/tilt correction limits are 0.35 m and five degrees. These gates may
reject loops in feature-poor corridors; rejection does not establish that LIO
is drift-free there.

Verified loop factors use Huber weighting, with five extra iSAM2 updates, so
large valid loop residuals still influence the graph. Three nearby source
keyframes improve the HAP's limited field of view. Candidates must be at least
10 seconds and 2 m of accumulated travel apart; stationary rotations alone
cannot repeatedly close to themselves. Registration and TF publication use
separate callback groups on two executor threads, keeping `map -> odom_lio`
available while registration runs. Odometry/cloud synchronization is limited
to 5 ms because both FAST-LIO messages carry the same scan-end timestamp.

Regression checks after building with `-DBUILD_TESTING=ON`:

```bash
cd /home/fishbone/HAP_ws/ros2_ws/build/go2_lio_navigation
ctest --output-on-failure
cd /home/fishbone/HAP_ws
source scripts/env.sh
ROS_DOMAIN_ID=82 ROS_LOCALHOST_ONLY=1 CYCLONEDDS_URI='' \
  /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_loop_closure_integration.py
```

The isolated check publishes synthetic data in domain 82 and does not send
motion commands. Optional `GO2_LOOP_REAL_CLOUD=/path/to/xyz.txt` enables the
captured-cloud regression (ASCII XYZ rows) with an injected known pose error;
this is not a real traversed-loop accuracy measurement. Rebuild and restart
navigation to apply C++/parameter changes. Save the current environment first:
the existing launch has no pose-graph checkpoint/restore and starts a new map.

The local controller uses `go2_navigation::StableRotationShim`. It transforms
path points into the local costmap frame using fresh latest TF rather than
requesting a sensor transform at wall-clock time. A rearward goal holds its
initial turning direction across the +/-pi boundary and accelerates up to
1.20 rad/s; the profile slows near path alignment. Final-heading alignment
is disabled in the default position-only mode. Both directions are checked against the robot footprint.
Transforms and robot poses older than 0.5 seconds stop the controller for a
retry instead of silently abandoning heading alignment.

The base bridge's legacy `min_pure_rotation_command` boost defaults to zero.
Keep it disabled so the controller's collision checks and velocity smoother
describe the yaw actually sent to Go2. Linear speed remains limited to
0.55 m/s. After rebuilding `go2_navigation` and `go2_core`, restart the launch
before evaluating these changes. The new heading messages are INFO logs;
start with `nav2_log_level:=info` if those messages are needed.

- `config/fast_lio_hap.yaml`: IMU noise, filters, LiDAR/IMU extrinsics.
- `config/loop_closure.yaml`: keyframe spacing, descriptor threshold, GICP
  fitness and correction limits, factor noise.
- `config/traversability.yaml`: slope, step, roughness and obstacle thresholds.
- `go2_navigation/config/nav2_params.yaml`: Smac, DWB and MPPI behavior.

The provided values are conservative startup values, not a substitute for
IMU Allan-variance measurement, extrinsic calibration, and site-specific
terrain validation.


## Position-only arrival and runtime ownership

Default arrival is within **0.10 m of the original clicked position** using
the current localization estimate. Final yaw is ignored. World-referenced
accuracy also depends on localization error.
`StableGoalChecker.check_yaw=false` bypasses heading and capture hysteresis;
`rotate_to_goal_heading=false` prevents the controller from aligning the
arrow on arrival. The final 0.30 m uses a footprint-checked position approach
at usable gait speed rather than DWB samples below its output deadband.
If that arc is obstructed, the regular checked obstacle-detour controller
remains available. Initial in-place alignment can similarly fall back to a
full-footprint-checked tracking arc when rotation alone is obstructed.

The position controller does not independently emit zero just because its
pose sample briefly enters the tolerance circle. Humble ControllerServer
performs the authoritative strict goal check using a subsequent pose and
publishes the terminal zero. Competing stop decisions at that boundary can
otherwise stop and restart the gait while the action is still active. Final
steering accepts a forward ray through the inner 80% of the position circle,
instead of continuously turning toward its exact centre. This changes the
collision-checked approach arc while preserving the selected goal tolerance.
Final steering now matches curvature to remaining distance. If the permitted
turn radius cannot enter the accepted disk, it tries a footprint-checked
alignment or the normal DWB detour rather than driving past the target with
a fixed yaw gain. The complete final arc is checked at 25 ms intervals.

LIO selects `ExactGoalSmac2D` with zero goal substitution tolerance. Humble's
Smac2D normally ends at a cell centre, or returns the start pose for a same-cell
goal. The wrapper preserves its safe route and appends the original requested
endpoint only within the same nonlethal checked goal cell. It rejects a route
ending in a different cell. A target inside an obstacle must be moved by the
user; navigation cannot silently declare success at a nearby substitute.

One Nav2 server and one final scan gate are allowed per ROS domain. Process
locks and legacy-process detection reject duplicates before conflicting action
servers or velocity publishers are created. `scripts/reload_lio_navigation.py`
can perform an identified idle-session reload without resetting mapping. Its
detached supervisor follows the original main process identity, and each
child also receives a parent-death signal if the supervisor crashes. Tested
normal-owner exit and supervisor-crash paths stop their managed children.
No navigation goal is resumed automatically.

`/safety/motion_diagnostics` publishes scan/footprint freshness, command age,
hard-zone state, braking/approach scaling, and final velocity at 2 Hz. The
runtime audit includes it and counts publishers, so a blocked gate can be
distinguished from duplicate command writers. A green RViz path alone is not
an executing goal; check the Navigation 2 feedback and lifecycle states.


The final recovery check uses the physical braking envelope instead of applying
the soft approach fraction a second time to each 50 Hz ramp sample. Static
returns retain the decelerating swept arc; confirmed moving returns also cover
the complete response/stopping interval. Each candidate ratio is checked
itself. This prevents multiplicative low-speed stagnation while keeping
imminent moving contacts and new safety stops immediate. Short sparse HAP
frames cannot create a new axis or reverse one, release a previous stop, or
refresh the 0.35 s observation deadline. Suppressing only the unsupported axis
avoids an unnecessary full StopMove when a small yaw update crosses zero.

## Standing after navigation and surface approach estimates

The LIO launch starts `idle_stand_guard.py` alongside the base bridge. After an
observed navigation action ends, it waits for 0.8 seconds of zero final velocity,
fresh stationary sport feedback and no Move RPC. It sends one acknowledged
StopMove (1003), then BalanceStand (1002) only after the stop succeeds. This
explicitly ends the walking state which can otherwise persist at zero speed.
An active action paused by obstacle avoidance does not trigger standing.
New goals, resumed motion and interactive control interrupt the transition;
failed or missing acknowledgements are reported without repeated pose commands.
Status is available on `/go2/idle_stand_status`. Startup alone sends no standing
command, and this node never publishes Move or a navigation goal.

Approach prediction uses ego-compensated local surface-normal displacement so
HAP samples sliding along a static diagonal face do not imply an approaching
object. Consistent isolated thin returns retain their own rate estimate; new
nearby hazards still receive immediate geometric braking. Ambiguous corners
do not become supported surface tracks. NumPy correspondence and per-frame
surface caching bound processing cost. The hard stop rectangle, swept-footprint
checks and sensor-age limits remain active independently. This estimator is
not object identification or a guarantee of physical dynamic-obstacle avoidance.

### Short-term crossing prediction

The scan gate looks for compact groups of at least three measured endpoints
moving toward the centreline over three consecutive scans. It matches them in
odometry using the pose at acquisition. Missing poses, ambiguous matches,
large gaps and discontinuities discard motion evidence. Angular fill and
spread bins still block the robot but cannot establish a crossing.

The gate publishes measured odometry-frame XY positions and velocities on
`/navigation/crossing_motion`. During forward travel, DWB compares time-stamped
candidate poses with predicted obstacle positions for up to 1.40 seconds
from acquisition. When the normal forward gait would intersect the crossing,
it favors clear curves passing behind the moving object at 95% or more of
the current cruise target within the existing clearance limits. The curve
must keep making progress toward the goal over the forecast interval.
Opposing crossings, empty snapshots and observations older than 0.20 seconds
leave the ordinary ranking in place.
`/navigation/trajectory_diagnostics` reports `crossing_active` and the number
of preferred candidates in `crossing_options` before other critics run.

Lateral predictions do not apply an extra speed cap or change the costmaps.
The ordinary proximity limits, measured scan, braking, memory and native
near-field checks remain active. The final gate also rechecks longitudinal
closing motion when no recovery ramp is active. The diagnostic forecast
checks the current arc at measured and half crossing pace for up to 0.90
seconds. Sparse measurements or merged objects may prevent prediction.

In `/safety/motion_diagnostics`, `crossing_points` counts measured endpoints
with confirmed lateral motion. `crossing_contact_from_scan_s` is the predicted
contact time from acquisition for the requested arc after caution limiting,
or null when no contact is predicted. Compare `scan_bins_inside_stop_zone`
with `measured_inside_stop_zone` to distinguish filled bins from measured
returns. The measured count is null when height metadata is unavailable.

Run `bash scripts/check_navigation_regressions.sh --only crossing_steering`
to exercise both directions and a late crossing in a synthetic world.
The check measures the first steering response, minimum and time-weighted
mean forward commands and time stopped over the first 2.4 seconds. It also
checks body overlap during the crossing and forward progress to the goal.

After building, the standing guard can be tested against a mock sport service
without contacting the robot:

```bash
source scripts/env.sh
ROS_DOMAIN_ID=84 ROS_LOCALHOST_ONLY=1 /usr/bin/python3 \
  ros2_ws/src/go2_lio_navigation/test/check_idle_stand_ros.py
```

## Fault recovery and repeatable offline checks

Once localization has become healthy, its pose continuity checks also apply
during freshness recovery. A stale/future packet cannot disable the jump guard
for the next accepted pose. The base stops both navigation and interactive Move
requests when sport feedback disappears; fresh feedback and an idle command
are required before clearing that execution fault.

The localization exit guard retries unavailable, rejected, failed and unanswered
cancel/pause requests with bounded frequency. It never reopens localization.
Scan levelling requires an explicit physical target frame, planar scan frame
and attitude topic. Merely renaming a frame is rejected. Levelling works with
ground filtering independently enabled or disabled.

The obstacle clearing worker delegates Ctrl-C to its ROS parent. If the worker
crashes, the memory node retains its geometry, publishes unavailable safety
evidence and a fault, and remains available for diagnosis. This requires a
memory-node reload to recover; no stale memory is silently considered healthy.

After building the packages, run the offline suite from the workspace root:

```bash
bash scripts/check_navigation_regressions.sh
```

The script sources the installed workspace, disables user Python packages,
forces localhost Cyclone DDS peers and uses isolated domains 83, 85–91. Its
navigation goals and fake sport RPCs never enter the physical robot's domain.
It covers worker termination, feedback loss, pose discontinuities, frame
alignment, obstacle clearing, planner/controller behavior and rear goals.
It saves each check's output under `reports/navigation_regressions_*` and also
checks native child exits, because launch can return zero after a child crashes.
The installed Humble composed Nav2 container can still exit with SIGSEGV during
SIGINT teardown; the suite reports failure when it sees that error even if
all functional assertions passed. This remains an unresolved shutdown defect.
