#!/usr/bin/env python3
"""Replay captured dense keyframes offline; never initializes ROS or controls.

Only anchors with exact raw poses in the recording can be reconstructed.
Compare identical endpoint snapshots with and without reference admission;
deferred endpoints are not labelled proven noise by this diagnostic.
"""
import argparse
import collections
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ros2_ws/src/go2_lio_navigation/scripts'))
from environment_grid import (ReferenceTileCache,pose_matrix,transform_points,
                              reference_self_keep,voxel_filter)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording',type=Path,action='append',required=True,
                        help='Recorder filename prefix, without extension')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Refusing to overwrite a previous replay')
    archives=[];metadata=[]
    try:
        for prefix in args.recording:
            metadata.append(json.loads(prefix.with_suffix('.json').read_text()))
            archives.append(np.load(prefix.with_suffix('.npz')))
        clouds={v[1]:(v,a) for m,a in zip(metadata,archives) for v in m['rows']['body']}
        poses={v[1]:v[4] for m in metadata for v in m['rows']['/Odometry_validated']}
        planes={v[1]:v[3] for m in metadata for v in m['rows']['ground']}
        graph={int(v[0]):v[1:] for v in metadata[-1]['rows']['graph'][-1][3]}
        mounts=[v[4] for m in metadata for v in m['rows'].get('tf',[])
                if v[2:4]==['base_link_3d','unitree_lidar_aligned']]
        if not mounts:raise ValueError('Recording has no native sensor/body mounting transform')
        body_from_sensor=pose_matrix(mounts[-1])
        sensor_origin= np.linalg.inv(body_from_sensor)[:3,3]
        anchors=sorted(k for k in graph if k in poses)
        observations={};masks={};observers={};windows={}
        for anchor in anchors:
            following=min((k for k in graph if k>anchor),default=max(clouds)+1)
            stamps=[s for s in clouds if anchor<=s<following and s in poses and s in planes]
            if not stamps:continue
            newest=max(stamps);stamps=sorted(s for s in stamps if newest-s<=600_000_000)
            inverse=np.linalg.inv(pose_matrix(poses[anchor]))
            parts=[];floor_parts=[];origin_parts=[]
            for stamp in stamps:
                row,archive=clouds[stamp];points=archive[row[-1]][:,:3].astype(np.float32)
                points=points[(np.sum(points[:,:2]**2,axis=1)<=36.)&
                              (points[:,2]>=-1.4)&(points[:,2]<=1.5)]
                body=transform_points(points,body_from_sensor)
                plane=planes[stamp];normal=pose_matrix(plane)[:3,2]
                height=(body-plane[:3])@normal
                keep=reference_self_keep(body,height,.3321600512)
                points=points[keep];floor=np.abs(height[keep])<=.05
                relative=inverse@pose_matrix(poses[stamp])
                parts.append(transform_points(points,relative));floor_parts.append(floor)
                origin=relative[:3,:3]@sensor_origin+relative[:3,3]
                origin_parts.append(np.broadcast_to(origin,(len(points),3)))
            flags=np.concatenate(floor_parts)
            scan,selected=voxel_filter(np.concatenate(parts),.05,True,flags)
            corrected=pose_matrix(graph[anchor])
            observations[anchor]=transform_points(scan,corrected)
            masks[anchor]=flags[selected]
            origins=np.concatenate(origin_parts).astype(np.float32)[selected]
            observers[anchor]=transform_points(origins,corrected)[:,:2]
            windows[str(anchor)]=len(stamps)
        timings={};outputs={}
        for label,enable in (('before',False),('after',True)):
            began=time.perf_counter();cache=ReferenceTileCache(.05,.05,.08)
            p,h=cache.update(observations,masks,observers if enable else None)
            timings[label]=round(time.perf_counter()-began,4)
            outputs[label]=(p,h)
        def counts(p,h):
            return dict(points=len(p),measured_ground=int((h==0.).sum()),
                        low_yellow=int(((h>=.10)&(h<.30)).sum()),unknown=int(np.isnan(h).sum()))
        before=counts(*outputs['before']);after=counts(*outputs['after'])
        # Direct endpoint admission counts, independent of subsequent colour
        # fitting and display budgets. Every floor endpoint must be retained.
        from environment_grid import confirmed_reference_selection
        by_tile=collections.defaultdict(list)
        for key,p in observations.items():
            keys=np.floor(p[:,:2]/2.).astype(np.int64)
            for tile in set(map(tuple,keys)):
                select=np.all(keys==tile,axis=1)
                by_tile[tile].append((p[select],masks[key][select],observers[key][select]))
        floor_before=floor_after=near_before=near_after=0
        for entries in by_tile.values():
            p=np.concatenate([v[0] for v in entries]);g=np.concatenate([v[1] for v in entries])
            o=np.concatenate([v[2] for v in entries]);_,selected=voxel_filter(p,.05,True,g)
            kept=confirmed_reference_selection(p,g,o,selected)
            near=(np.linalg.norm(p[:,:2]-o,axis=1)<1.)&~g
            floor_before+=int(g[selected].sum());floor_after+=int(g[kept].sum())
            near_before+=int(near[selected].sum());near_after+=int(near[kept].sum())
        assert floor_before==floor_after,'Measured floor endpoints lost during admission'
        result=dict(controls_published=False,offline_only=True,recordings=list(map(str,args.recording)),
            total_final_graph_anchors=len(graph),reconstructed_anchors=len(observations),
            acquisition_frames_per_anchor=windows,before=before,after=after,rebuild_seconds=timings,
            admission_measured_floor_before=floor_before,admission_measured_floor_after=floor_after,
            admission_near_non_ground_before=near_before,admission_near_non_ground_after=near_after,
            scope='Final graph, bounded 0.60s dense windows, exact source stamps and raw anchor poses; '
                  'old pre-recording keyframes cannot be reconstructed. Deferred structure is unconfirmed, '
                  'not proven false. Live sensing and safety memory are not replayed or altered.')
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
    finally:
        for archive in archives:archive.close()


if __name__=='__main__':main()
