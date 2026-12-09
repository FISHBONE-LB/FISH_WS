#!/usr/bin/env python3
"""Local source/runtime checkpoints. Restore previews unless --apply is explicit."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import shlex
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('go2_core', 'go2_perception', 'go2_navigation', 'go2_lio_navigation')


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024*1024), b''):value.update(part)
    return value.hexdigest()


def within(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe archive path: '+str(relative))
    target = root/relative
    if not target.parent.resolve().is_relative_to(root.resolve()):
        raise ValueError('Destination parent escapes workspace: '+str(target))
    return target


def create(label):
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    folder = ROOT/'backups'/('navigation_'+label+'_'+stamp)
    folder.mkdir(parents=True)
    paths = subprocess.check_output(
        ['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=ROOT)
    paths = sorted({p.decode() for p in paths.split(b'\0') if p})
    inventory = {}; missing = []
    with tarfile.open(folder/'source.tar.gz', 'w:gz') as archive:
        for name in paths:
            path = ROOT/name
            if not path.exists() and not path.is_symlink():missing.append(name);continue
            archive.add(path, arcname=name, recursive=False)
            if path.is_symlink():inventory[name] = {'link':os.readlink(path)}
            elif path.is_file():inventory[name] = {'sha256':digest(path)}
    binaries = {}; links = {}
    with tarfile.open(folder/'runtime.tar.gz', 'w:gz', dereference=True) as archive:
        for package in PACKAGES:
            for path in sorted((ROOT/'ros2_ws/install'/package/'lib').rglob('*')):
                if not path.is_file():continue
                with path.open('rb') as stream:
                    if stream.read(4) != b'\x7fELF':continue
                target = path.resolve()
                if not target.is_relative_to(ROOT):
                    raise ValueError('Runtime target outside workspace: '+str(target))
                relative = str(target.relative_to(ROOT))
                if relative not in binaries:
                    archive.add(target, arcname=relative, recursive=False)
                    binaries[relative] = {'sha256':digest(target)}
                if path.is_symlink():links[str(path.relative_to(ROOT))] = relative
    (folder/'working_changes.patch').write_bytes(subprocess.check_output(
        ['git','diff','--binary','HEAD'], cwd=ROOT))
    reports = folder/'validation';reports.mkdir()
    for name in ('navigation_continuity_20261207.json', 'navigation_display_fix_20261207.json'):
        source = ROOT/'reports'/name
        if source.exists():shutil.copy2(source,reports/name)
    display_checks = list((ROOT/'reports').glob('navigation_regressions_*/driving_display.log'))
    if display_checks:
        latest = max(display_checks,key=lambda p:p.stat().st_mtime)
        shutil.copy2(latest,reports/'latest_driving_display.log')
    shutil.copy2(Path(__file__),folder/'restore_tool.py')
    (folder/'restore.sh').write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'checkpoint_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
        'exec python3 "$checkpoint_dir/restore_tool.py" restore "$checkpoint_dir" '
        '--workspace '+shlex.quote(str(ROOT))+' "$@"\n')
    manifest = dict(created_at=datetime.datetime.now().astimezone().isoformat(),
        workspace=str(ROOT), machine=platform.machine(), label=label,
        git_base=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source=inventory, deleted_tracked_paths=missing, runtime=binaries, installed_links=links,
        current_behavior=dict(display='unified 3-D boxes; no planar ground overlay',
            maximum_forward_mps=.8, reference_mapping_radius_m=6, global_window_m=16),
        scope='Source, tracked and non-ignored local changes, and installed ELF runtime targets. '
              'Existing secrets, models, maps, ROS/system dependencies and Git metadata are preserved outside this checkpoint.',
        restore='Run restore without --apply to preview. Stop navigation before applying. '
                'Restore overwrites saved paths and restores their installed binary links; '
                'later-added files and ignored local resources are retained.')
    (folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    sums = {str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}
    (folder/'SHA256SUMS').write_text(''.join(value+'  '+name+'\n' for name,value in sums.items()))
    verify(folder)
    return folder


def verify(folder):
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ',1)
        if digest(within(folder,name)) != expected:raise ValueError('Checksum mismatch: '+name)
    manifest = json.loads((folder/'manifest.json').read_text())
    for name, entries in (('source.tar.gz',manifest['source']), ('runtime.tar.gz',manifest['runtime'])):
        with tarfile.open(folder/name,'r:gz') as archive:
            for member in archive:
                within(Path('/tmp/checkpoint_validation'),member.name)
                expected = entries.get(member.name)
                if member.isfile():
                    stream = archive.extractfile(member);value=hashlib.sha256()
                    for part in iter(lambda: stream.read(1024*1024),b''):value.update(part)
                    if expected is None or expected.get('sha256') != value.hexdigest():
                        raise ValueError('Stored file mismatch: '+member.name)
                elif member.issym() and (expected is None or expected.get('link') != member.linkname):
                    raise ValueError('Stored link mismatch: '+member.name)
                elif not member.issym() and not member.isdir():
                    raise ValueError('Unsupported archive member: '+member.name)
    return manifest


def restore(folder, destination, apply):
    manifest = verify(folder)
    print(json.dumps(dict(destination=str(destination), source_files=len(manifest['source']),
        runtime_files=len(manifest['runtime']), apply=apply),ensure_ascii=False))
    if not apply:return
    if manifest['machine'] != platform.machine():raise ValueError('Runtime architecture differs')
    destination.mkdir(parents=True,exist_ok=True)
    # Applying to a running binary can mix old/new code and invalidate a live
    # session. Never stop robot processes implicitly from a recovery command.
    programs={'go2_base','unitree_navigation_source.py','lio_base_bridge',
              'scan_context_loop_closure','traversability_mapper','scan_safety_gate.py'}
    for command_file in Path('/proc').glob('[0-9]*/cmdline'):
        try:argv=command_file.read_bytes().decode(errors='replace').split('\0')
        except OSError:continue
        if any(Path(arg).name in programs and str(destination) in arg for arg in argv):
            raise RuntimeError('Stop running navigation before restoring: '+str(command_file.parent))
    for name in ('source.tar.gz','runtime.tar.gz'):
        with tarfile.open(folder/name,'r:gz') as archive:
            for member in archive:
                target=within(destination,member.name);target.parent.mkdir(parents=True,exist_ok=True)
                if member.isdir():target.mkdir(exist_ok=True);continue
                if target.is_symlink():target.unlink()
                if member.issym():
                    if target.exists():target.unlink()
                    target.symlink_to(member.linkname)
                else:
                    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as output:
                        shutil.copyfileobj(archive.extractfile(member),output);temporary=Path(output.name)
                    temporary.chmod(member.mode);temporary.replace(target)
    for name, relative in manifest['installed_links'].items():
        target=within(destination,name);target.parent.mkdir(parents=True,exist_ok=True)
        if target.is_symlink() or target.exists():target.unlink()
        target.symlink_to(destination/relative)
    for group in ('source','runtime'):
        for name, expected in manifest[group].items():
            target=within(destination,name)
            if 'sha256' in expected and digest(target)!=expected['sha256']:
                raise ValueError('Restored file verification failed: '+name)
    print('Restored files and runtime checksums verified.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('create','verify','restore'))
    parser.add_argument('checkpoint',nargs='?',type=Path)
    parser.add_argument('--label',default='before_dense_navigation')
    parser.add_argument('--workspace',type=Path,default=ROOT)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    if not all(c.isalnum() or c=='_' for c in args.label):parser.error('Invalid label')
    if args.action=='create':print(create(args.label));return
    if args.checkpoint is None:parser.error('Checkpoint directory required')
    folder=args.checkpoint.resolve()
    if args.action=='verify':
        manifest=verify(folder);print('Verified:',folder,len(manifest['source']),len(manifest['runtime']))
    else:restore(folder,args.workspace.resolve(),args.apply)


if __name__=='__main__':main()
