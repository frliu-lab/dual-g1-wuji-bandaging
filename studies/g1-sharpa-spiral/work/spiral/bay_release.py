"""Run the earlier physical checks and the whole-motion comparison before rendering."""
import argparse
import hashlib
from ash_evidence import read
from bay_contact import check as verify_contact

from axis_release import run, job
from ash_archive import validate
from bay_evidence import BASE, certify, verify
from ash_evidence import require
from dawn_touch import record
from juniper_contact import run as contact
from nip_release import folder


def check_archive(key,local=False):
    validate(key,local,verify_report=verify,baseline=BASE)
    verify_contact(key)
    if not local:
        return
    report=read(key+'_bay')
    pair=report['pairs'][1]
    item,=read(key+'_verified/fine_checks')
    path=folder/(key+'_verified')/'Human_G1_Sharpa_fine.mp4'
    require(item['file']==path.name and item['trial']==key and item['baseline']==BASE
            and item['displayed_dt_ms']==.25 and item['speed']==.25 and item['fps']==25
            and item['size']==[1920,1080] and item['reference_frame_range']==[146,186]
            and item['transfer_number']==4 and item['simulation_range_s']==[11.44,13.04]
            and item['frames']==item['source_matches']==item['robot_matches']==160
            and item['distinct_reference_frames']==40
            and item['jerk_hz']==item['jerk_samples']==4000
            and item['jerk_window_s']==report['window_s']
            and item['before_native']==pair['before_native'] and item['after_native']==pair['after_native']
            and item['fine_peak_change_pct']==report['fine_peak_change_pct']
            and item['baseline_sha256']==pair['before']['sha256']
            and item['simulation_sha256']==item['fine_sha256']==pair['after']['sha256']
            and item['shared_load_s']==read(key+'Half_audit')['overlaps_s'][3]
            and all(0.<=item[k]<9. for k in ('worst_robot_frame_mae','worst_source_frame_mae'))
            and hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],'fine transfer playback')
    print(path.name,'160 frames verified')


def release(key, render=False, local=False):
    require(key not in (BASE, 'elmd0'), 'need a new paired trial')
    for case in (key, key + 'Half'):
        if not (folder / (case + '_shell.json')).exists():
            job('fir_shell', case)
        if not (folder / (case + '_cmc.json')).exists():
            job('bower_surface', case)
    job('catch_mesh', key)
    contact(key)
    run(key, render, local, review=certify, movie='bay_movie')
    record(key, raw=True)
    verify_contact(key,write=True)
    if render:
        if local:
            job('bay_sync', key)
            job('bay_fine', key)
        check_archive(key, local)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--local-reference', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--sweep', nargs='+', help='Archive all screening outcomes after certification.')
    args = parser.parse_args()
    if args.verify_only:
        check_archive(args.key, args.local_reference)
    else:
        release(args.key, args.render, args.local_reference)
    if args.sweep:
        import json
        from pathlib import Path
        from ash_sweep import report
        cases=json.loads(Path(__file__).with_name('nip_cases.json').read_text())
        summary=report(cases,args.sweep,args.key,baseline=BASE,suffix='_bay')
        (folder/(args.key+'_sweep.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
