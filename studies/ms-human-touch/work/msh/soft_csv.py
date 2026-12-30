"""Publish one synchronized row per camera frame and solver clock.

Interval peaks and cumulative saturation include the native samples between
frames. Empty ratios indicate no loaded right little finger in that sample
or interval. Normal forces are filtered except for the explicit raw column.
If only one clock is still running, held_last_frame marks the other view's
last measurement. It adds zero saturation steps and zero slip.
"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from alternate_demo import SECOND
from soft_demo import DIR, step_at, timeline, traces
from transfer_demo import EVENTS


def _ratio(x):
    return '' if not np.isfinite(x) else f'{x:.9f}'


def _write(fp,trials):
    rows = csv.writer(fp)
    rows.writerow(['frame','simulation_s','hz','step','phase','clearance_mm',
          'right_vertical_N','left_vertical_N','table_vertical_N','right_max_digit_slip_mm',
          'left_max_digit_slip_mm']+[h+'_'+f+'_N' for h in ('right','left')
          for f in ('thumb','index','middle','ring','little')]+['right_little_raw_N',
          'right_little_6d_usage','window','interval_start_step','interval_peak_6d_usage',
          'interval_saturated_steps','cumulative_saturation_ms',
          'right_index_slip_mm','interval_right_index_slip_mm','display_time_s','held_last_frame'])
    last = {z['hz']:-1 for z in trials}
    for frame,t in enumerate(timeline(trials)):
        for z in trials:
            hz = z['hz']
            k = step_at(z,t)
            start = last[hz]+1
            first = 'closing' if z['t'][k]>=z['grip'] else 'approach'
            phase = next((e[:-6] for e in (EVENTS+SECOND)[::-1] if z[e]<=z['t'][k]),first)
            # The first 200 ms of unloading also occur in the receive window.
            window = '+'.join(w for w,(a,b) in z['windows'].items() if a-1.e-9<=z['t'][k]<b-1.e-9)
            values = np.r_[z['gap'][k],z['support'][k],z['slip'][k],z['fb'][k,:,:5].ravel(),
                           z['raw'][k,0,4]]
            interval = z['cone'][start:k+1]
            peak = np.nanmax(interval) if np.isfinite(interval).any() else np.nan
            count = z['sat_steps'][k]
            new = count-(z['sat_steps'][start-1] if start else 0)
            slip = z['index_slip']
            dx = slip[k]-(slip[start-1] if start else 0.)
            rows.writerow([frame,z['t'][k],hz,k,phase,*[f'{x:.6f}' for x in values],
                           _ratio(z['cone'][k]),window,start,_ratio(peak),new,count*1000./hz,
                           f'{slip[k]:.10f}',f'{dx:.10f}',t,int(t>z['t'][-1]+1.e-9)])
            last[hz] = k


def main():
    trials = traces()
    with TemporaryDirectory(dir=DIR) as tmp:
        dest = Path(tmp)/'soft_frames.csv'
        with dest.open('w',encoding='utf-8',newline='') as fp:
            _write(fp,trials)
        dest.replace(DIR/dest.name)


if __name__=='__main__':
    main()
