"""Publish one synchronized row per camera frame and solver clock.

Interval peaks and cumulative saturation include the native samples between
frames. Empty ratios indicate no loaded right little finger in that sample
or interval. Normal forces are filtered except for the explicit raw column.
"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shared_demo import DIR, EVENTS, SECOND, _time_grid, traces


def _ratio(x):
    return '' if not np.isfinite(x) else f'{x:.9f}'


def _write(fp,trials):
    rows = csv.writer(fp)
    rows.writerow(['frame','simulation_s','hz','step','phase','clearance_mm',
          'right_vertical_N','left_vertical_N','table_vertical_N','right_max_digit_slip_mm',
          'left_max_digit_slip_mm']+[h+'_'+f+'_N' for h in ('right','left')
          for f in ('thumb','index','middle','ring','little')]+['right_little_raw_N',
          'right_little_6d_usage','window','interval_start_step','interval_peak_6d_usage',
          'interval_saturated_steps','cumulative_saturation_ms'])
    last = {z['hz']:-1 for z in trials}
    for frame,t in enumerate(_time_grid(trials)):
        for z in trials:
            hz = z['hz']
            k = int(round(t*hz))
            start = last[hz]+1
            phase = next((e[:-6] for e in (EVENTS+SECOND)[::-1] if z[e]<=t),'approach')
            window = next((w for w,(a,b) in z['windows'].items() if a-1.e-9<=z['t'][k]<b-1.e-9),'')
            values = np.r_[z['gap'][k],z['support'][k],z['slip'][k],z['fb'][k,:,:5].ravel(),
                           z['raw'][k,0,4]]
            interval = z['cone'][start:k+1]
            peak = np.nanmax(interval) if np.isfinite(interval).any() else np.nan
            count = z['sat_steps'][k]
            new = count-(z['sat_steps'][start-1] if start else 0)
            rows.writerow([frame,z['t'][k],hz,k,phase,*[f'{x:.6f}' for x in values],
                           _ratio(z['cone'][k]),window,start,_ratio(peak),new,count*1000./hz])
            last[hz] = k


def main():
    trials = traces()
    with TemporaryDirectory(dir=DIR) as tmp:
        dest = Path(tmp)/'shared_frames.csv'
        with dest.open('w',encoding='utf-8',newline='') as fp:
            _write(fp,trials)
        dest.replace(DIR/dest.name)


if __name__=='__main__':
    main()
