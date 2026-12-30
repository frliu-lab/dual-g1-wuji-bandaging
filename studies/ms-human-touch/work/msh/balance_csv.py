"""Publish one synchronized row per camera frame and solver clock.

Interval peaks and cumulative saturation include the native samples between
frames. Empty ratios indicate no loaded finger in that sample
or interval. Normal forces are filtered except for the explicit raw columns.
If only one clock is still running, held_last_frame marks the other view's
last measurement. It adds zero saturation steps and zero slip. Intervals are
inclusive at each end. Finger totals count simultaneous saturations separately.
Any-digit totals count a physical sample only once. The ten-digit channels
follow the right thumb through little finger, then the same on the left.
Legacy right_little_* and interval_* fields retain their original meanings.
"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from alternate_demo import SECOND
from balance_audit import DIGITS, SIDES
from balance_demo import DIR, step_at, timeline, traces
from transfer_demo import EVENTS


def _ratio(x):
    return '' if not np.isfinite(x) else f'{x:.9f}'


def _write(fp,trials):
    rows = csv.writer(fp)
    digits = [(h,f,side+'_'+finger) for h,side in enumerate(SIDES)
              for f,finger in enumerate(DIGITS)]
    extra = ['interval_any_digit_saturated_steps','interval_digit_sum_saturated_steps',
             'cumulative_any_digit_ms','cumulative_digit_sum_ms']
    for h,f,name in digits:
        if name!='right_little':
            extra.extend((name+'_raw_N',name+'_6d_usage'))
        extra.extend(name+'_'+key for key in (
            'interval_contact_steps','interval_peak_6d_usage','interval_saturated_steps',
            'cumulative_saturation_ms','baseline_final_saturation_ms'))
    rows.writerow(['frame','simulation_s','hz','step','phase','clearance_mm',
          'right_vertical_N','left_vertical_N','table_vertical_N','right_max_digit_slip_mm',
          'left_max_digit_slip_mm']+[h+'_'+f+'_N' for h in ('right','left')
          for f in ('thumb','index','middle','ring','little')]+['right_little_raw_N',
          'right_little_6d_usage','window','interval_start_step','interval_peak_6d_usage',
          'interval_saturated_steps','cumulative_saturation_ms',
          'right_index_slip_mm','interval_right_index_slip_mm','display_time_s','held_last_frame']+extra)
    last = {z['hz']:-1 for z in trials}
    ticks = {z['hz']:np.zeros((2,5),np.int64) for z in trials}
    elapsed = {z['hz']:0 for z in trials}
    for frame,t in enumerate(timeline(trials)):
        for z in trials:
            hz = z['hz']
            k = step_at(z,t)
            start = last[hz]+1
            first = 'closing' if z['t'][k]>=z['grip'] else 'approach'
            phase = next((e[:-6] for e in (EVENTS+SECOND)[::-1] if z[e]<=z['t'][k]),first)
            # The first 200 ms of unloading also occur in the receive window.
            window = '+'.join(w for w,(a,b) in z['windows'].items() if a-1.e-9<=z['t'][k]<b-1.e-9)
            values = np.r_[z['gap'][k],z['support'][k],z['slip'][k],z['fb'][k,:,:5].ravel()]
            interval = z['cone'][start:k+1]
            peak = np.nanmax(interval) if np.isfinite(interval).any() else np.nan
            count = z['sat_steps'][k]
            new = count-(z['sat_steps'][start-1] if start else 0)
            slip = z['index_slip']
            dx = slip[k]-(slip[start-1] if start else 0.)
            section = slice(start,k+1)
            sat = z['saturated'][section]
            new_counts = sat.sum(axis=0)
            new_any = int(sat.any(axis=(1,2)).sum())
            ticks[hz] += new_counts
            elapsed[hz] += new_any
            unit = 1000./hz
            details = [new_any,int(new_counts.sum()),elapsed[hz]*unit,int(ticks[hz].sum())*unit]
            contacts = z['live'][section].sum(axis=0)
            for h,f,name in digits:
                if name!='right_little':
                    details.extend([f"{z['raw'][k,h,f]:.9g}",_ratio(z['usage'][k,h,f])])
                high = np.nanmax(z['usage'][section,h,f]) if contacts[h,f] else np.nan
                details.extend([contacts[h,f],_ratio(high),new_counts[h,f],ticks[hz][h,f]*unit,
                               z['previous']['counts'][h,f]*unit])
            rows.writerow([frame,z['t'][k],hz,k,phase,*[f'{x:.6f}' for x in values],
                           f"{z['raw'][k,0,4]:.9g}",_ratio(z['cone'][k]),window,start,_ratio(peak),new,count*1000./hz,
                           f'{slip[k]:.10f}',f'{dx:.10f}',t,int(t>z['t'][-1]+1.e-9),*details])
            last[hz] = k
    for z in trials:
        hz = z['hz']
        if last[hz]!=len(z['t'])-1 or not np.array_equal(ticks[hz],z['counts']):
            raise ValueError(f'incomplete finger intervals at {hz} Hz')


def main():
    trials = traces()
    with TemporaryDirectory(dir=DIR) as tmp:
        dest = Path(tmp)/'balance_frames.csv'
        with dest.open('w',encoding='utf-8',newline='') as fp:
            _write(fp,trials)
        dest.replace(DIR/dest.name)


if __name__=='__main__':
    main()
