"""One row per camera time and clock. Compute slip over all intervening solver steps."""
import csv
import numpy as np
from transfer_demo import traces, _time_grid, DIR, EVENTS


def main():
    trials=traces()
    with (DIR/'transfer_frames.csv').open('w',encoding='utf-8',newline='') as fp:
        rows=csv.writer(fp)
        rows.writerow(['frame','simulation_s','hz','step','phase','clearance_mm',
              'right_vertical_N','left_vertical_N','table_vertical_N','right_max_digit_slip_mm',
              'left_max_digit_slip_mm']+[h+'_'+f+'_N' for h in ('right','left')
              for f in ('thumb','index','middle','ring','little')])
        for frame,t in enumerate(_time_grid(trials)):
            for z in trials:
                k=int(round(t*z['hz']))
                phase=next((e[:-6] for e in EVENTS[::-1] if z[e]<=t),'approach')
                values=np.r_[z['gap'][k],z['support'][k],z['slip'][k],z['fb'][k,:,:5].ravel()]
                rows.writerow([frame,z['t'][k],z['hz'],k,phase,*[f'{x:.6f}' for x in values]])


if __name__=='__main__':
    main()
