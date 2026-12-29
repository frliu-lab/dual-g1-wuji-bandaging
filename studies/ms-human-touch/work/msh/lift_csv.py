"""Export 300 pairs of synchronized samples. See verified_lift.json for full-rate scores."""
import csv
import numpy as np
from lift_demo import traces,BASE

def write():
    trials,_=traces()
    with (BASE/'lift_frames.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['frame','time_s','step_ms','clearance_mm','right_support_N',
                         'left_support_N','table_support_N']+
                         [s+'_'+d+'_N' for s in ('right','left') for d in
                          ('thumb','index','middle','ring','little')])
        for k in range(300):
            for h,z in enumerate(trials):
                i=min(k*40*(h+1),len(z['t'])-1)
                row=np.r_[z['gap'][i],z['support'][i],z['fb'][i,:,:5].flatten()]
                writer.writerow([k,f"{z['t'][i]:.4f}",.5/(h+1)]+[f'{v:.5f}' for v in row])
    data=np.loadtxt(BASE/'lift_frames.csv',delimiter=',',skiprows=1)
    assert data.shape==(600,17) and np.array_equal(data[::2,1],data[1::2,1])
    assert np.max(np.abs(data[data[:,1]>3,6]))==0.
    print(data.shape)
if __name__=='__main__':
    write()
