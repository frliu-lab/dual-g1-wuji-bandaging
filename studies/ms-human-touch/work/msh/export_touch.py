"""Export force feedback and semantic bins at the exact times shown in the movie."""
import csv
import json
import numpy as np
from benchmark import OUT, digest
from sense import CHANNELS, SIDES

def export():
    run='grip_4000_12_touch'
    info=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    trial=next(x for x in info['runs'] if x['run']==run)
    data=OUT/(run+'.npz')
    if digest(data)!=trial['sha256']:
        raise ValueError('trace has changed since verification')
    with np.load(data) as z:
        f=z['fb'][::80]
        level=z['levels'][::80]
        load=z['load'][::80]
        shear=z['shear'][::80]
    channels=[s+'_'+d for s in SIDES for d in CHANNELS]
    path=OUT/'touch_50Hz.csv'
    with path.open('w',encoding='utf-8',newline='') as file:
        writer=csv.writer(file,lineterminator='\n')
        writer.writerow(['t_s','right_external_N','left_external_N']+
                        [key+'_'+q for q in ['normal_filtered_N','shear_raw_N','level'] for key in channels])
        for i,(x,y,w,b) in enumerate(zip(f,shear,load,level)):
            writer.writerow([f'{i*.02:.2f}',f'{w:.5f}',f'{-w if w else 0:.5f}']+
                            [f'{v:.6f}' for v in np.r_[x.flatten(),y.flatten()]]+b.flatten().tolist())
    check=np.loadtxt(path,skiprows=1,delimiter=',')
    assert check.shape==(270,39)
    np.testing.assert_allclose(check[:,3:15],f.reshape(270,12),rtol=0,atol=5.1e-7)
    np.testing.assert_array_equal(check[:,27:],level.reshape(270,12))
    print(path.name,check.shape,digest(path))

if __name__=='__main__':
    export()
