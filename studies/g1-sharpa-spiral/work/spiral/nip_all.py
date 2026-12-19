"""Both hands and the finite roll, on the same 100 Hz mesh as the viewer."""
import sys
from nip_exact import work,audit_groups
from nip_check import measure,FIELDS
from nip_validate import write,digest
import numpy as np
for name in sys.argv[1:]:
    path=work/(name+'.npz')
    with np.load(path) as z:
        assert int(z['refine'])>=3
        obj=measure({k:z[k] for k in FIELDS})
        print(name,'surface mm',obj['full']['max_mm'],obj['full']['elapsed_s'],flush=True)
    write(name+'_hub',dict(sha256=digest(path),**obj))
    audit_groups(path,['left','right','left_thumb'])

