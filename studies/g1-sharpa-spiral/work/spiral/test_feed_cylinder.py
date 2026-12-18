"""Regression tests for the triangle and finite-cylinder veto."""
import unittest
import numpy as np
import feed_cylinder as fc

def clipped_distance(vertices):
    # Clip the polygon in 3D, project to XY, and minimize over its boundary.
    for sign in (1,-1):
        out=[]
        for i,p in enumerate(vertices):
            s=vertices[i-1]
            if (s[2]*sign>1)!=(p[2]*sign>1):
                out.append(s+(p-s)*((sign-s[2])/(p[2]-s[2])))
            if p[2]*sign<=1:
                out.append(p)
        vertices=out
    if not len(vertices):return np.inf
    p=np.array(vertices)[:,:2]
    q=np.roll(p,-1,axis=0)
    uv=p[:,0]*q[:,1]-p[:,1]*q[:,0]
    if uv.min()>=0 or uv.max()<=0:return 0.
    return min(np.linalg.norm(x+y*np.clip(-(x@y)/(y@y),0,1)) for x,y in zip(p,q-p))

class SurfaceTests(unittest.TestCase):
    def test_exact(self):
        fc.test()

    def test_clipped(self):
        rng=np.random.default_rng(126)
        q=rng.uniform(-1.5,1.5,(3200,3,3))
        np.testing.assert_allclose(fc.radius(q,1.),[clipped_distance(k) for k in q],atol=1e-9,rtol=1e-9)

    def test_chord(self):
        # Three vertices outside the cylinder, one chord through the reel.
        xyz=np.array([[[.025,.012,0],[.025,-.012,0],[.029,0,.002]]])
        self.assertGreater(np.linalg.norm(xyz[0,:,:2],axis=-1).min(),.027)
        self.assertAlmostEqual(fc.radius(xyz)[0],.025)

if __name__=='__main__':unittest.main()
