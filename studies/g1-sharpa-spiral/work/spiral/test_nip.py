"""Geometric regressions. No robot or demonstration movie is required."""
import unittest
import numpy as np
from feed_cylinder import radius
from nip_surface import frame,patch,material_mesh

def data(r,n,opened=0):
    # Cylinder around z. The first available strip subtends 27 degrees.
    theta=np.linspace(-.47,0,r+1)
    web=np.zeros((r+1,11,3))
    web[:,:,0]=.02738*np.cos(theta[:,None])
    web[:,:,1]=.02738*np.sin(theta[:,None])
    web[-1,:,0]=.027
    web[:,:,2]=.0118*np.arange(-5,6)
    return dict(web=web[None],rows=[r],refine=n,x=np.zeros((1,3)),
                axis=np.array([[0.,0.,1.]]),logkey=np.array([[0,0,opened]]))

class NipTests(unittest.TestCase):
    def test_chord(self):
        for n in (3,4):
            z=data(1,n)
            v=z['web'][0].reshape(-1,3)
            self.assertLess(radius(v[[[0,11,1]]])[0],.027)
            V,F,_=material_mesh(z,0)
            np.testing.assert_array_equal(V[:len(v)],v)
            self.assertGreaterEqual(radius(V[F]).min(),.027-1e-9)

    def test_selvage(self):
        z=data(1,4)
        z['web'][0,0,10,:2]*=.84
        z['web'][0,0,10,2]=.059001
        V,F,_=material_mesh(z,0)
        self.assertGreaterEqual(radius(V[F]).min(),.027-1e-9)
        np.testing.assert_array_equal(V[10],z['web'][0,0,10])

    def test_rendered_topology(self):
        for n in (3,4):
            for rows,opened in ((1,0),(5,0),(31,0),(64,0),(64,3),(64,11)):
                z=data(rows,n,opened)
                V,F,ids=material_mesh(z,0)
                first,X=patch(z,0)
                width=X.shape[1]
                i,j=np.indices((len(X)-1,width-1))
                tris=((i*width+j).reshape(-1,1)+[0,width,1,1,width,width+1]).reshape(-1,3)
                np.testing.assert_array_equal(V[F[-len(tris):]],X.reshape(-1,3)[tris])
                self.assertEqual(len(F),len(ids))
                self.assertEqual(len(F),20*first-2*min(10,opened)+len(tris))
                if opened:
                    self.assertFalse(np.any((ids>=1100)&(ids<1100+2*min(opened,10))))

    def test_no_false_lift(self):
        z=data(4,4)
        z['web'][:,:,:,0]+=.1
        V,F,_=material_mesh(z,0)
        first,X=patch(z,0)
        np.testing.assert_allclose(X[::4,::4],z['web'][0],atol=1e-12)
        np.testing.assert_allclose(X[2,2],.5*(X[0,4]+X[4,0]),atol=1e-12)
if __name__=='__main__':unittest.main()

