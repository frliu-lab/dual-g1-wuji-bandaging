/* Exact predicate calls only need triangles whose padded AABBs overlap.
   Bounds are expressed in the same hand-link frame as the narrow phase. */
#include <stdint.h>
__declspec(dllexport) void pairs(int n, double *lo,double *hi,int m,double *u,double *w,
                                 uint8_t *keep,uint8_t *test) {
    for(int j=0;j<m;j++){
        double *a=u+j*3,*b=w+j*3;
        for(int i=0;i<n;i++){
            double *x=lo+i*3,*y=hi+i*3;
            if(x[0]>b[0]+1.e-10||a[0]>y[0]+1.e-10||
               x[1]>b[1]+1.e-10||a[1]>y[1]+1.e-10||
               x[2]>b[2]+1.e-10||a[2]>y[2]+1.e-10)continue;
            test[j]=keep[i]=1;
        }
    }
}
