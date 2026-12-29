/* Simulator-owned textile state for short controller-parameter trials.
   No object state is set in the full validation runs. */
#include "nipcloth.c"
#define SNAP(X) do { if (sizeof X>4000000-(size_t)(p-begin)) return -1; if (restore) memcpy(&X,p,sizeof X); else memcpy(p,&X,sizeof X); p+=sizeof X; } while(0)
API int experiment_state(unsigned char *p, int restore) {
 unsigned char *begin=p;
 SNAP(P); SNAP(ready); SNAP(rows); SNAP(seam); SNAP(stepno); SNAP(broken); SNAP(formed);
 SNAP(L0); SNAP(stick); SNAP(rest); SNAP(damp); SNAP(flex); SNAP(probe);
 SNAP(contact); SNAP(blade); SNAP(stamp); SNAP(roller); SNAP(last_roller); SNAP(peel); SNAP(start);
 SNAP(taped); SNAP(ntaped); SNAP(threshold); SNAP(compression); SNAP(incoming); SNAP(tack);
 SNAP(digit); SNAP(dr); SNAP(nd); SNAP(nfine); SNAP(former); SNAP(drift);
 SNAP(candidates); SNAP(pc); SNAP(pa); SNAP(pn); SNAP(roll_axis); SNAP(last_payout);
 return (int)(p-begin);
}
