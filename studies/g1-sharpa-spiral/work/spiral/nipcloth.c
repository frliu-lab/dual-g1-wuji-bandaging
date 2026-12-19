/* Explicit damped mass-spring textile, SI units. Rows along wrap, columns across.
   The only prescribed row is the moving peel line of the remaining roll.
   A seam splits the cloth topology; neither side is clamped at the seam. */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define API __declspec(dllexport)
#define M 160
#define N 11
#define DX .0118
#define DS .0115
#define R .046
#define H .00076
#define MASS .000010
#define PI 3.141592653589793
typedef struct {double x,y,z;} V;
static inline V plus(V a,V b){return (V){a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V sub(V a,V b){return (V){a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V mul(V a,double s){return (V){a.x*s,a.y*s,a.z*s};}
static inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V crossprod(V a,V b){return (V){a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static inline double len(V a){return sqrt(dot(a,a));}
static inline V norm(V a){return mul(a,1./fmax(1.e-12,len(a)));}
static inline V rad(double p){return (V){sin(p),0,cos(p)};}
static inline V tanv(double p){return (V){cos(p),0,-sin(p)};}
typedef struct {
    V x,v,f,drag;
    int bond;
    double u,w;
} Point;
static Point P[M*N];
static int ready=0;static int rows,seam,stepno,broken,formed;
static double L0,stick,rest,damp,flex=.52;
static double probe=0;
API void probe_load(double newtons){probe=newtons;}
API void remove_tack(void){stick=0;}
API void setbend(double stiffness){flex=stiffness;}
static V contact[166];
API void reactions(V *p){memcpy(p,contact,sizeof contact);}
static double blade=0,stamp=0;static V roller,last_roller;
API void shear(V *x,double pos){last_roller=roller;roller=*x;blade=pos;}
API double loadcell(void){return stamp;}
static V peel[N],start[N];
static int taped[N],ntaped;
static double threshold=0.,compression=0.,incoming=0.;
API void activation(double limit){threshold=limit;}
/* Any digit may load the terminal adhesive. Measure only inward pressure,
   rejecting axial drag. Relax over 9 ms, without a clock or hand-specific trigger. */
static inline void push_end(V p,V force,double row){
    if(seam>0 && row>=seam-3 && row<=seam){
        p.y=0.;incoming+=fmax(0.,-dot(force,norm(p)));
    }
}
API double pressure(void){return compression;}
static double tack;
API int anchored(void){return ntaped;}
API void fix_head(double k){tack=k;}

static V digit[160];static double dr[160];static int nd,nfine;
API void fine(int n){nfine=n;}
static double soft_k=26.,crosswise=.34,end_factor=1;
static double twist_k=0,split=1.7;
API void subdivide(double a){split=a;}
API void twist_stiffness(double k){twist_k=k;}
API void tab(double scale){end_factor=scale;}
API void hem(double k){crosswise=k;}
API void compliance(double k){soft_k=k;}
API void digits(int count,V *x,double *radius){
    nd=count;
    for(int i=0;i<count;i++){digit[i]=x[i];dr[i]=radius[i];}
}
/* Orthotropic strip with a compliant toe region. Under compression the
   coarse grid stands in for wrinkling. At extension beyond toe, limit
   elongation with the original tangent stiffness. */
static double across=1., diagonal=1., along=1., toe=.18, buckle=1.;
API void weave(double x,double d,double y,double t,double b){
    across=x;diagonal=d;along=y;toe=t;buckle=b;
}
static inline void spring(Point *a,Point *b,double L,double k){
    V d=sub(b->x,a->x); double l=len(d)+1e-14;
    double visc=(twist_k>0 && a>=P+48*N && a<P+56*N)?.027:damp;
    double scale=b-a==1?across:(b-a==N?along:diagonal);
    double e=l-L;
    if(e<0)scale*=buckle;
    double pull=(e+(scale-1.)*fmin(e,toe*L))*k+visc*dot(d,sub(b->v,a->v))/l;
    V f=mul(d,pull/l);a->f=plus(a->f,f);b->f=sub(b->f,f);
}
static inline void bend(Point *a, Point *b, Point *c,double k){
    V D=sub(plus(a->x,c->x),mul(b->x,2));
    V F=mul(D,k);
    a->f=sub(a->f,F);c->f=sub(c->f,F);b->f=plus(b->f,mul(F,2));
}
static inline V mix(V a,V b,double u){return plus(mul(a,1-u),mul(b,u));}
static inline V interp(Point *b,double u,double w){
    return mix(mix(b->x,b[1].x,u),mix(b[N].x,b[N+1].x,u),w);
}
static inline void send(Point *p,Point *b,double u,double w,V force){
    p->f=plus(p->f,force);
    b->f=sub(b->f,mul(force,(1-u)*(1-w)));
    b[1].f=sub(b[1].f,mul(force,u*(1-w)));
    b[N].f=sub(b[N].f,mul(force,(1-u)*w));
    b[N+1].f=sub(b[N+1].f,mul(force,u*w));
}
static inline void layer(int i,int j,V normal){
    Point *p=&P[i*N+j];
    if(p->bond>=0){
        Point *b=&P[p->bond]; double u=p->u,w=p->w;
        V d=sub(sub(p->x,interp(b,u,w)),mul(normal,H));
        double g=dot(d,normal);
        if(g>.0028 || dot(d,d)>.004*.004 || (stick<=0 && g>0)){p->bond=-1;broken++;}
        else{
            V dv=sub(p->v,mix(mix(b->v,b[1].v,u),mix(b[N].v,b[N+1].v,u),w));
            double k=stick*((i==51 || i==52)?end_factor:1.);
            V f=stick>0 ? sub(mul(d,-k),mul(dv,.012)) : mul(normal,-.015*dot(dv,normal));
            if(g<0)f=sub(f,mul(normal,430*g));
            send(p,b,u,w,f);return;
        }
    }
    // Release liner on the supply side beyond the marked cut.
    if(i>55)return;
    if(stepno%12!=0 || i<17 || (seam>=0 && i>seam))return;
    double best=.00165; int found=-1;double bu=0,bw=0;
    for(int l=i-30;l<=i-19;l++)if(l>=0&&l!=seam){
        for(int k=0;k<N-1;k++){
            Point *b=&P[l*N+k]; V r=sub(p->x,b->x);
            if(dot(r,r)>.00045)continue;
            V x=sub(b[1].x,b->x),z=sub(b[N].x,b->x);
            double xx=dot(x,x),zz=dot(z,z),xz=dot(x,z);
            double det=xx*zz-xz*xz;
            if(det<1e-13)continue;
            double u=(dot(x,r)*zz-dot(z,r)*xz)/det, w=(dot(z,r)*xx-dot(x,r)*xz)/det;
            if(u<-.04||u>1.04||w<-.04||w>1.04)continue;
            u=fmax(0,fmin(1,u));w=fmax(0,fmin(1,w));
            V diff=sub(p->x,interp(b,u,w));
            if(dot(diff,normal)<-.00025)continue;
            double d=len(diff);
            if(d<best){best=d;found=l*N+k;bu=u;bw=w;}
        }
    }
    if(found>=0 && i==55 && compression<threshold){
        Point *b=P+found;
        double g=dot(sub(p->x,interp(b,bu,bw)),normal);
        if(g<H)send(p,b,bu,bw,mul(normal,430*(H-g)));
        return;
    }
    if(found>=0){
        p->bond=found;p->u=bu;p->w=bw;formed++;
    }
}
API int init(double phi,double y,double freeL,double adhesive,double preload){
    incoming=compression=0.;ready=0;memset(taped,0,sizeof(taped));ntaped=0;memset(P,0,sizeof(P));stick=adhesive;rest=preload;damp=.012;
    seam=-1;stepno=formed=broken=0;
    int wound=0;
    rows=wound+(int)round(freeL/DS);
    L0=wound*DS+freeL/rest;
    for(int i=0;i<=rows;i++){
        double dist=(i-wound)*DS*rest;
        double a=phi+fmin(0.,dist)/.0467;
        double radius=R+.00038;
        V base=plus(mul(rad(a),radius),mul(tanv(a),fmax(0.,dist)*freeL/((rows-wound)*DS*rest)));
        base.y=y-dist*.078+fmax(0,dist)*.078;
        for(int j=0;j<N;j++){
            Point *p=&P[i*N+j]; p->x=base;p->x.y+=DX*(j-5);p->bond=-1;
            if(i==rows)peel[j]=p->x;
        }
    }
    return rows;
}
/* Contact quadrature on both triangles of each material cell. Each
   sample resolves against the hand in the physics loop. Impulses go
   back to its three nodes and the corresponding dynamic phalanx. */
static double contact_k=0.,comp=0.,guard=0.;
API void density(double k,double padding,double collision){contact_k=k;comp=padding;guard=collision;}
/* Roll and pad already exchange normal traction over their common area.
   Gradually introduce the free-sheet quadrature as material leaves that
   compressed region. Include the evolving rest length of the last cell. */
static double blend_len=.012,pinky_pad=0,vel_ratio=1.,mix_stiff=1.;
static V former[166],drift[166];
API void blend(double length,double edge,double damping,double base){
    blend_len=length;pinky_pad=edge;vel_ratio=damping;mix_stiff=base;
    ready=0;
}
typedef struct {int idx, g;double u,w,r,k;V pos;} Site;
static Site candidates[4096];
static double th_k[5]={0},th_pad[5]={0};
API void support(double k,double pad,double k2,double pad2){
    th_k[3]=k;th_pad[3]=pad;th_k[4]=k2;th_pad[4]=pad2;
}
API void reinforcement(double k,double pad,double k2,double pad2,double k3,double pad3) {
    th_k[0]=k;th_pad[0]=pad;th_k[1]=k2;th_pad[1]=pad2;th_k[2]=k3;th_pad[2]=pad3;
}
static double free_k=0.,free_margin=0.;
API void flap(double stiffness,double margin){free_k=stiffness;free_margin=margin;}
/* Surface finite elements near the moving peel line. The interior
   nodes are massless. They follow piecewise linear interpolation in
   free space, or rest on the roll under compression. The two edges
   of a folded selvage meet at the finite cylinder shoulder. */
static int refine=0;
API void tessellation(int n){refine=n;}
static V pc,pa,pn;
static inline V wrap_vertex(V v,V *corners,double *w,int last,int n,
                            V centre,V axial,V normal,V *radial,int *cap){
    V q=sub(v,centre); double h=dot(q,axial);
    V rad=sub(q,mul(axial,h));double rr=dot(rad,rad);
    if(rr>.036*.036 || rr<1.e-14 || fabs(h)>.07)return v;
    for(int l=0;l<4;l++)if(w[l]>1.-1e-8)return v;
    double edge=0.;
    for(int l=0;l<4;l++)if(w[l]>1.-1./n-1e-8){
        if(last && l>=2)continue;
        V d=sub(corners[l],centre);double a=dot(d,axial);
        V r=sub(d,mul(axial,a));
        if(fabs(a)>=.0589998 && dot(r,r)<.027*.027)
            edge=copysign(.05938,a);
    }
    if(edge && fabs(h)<.05938){v=plus(v,mul(axial,edge-h));*cap=1;}
    double r=sqrt(rr);
    double rad_min=.02738;
    /* Adjacent to the embedded peel line retain a supporting plane.
       Subsequent facets use the cylinder offset by half a ply. */
    if(last && w[2]+w[3]>=1.-1./n-1e-8){
        double d=dot(rad,normal)/r;
        if(d>.7)rad_min=fmax(rad_min,.027001/d);
    }
    if(r<rad_min){
        *radial=mul(rad,1./r);
        return plus(v,mul(*radial,rad_min-r));
    }
    return v;
}
static inline V curved(V v,Point *p,double u,double w,int line,V *rad,int *cap){
    double s=fmax(0.,u+w-1.);
    V b[]={p[0].x,p[1].x,p[N].x,p[N+1].x};
    double l[]={1-u-w+s,u-s,w-s,s};
    return wrap_vertex(v,b,l,line==rows-1,refine,pc,pa,pn,rad,cap);
}
/* The independent tester reconstructs shape functions with the same
   kernel. No access to finger geometry, measured forces or audit flags. */
API void elements(int n,int count,V *v,V *x,int *idx,double *l,int *last,V *basis){
    for(int i=0;i<count;i++){
        V b[4],r={0},p={0};int cap=0;
        for(int k=0;k<4;k++){
            b[k]=x[idx[i*4+k]];
            p=plus(p,mul(b[k],l[4*i+k]));
        }
        v[i]=wrap_vertex(p,b,l+i*4,last[i],n,basis[0],basis[1],basis[2],&r,&cap);
    }
}
static inline int graded(int line){
    return refine && line>=rows-5 && (line>55 || rows<=55 || (seam<0 && !blade));
}
static int enumerate(V *pads,double ds,double step) {
    int count=0;
    int first=seam>=0?seam+1:(rows>11?rows-11:0);
    if(seam>=0 && free_k>0.)first=seam-6;
    for(int g=0;g<6+nd-nfine;g++){
        V c=g<6?pads[g]:digit[g-6];
        double r=g<6?.00965:(dr[g-6]-.0005)/.70;
        if(ready)drift[g]=mul(sub(c,former[g]),vel_ratio/step);
        else drift[g]=(V){0};
        former[g]=c;
        if(g>=36&&g<=41)r+=pinky_pad;
        /* Sharpa pad ids 0/3 and their corresponding link samples. */
        int type=(g==3 || (g>=6 && g<12))?0:(g==0 || (g>=44&&g<50))?1:
            (g>=36&&g<44)?2:((g>=14&&g<=15)||(g>=22&&g<=23))?3:
            ((g>=16&&g<=19)||(g>=24&&g<=27)||g==4||g==5)?4:-1;
        int specific=type>=0&&th_k[type]>0;
        double skin=specific?th_pad[type]:comp;
        double stiff=specific?th_k[type]:contact_k;
        r+=skin;
        int close_to_core=len(sub(c,roller))<=.15;
        if(!close_to_core && (seam<0 || free_k<=0.))continue;
        for(int i=first;i<rows;i++)for(int j=0;j<10;j++){
            if(i==seam || (!close_to_core && i>seam))continue;
            int idx=i*N+j;Point *p=P+idx;
            V delta=sub(c,p->x);
            if(dot(delta,delta)>(r+.029)*(r+.029))continue;
            int n=graded(i)?refine:3;
            for(int y=0;y<=n;y++)for(int x=0;x<=(j==9?n:n-1);x++){
                if(y==n && i+1<rows && i+1!=seam)continue;
                double u=(double)x/n,w=(double)y/n,s=fmax(0.,u+w-1.);
                V pos=plus(plus(mul(p->x,1-u-w+s),mul(p[1].x,u-s)),plus(mul(p[N].x,w-s),mul(p[N+1].x,s)));
                V r0={0};int cap=0;
                if(graded(i))pos=curved(pos,p,u,w,i,&r0,&cap);
                V d=sub(pos,c);
                if(dot(d,d)<(r+.002)*(r+.002) && count<4096) {
                    double length=i==rows-1?ds*(1.-w):ds+(rows-2-i+1.-w)*DS;
                    double a=blend_len<=0?1.:fmin(1.,length/blend_len);
                    a=a*a*(3.-2.*a);
                    double k=mix_stiff+(stiff-mix_stiff)*a;
                    double range=r-(1.-a)*fmax(0.,skin-.00035);
                    if(seam>0&&i<seam) {
                        range=r-skin+free_margin;
                        k=free_k;
                    }
                    candidates[count++]=(Site){idx,g,u,w,range,k,c};
                }
            }
        }
    }
    ready=1;return count;
}
static double nip_depth=0.;
static V roll_axis;
API void nip(double depth){nip_depth=depth;}
/* At the nip there is a single load path. Pad/roll normal contact is
   already integrated by the rigid solver. Transition to independent
   fabric traction as the sheet separates from the winding. */
static inline double free_fraction(V x){
    if(nip_depth<=0.||seam>=0||guard<=0.)return 1.;
    V q=sub(x,roller);
    double h=dot(q,roll_axis);
    if(fabs(h)>.059)return 1.;
    double g=(len(sub(q,mul(roll_axis,h)))-.027)/nip_depth;
    g=fmax(0.,fmin(1.,g));
    return g*g*(3.-2.*g);
}
static void subcontacts(int count,int nt,V *reaction,double *out,V rim){
    for(int id=0;id<count;id++){
        Site c=candidates[id];Point *p=P+c.idx;double u=c.u,w=c.w,s=fmax(0.,u+w-1.);
        V pos=plus(plus(mul(p->x,1-u-w+s),mul(p[1].x,u-s)),plus(mul(p[N].x,w-s),mul(p[N+1].x,s)));
        V radial={0};int cap=0,active=graded(c.idx/N);
        if(active)pos=curved(pos,p,u,w,c.idx/N,&radial,&cap);
        V d=sub(pos,c.pos);
        if(dot(d,d)>=c.r*c.r)continue;
        V vel=plus(plus(mul(p->v,1-u-w+s),mul(p[1].v,u-s)),plus(mul(p[N].v,w-s),mul(p[N+1].v,s)));
        V n=norm(d);
        V force=mul(n,free_fraction(pos)*fmax(0.,c.k*(c.r-len(d))-.005*dot(sub(vel,drift[c.g]),n)));
        if(active && refine!=3)force=mul(force,9./(refine*refine));
        V total=force;
        if(active && (cap || dot(radial,radial)>.5)){
            /* The supported normal traction is applied to the roll.
               Only a compressive force can seat the sheet. The three
               dynamic nodes receive the remaining finger traction. */
            V onroll=mul(radial,fmin(0.,dot(force,radial)));
            if(cap){
                V normal=mul(pa,copysign(1.,dot(sub(pos,pc),pa)));
                onroll=plus(onroll,mul(normal,fmin(0.,dot(force,normal))));
            }
            force=sub(force,onroll);
            *reaction=plus(*reaction,onroll);
            V corr=crossprod(sub(pos,rim),mul(onroll,1./nt));
            out[10]+=corr.x;out[11]+=corr.y;out[12]+=corr.z;
        }
        p->f=plus(p->f,mul(force,1-u-w+s));p[1].f=plus(p[1].f,mul(force,u-s));
        p[N].f=plus(p[N].f,mul(force,w-s));p[N+1].f=plus(p[N+1].f,mul(force,s));
        push_end(pos,force,c.idx/N+w);
        contact[c.g]=sub(contact[c.g],mul(total,1./nt));
        /* Include normal pressure carried by the same right thumb sensor
           between material vertices on the free end after the cut. */
        if(c.g==0 && seam>0 && c.idx/N>=50 && c.idx/N<seam)stamp+=len(force)/nt;
    }
}
/* Optional unilateral roll contact. The split is a change of material
   discretization. Place its new node on the outside of the contact surface
   before taking the first dynamical step with that material point. */
static double unilateral=0.,clear_end=.000001;
API void edge_gap(double offset){clear_end=offset;}
API void cylinder(double enable){unilateral=enable;}
/* Modes >=2 use a radial support along all eleven columns of the
   newly released sheet. This prevents the two free edge nodes from
   folding around the cylinder cap while their facets cut through it.
   Mode 3 additionally enforces the outgoing tangent half-space. */
static inline V outside(V x,V origin,V axial,V normal,int first){
    V q=sub(x,origin);double a=dot(q,axial);
    V rad=sub(q,mul(axial,a));double r=len(rad);
    if(unilateral>=5.){
        /* A newly created row lies on the lateral surface. Using an end
           face projection here would instantaneously fold the selvage. */
        if(first==2 && r<.02738 && r>1e-9 && (unilateral<8||unilateral==10||((unilateral==8||unilateral==9)&&r<.02624)||(unilateral==11&&rows>=49)))return plus(x,mul(rad,.02738/r-1.));
        double cap=unilateral==6?.05938:unilateral==7?.0591:unilateral==9?.059005:unilateral>=8?.059+clear_end:.059;
        if(fabs(a)<=cap && r<.02738 && r>1e-9){
            if(cap-fabs(a)<.02738-r)return plus(x,mul(axial,copysign(cap,a)-a));
            return plus(x,mul(rad,.02738/r-1.));
        }
        return x;
    }else if(unilateral>=4.){
        // Normal support for the newly unreeled portion until the next
        // two stations have cleared the rim. Keep the terminal material
        // on the leading patch free to tilt while being attached.
        if(rows>=5 && r<.02738 && r>1.e-9 && fabs(a)<.067)
            return plus(x,mul(rad,.02738/r-1.));
    }else if(unilateral>=2.){
        if(first && unilateral>=3.){
            double gap=dot(q,normal)-.027;
            if(gap<0.)return sub(x,mul(normal,gap));
        }
        double min_radius=unilateral>=2.5?.02789:.02738;
        if(r<min_radius && r>1e-9)return plus(x,mul(rad,min_radius/r-1.));
        return x;
    }
    if(fabs(a)<=.059 && r<.02738 && r>1e-9){
        if(.059-fabs(a)<.02738-r)
            return plus(x,mul(axial,copysign(.059,a)-a));
        return plus(x,mul(rad,.02738/r-1.));
    }
    return x;
}
static int remesh=0;
static double last_payout;
API void transport(int mode){remesh=mode;}
API int advance(double step,int nt,double payout,V *rim,V *pads,int cut,double *out){
    if(!stepno)last_roller=roller;
    double feed_rate=stepno?(payout-last_payout)/step:0.;
    last_payout=payout;
    double length=L0+payout;
    double ds=length-(rows-1)*DS;
    if(seam<0 && ds>=split*DS && rows<M-1){
        for(int j=0;j<N;j++){
            Point *p=&P[rows*N+j];p[N]=*p;
            p->x=mix(p[-N].x,p->x,DS/ds);
            if(unilateral>0.)p->x=outside(p->x,last_roller,norm(sub(peel[10],peel[0])),norm(sub(peel[5],last_roller)),2);
            p->v=mix(p[-N].v,p->v,DS/ds);
            if(remesh){
                /* Transport the same material coordinate during subdivision.
                   A moving payout edge is not a material point. Its speed
                   alone does not give the velocity of the new row. */
                V x=mix(p[-N].x,peel[j],DS/ds);
                V vel=mix(p[-N].v,mul(sub(rim[j],peel[j]),1./step),DS/ds);
                if(remesh>=2)vel=sub(vel,mul(sub(peel[j],p[-N].x),DS*feed_rate/(ds*ds)));
                V delta=sub(p->x,x);
                if(dot(delta,delta)>1e-22){
                    /* Differentiate the same moving cylindrical projection as
                       the position. This avoids an artificial impact on the
                       first substep of an already seated material sample. */
                    V next=outside(plus(x,mul(vel,step)),roller,norm(sub(rim[10],rim[0])),norm(sub(rim[5],roller)),1);
                    p->v=mul(sub(next,p->x),1./step);
                }else if(remesh>=2)p->v=vel;
            }
        }
        rows++;ds-=DS;
    }
    if(cut>=0 && seam<0)seam=cut;
    ds=fmax(ds,.25*DS);
    double dt=step/nt;
    V axial=norm(sub(rim[10],rim[0]));
    roll_axis=axial;V centre=roller;
    V translation=stepno?mul(sub(centre,last_roller),1./step):(V){0};
    V dA=stepno?mul(sub(axial,norm(sub(peel[10],peel[0]))),1./step):(V){0};
    unsigned char near[16*N][160];unsigned char nnear[16*N]={0};
    for(int i=0;i<15*N && i<rows*N;i++){
        V p=P[rows*N-1-i].x;
        for(int k=0;k<nd;k++){
            if(k>=nd-nfine && rows*N-1-i<56*N) break;
            V d=sub(p,digit[k]);
            if(dot(d,d)<(dr[k]+.004)*(dr[k]+.004))near[i][nnear[i]++]=k;
        }
    }
    pc=last_roller;pa=norm(sub(peel[10],peel[0]));pn=norm(sub(peel[5],pc));
    int count=contact_k>0?enumerate(pads,ds,step):0;
    memset(contact,0,sizeof contact);stamp=0;double twist=0;V reaction={0};double squeeze=0;
    for(int substep=1;substep<=nt;substep++){
        for(int j=0;j<N;j++){
            Point *p=&P[rows*N+j];
            p->x=mix(peel[j],rim[j],(double)substep/nt);
            p->v=mul(sub(rim[j],peel[j]),1./step);
        }
        for(int i=0;i<(rows+1)*N;i++)P[i].f=(V){0,-2.05*MASS,-9.593*MASS};
        if(seam>0 && probe>0){
            for(int c=0;c<N;c++){
                Point *tip=&P[seam*N+c];V radial=tip->x;radial.y=0;
                tip->f=plus(tip->f,mul(norm(radial),probe/N));
            }
        }
        for(int i=0;i<=rows;i++){
            double l=i==rows-1?ds:DS,diag=sqrt(l*l+DX*DX);
            for(int j=0;j<N;j++){
                Point *p=&P[i*N+j];
                if(j<N-1)spring(p,p+1,DX,85);
                /* Transverse reinforcement in the last 34.5 mm. */
                if(j<N-2)bend(p,p+1,p+2,(i>=49 && i<=55)?crosswise:.34);
                if(i<rows&&i!=seam&&!(i==55 && j+.5<blade)){
                    spring(p,p+N,l,144*DS/l);
                    if(j<N-1){
                        spring(p,p+N+1,diag,24);
                        spring(p+1,p+N,diag,24);
                        /* Mixed difference penalty on twist of the end strip. */
                        if(i>=49 && i<55 && twist_k>0){
                            V r=sub(sub(p[N+1].x,p[N].x),sub(p[1].x,p->x));
                            V dv=sub(sub(p[N+1].v,p[N].v),sub(p[1].v,p->v));
                            V v=plus(mul(r,twist_k),mul(dv,.010));
                            p->f=sub(p->f,v);p[N+1].f=sub(p[N+1].f,v);
                            p[1].f=plus(p[1].f,v);p[N].f=plus(p[N].f,v);
                        }
                    }
                if(i<rows-1&&i+1!=seam&&!(i==54 && j+.5<blade))bend(p,p+N,p+2*N,flex);
                }
            }
        }
        for(int i=0;i<rows;i++)for(int j=0;j<N;j++){
            Point *p=&P[i*N+j];
            V u=p->x;u.y=0;
            double rr=len(u);
            if((seam>0 && i>seam) || (guard>0 && unilateral<=0 && seam<0 && i>=rows-7)){
                V off=sub(p->x,centre);
                double depth=dot(off,axial);
                V d=sub(off,mul(axial,depth));
                if(fabs(depth)<.059 && dot(d,d)<.02738*.02738){
                    V n=norm(d);
                    double f=(seam>0?1.:guard)*fmax(0,(.02738-len(d))*450-.02*dot(n,p->v));
                    if(guard>0){
                        V speed=plus(translation,mul(dA,depth));
                        double scale=seam>0?1.:guard;
                        f=fmax(0,(.02738-len(d))*450*scale-.022*sqrt(scale)*dot(n,sub(p->v,speed)));
                        /* The hub normal acts at the node, not at the peel line.
                           Its axial torque should be identically zero. */
                        V corr=crossprod(sub(p->x,rim[5]),mul(n,-f/nt));
                        out[10]+=corr.x;out[11]+=corr.y;out[12]+=corr.z;
                    }
                    p->f=plus(p->f,mul(n,f));
                    reaction=sub(reaction,mul(n,f));
                }
            }
            if(seam>0 && i>seam){
                double ht=.97791932*p->x.z+.20898276*p->x.y+.266;
                if(ht<.00038){
                    V vz={0,.20898276,.97791932};
                    p->f=plus(p->f,mul(vz,fmax(0,(.00038-ht)*520-.02*dot(p->v,vz))));
                }
            }
            if(rr<.055){
                V n=mul(u,1./fmax(rr,1.e-9));
                // A pressure-sensitive leader. Elastic, releasable surface contacts.
                if(i==0 && tack>0){
                    if(taped[j]==0 && rr<.04665){
                        start[j]=plus(mul(n,R+.5*H),(V){0,p->x.y,0});
                        taped[j]=1;ntaped++;
                    }
                    if(taped[j]==1){
                        V dx=sub(p->x,start[j]);
                        if(dot(dx,dx)>.003*.003){taped[j]=-1;ntaped--;}
                        else p->f=sub(p->f,plus(mul(dx,tack),mul(p->v,.034)));
                    }
                }
                if(rr<R+H*.5){
                    double vn=dot(p->v,n);
                    double fn=fmax(0,(R+.5*H-rr)*1000-.041*vn);
                    V vt=sub(p->v,mul(n,vn));
                    p->drag=plus(p->drag,mul(vt,dt));
                    V f=plus(mul(p->drag,260),mul(vt,.022));
                    double q=fmin(1,.67*fn/(len(f)+1.e-14));p->drag=mul(p->drag,q);
                    p->f=plus(p->f,sub(mul(n,fn),mul(f,q)));squeeze+=fn;
                }else p->drag=(V){0};
                layer(i,j,n);
            }
            if(i>=rows-15 || (seam>0 && i>=47))for(int g=0;g<6;g++){
                V dif=sub(p->x,pads[g]);
                if(dot(dif,dif)<.010*.010){
                    V n=norm(dif);
                    double normal=free_fraction(p->x)*fmax(0,(.010-len(dif))*420-.022*dot(n,p->v));
                    p->f=plus(p->f,mul(n,normal));
                    push_end(p->x,mul(n,normal),i);
                    contact[g]=sub(contact[g],mul(n,normal/nt));
                    if(seam>0 && i<=seam && i>=50 && g==0)stamp+=normal/nt;
                }
            }
            if(i>=rows-15){
                int L=rows*N-1-i*N-j;
                for(int g=0;g<nnear[L];g++){
                    int k=near[L][g];
                    V dif=sub(p->x,digit[k]);
                    if(dot(dif,dif)<dr[k]*dr[k]){
                        V normal=norm(dif);
                        double push=free_fraction(p->x)*fmax(0,(dr[k]-len(dif))*(k>=nd-nfine?155.:soft_k)-.010*dot(normal,p->v));
                        p->f=plus(p->f,mul(normal,push));
                        push_end(p->x,mul(normal,push),i);
                        contact[k+6]=sub(contact[k+6],mul(normal,push/nt));
                    }
                }
            }
        }
        double frac=(double)substep/nt;
        pc=mix(last_roller,centre,frac);
        pa=norm(mix(sub(peel[10],peel[0]),sub(rim[10],rim[0]),frac));
        pn=norm(sub(P[rows*N+5].x,pc));
        subcontacts(count,nt,&reaction,out,rim[5]);
        for(int j=0;j<N;j++){
            V ff=P[rows*N+j].f;
            reaction=plus(reaction,ff);
            for(int c=0;c<3;c++)out[7+c]+=((double*)&ff)[c]*(j-5)*DX/nt;
        }
        double u=(double)substep/nt;
        V next_origin=mix(last_roller,centre,u);
        V next_axis=norm(mix(sub(peel[10],peel[0]),sub(rim[10],rim[0]),u));
        V next_normal=norm(sub(P[rows*N+5].x,next_origin));
        for(int i=0;i<rows*N;i++){
            Point *p=&P[i];
            p->v=mul(plus(p->v,mul(p->f,dt/MASS)),1-4*dt);
            if(unilateral>0. && seam<0 && i>=(rows-12)*N){
                /* Solve the unilateral relative normal velocity for the
                   semi-implicit step. Accumulate equal and opposite impulse
                   and its moment at the contact location on the hub. */
                V trial=plus(p->x,mul(p->v,dt));
                V delta=sub(outside(trial,next_origin,next_axis,next_normal,i>=(rows-1)*N),trial);
                if(dot(delta,delta)>0.){
                    V f=mul(delta,MASS/(dt*dt));
                    p->v=plus(p->v,mul(delta,1./dt));
                    reaction=sub(reaction,f);
                    V corr=crossprod(sub(trial,rim[5]),mul(f,-1./nt));
                    out[10]+=corr.x;out[11]+=corr.y;out[12]+=corr.z;
                }
            }
            p->x=plus(p->x,mul(p->v,dt));
        }
        compression+=dt/(.009+dt)*(incoming-compression);incoming=0.;
        stepno++;
    }
    for(int j=0;j<N;j++)peel[j]=rim[j];
    out[0]=reaction.x/nt;out[1]=reaction.y/nt;out[2]=reaction.z/nt;

    out[3]=squeeze/nt;out[4]=formed;out[5]=broken;out[6]=ds;
    return rows;
}
API void snapshot(V *output,double *bonds){
    for(int i=0;i<(rows+1)*N;i++){output[i]=P[i].x;bonds[i]=P[i].bond;}
}

typedef struct {
   Point pts[M*N]; V edge[N],begin[N];int stuck[N];
   int r,s,step,b,f,anchors; double l;
} Saved;
API int storage(void){return sizeof(Saved);}
API void save_state(Saved *p){
 memcpy(p->pts,P,sizeof P);memcpy(p->edge,peel,sizeof peel);
 memcpy(p->stuck,taped,sizeof taped);memcpy(p->begin,start,sizeof start);
 p->r=rows;p->s=seam;p->step=stepno;p->b=broken;p->f=formed;p->anchors=ntaped;p->l=L0;
}
API void restore_state(Saved *p){
 memcpy(P,p->pts,sizeof P);memcpy(peel,p->edge,sizeof peel);
 memcpy(taped,p->stuck,sizeof taped);memcpy(start,p->begin,sizeof start);
 rows=p->r;seam=p->s;stepno=p->step;broken=p->b;formed=p->f;ntaped=p->anchors;L0=p->l;
}



