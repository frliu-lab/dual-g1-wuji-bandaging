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
static int rows,seam,stepno,broken,formed;
static double L0,stick,rest,damp,flex=.52;
static double probe=0;
API void probe_load(double newtons){probe=newtons;}
API void remove_tack(void){stick=0;}
API void setbend(double stiffness){flex=stiffness;}
static V contact[166];
API void reactions(V *p){memcpy(p,contact,sizeof contact);}
static double blade=0,stamp=0;static V roller;
API void shear(V *x,double pos){roller=*x;blade=pos;}
API double loadcell(void){return stamp;}
static V peel[N],start[N];
static int taped[N],ntaped;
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
static inline void spring(Point *a,Point *b,double L,double k){
    V d=sub(b->x,a->x); double l=len(d)+1e-14;
    double visc=(twist_k>0 && a>=P+48*N && a<P+56*N)?.027:damp;
    double pull=(l-L)*k+visc*dot(d,sub(b->v,a->v))/l;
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
    if(found>=0){
        p->bond=found;p->u=bu;p->w=bw;formed++;
    }
}
API int init(double phi,double y,double freeL,double adhesive,double preload){
    memset(taped,0,sizeof(taped));ntaped=0;memset(P,0,sizeof(P));stick=adhesive;rest=preload;damp=.012;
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
typedef struct {int idx, g;double u,w,r;V pos;} Site;
static Site candidates[4096];
static int enumerate(V *pads) {
    int count=0;
    int first=seam>=0?seam+1:(rows>11?rows-11:0);
    for(int g=0;g<6+nd-nfine;g++){
        V c=g<6?pads[g]:digit[g-6];
        double r=g<6?.00965:(dr[g-6]-.0005)/.70;
        r+=comp;
        if(len(sub(c,roller))>.15)continue;
        for(int i=first;i<rows;i++)for(int j=0;j<10;j++){
            int idx=i*N+j;Point *p=P+idx;
            V delta=sub(c,p->x);
            if(dot(delta,delta)>(r+.029)*(r+.029))continue;
            for(int y=0;y<=3;y++)for(int x=0;x<=(j==9?3:2);x++){
                if(y==3 && i+1<rows)continue;
                double u=x/3.,w=y/3.,s=fmax(0.,u+w-1.);
                V pos=plus(plus(mul(p->x,1-u-w+s),mul(p[1].x,u-s)),plus(mul(p[N].x,w-s),mul(p[N+1].x,s)));
                V d=sub(pos,c);
                if(dot(d,d)<(r+.002)*(r+.002) && count<4096)
                    candidates[count++]=(Site){idx,g,u,w,r,c};
            }
        }
    }
    return count;
}
static void subcontacts(int count,int nt){
    for(int id=0;id<count;id++){
        Site c=candidates[id];Point *p=P+c.idx;double u=c.u,w=c.w,s=fmax(0.,u+w-1.);
        V pos=plus(plus(mul(p->x,1-u-w+s),mul(p[1].x,u-s)),plus(mul(p[N].x,w-s),mul(p[N+1].x,s)));
        V d=sub(pos,c.pos);
        if(dot(d,d)>=c.r*c.r)continue;
        V vel=plus(plus(mul(p->v,1-u-w+s),mul(p[1].v,u-s)),plus(mul(p[N].v,w-s),mul(p[N+1].v,s)));
        V n=norm(d);
        V force=mul(n,fmax(0.,contact_k*(c.r-len(d))-.005*dot(vel,n)));
        p->f=plus(p->f,mul(force,1-u-w+s));p[1].f=plus(p[1].f,mul(force,u-s));
        p[N].f=plus(p[N].f,mul(force,w-s));p[N+1].f=plus(p[N+1].f,mul(force,s));
        contact[c.g]=sub(contact[c.g],mul(force,1./nt));
    }
}
API int advance(double step,int nt,double payout,V *rim,V *pads,int cut,double *out){
    double length=L0+payout;
    double ds=length-(rows-1)*DS;
    if(seam<0 && ds>=split*DS && rows<M-1){
        for(int j=0;j<N;j++){
            Point *p=&P[rows*N+j];p[N]=*p;
            p->x=mix(p[-N].x,p->x,DS/ds);
            p->v=mix(p[-N].v,p->v,DS/ds);
        }
        rows++;ds-=DS;
    }
    if(cut>=0 && seam<0)seam=cut;
    ds=fmax(ds,.25*DS);
    double dt=step/nt;
    V axial=norm(sub(rim[10],rim[0]));
    V centre=roller;
    unsigned char near[16*N][160];unsigned char nnear[16*N]={0};
    for(int i=0;i<15*N && i<rows*N;i++){
        V p=P[rows*N-1-i].x;
        for(int k=0;k<nd;k++){
            if(k>=nd-nfine && rows*N-1-i<56*N) break;
            V d=sub(p,digit[k]);
            if(dot(d,d)<(dr[k]+.004)*(dr[k]+.004))near[i][nnear[i]++]=k;
        }
    }
    int count=contact_k>0?enumerate(pads):0;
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
            if((seam>0 && i>seam) || (guard>0 && seam<0 && i>=rows-7)){
                V off=sub(p->x,centre);
                double depth=dot(off,axial);
                V d=sub(off,mul(axial,depth));
                if(fabs(depth)<.059 && dot(d,d)<.02738*.02738){
                    V n=norm(d);
                    double f=(seam>0?1.:guard)*fmax(0,(.02738-len(d))*450-.02*dot(n,p->v));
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
                    double normal=fmax(0,(.010-len(dif))*420-.022*dot(n,p->v));
                    p->f=plus(p->f,mul(n,normal));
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
                        double push=fmax(0,(dr[k]-len(dif))*(k>=nd-nfine?155.:soft_k)-.010*dot(normal,p->v));
                        p->f=plus(p->f,mul(normal,push));
                        contact[k+6]=sub(contact[k+6],mul(normal,push/nt));
                    }
                }
            }
        }
        subcontacts(count,nt);
        for(int j=0;j<N;j++){
            V ff=P[rows*N+j].f;
            reaction=plus(reaction,ff);
            for(int c=0;c<3;c++)out[7+c]+=((double*)&ff)[c]*(j-5)*DX/nt;
        }
        for(int i=0;i<rows*N;i++){
            Point *p=&P[i];
            p->v=mul(plus(p->v,mul(p->f,dt/MASS)),1-4*dt);
            p->x=plus(p->x,mul(p->v,dt));
        }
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


