/* Free spring scissors. SI, world translations and rotation columns.
   Small slider + blade inertia reflected to a single handle coordinate.
   Contact states are elastic tangential displacements in the material frame. */
#include <math.h>
#include <string.h>
#define API __declspec(dllexport)
typedef struct{double x,y,z;} V;
static V add(V a,V b){return (V){a.x+b.x,a.y+b.y,a.z+b.z};}
static V sub(V a,V b){return (V){a.x-b.x,a.y-b.y,a.z-b.z};}
static V mul(V a,double c){return (V){a.x*c,a.y*c,a.z*c};}
static double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V cross(V a,V b){return (V){a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static double len(V a){return sqrt(dot(a,a));}
static V unit(V a){return mul(a,1./fmax(len(a),1e-15));}
typedef struct {
 V X,U,W,i,j,k,last[3],mem[12];
 double q,v;
} Body;
static const V com={.053,-.040,0};
static V world(Body *s,V a){return add(add(mul(s->i,a.x),mul(s->j,a.y)),mul(s->k,a.z));}
static V local(Body *s,V a){return (V){dot(s->i,a),dot(s->j,a),dot(s->k,a)};}
static V drag(V *u,V v,double dt,double limit,double kt,double damp,int *sliding){
 *u=add(*u,mul(v,dt)); V f=add(mul(*u,kt),mul(v,damp));
 double ratio=limit/(len(f)+1.e-14);
 if(ratio<1){*sliding=1; f=mul(f,ratio); *u=mul(*u,ratio);}
 return f;
}
API void init(Body *s,V *R,V *P){
 memset(s,0,sizeof(Body));s->i=R[1];s->j=R[2];s->k=R[3];
 s->X=add(R[0],world(s,com));memcpy(s->last,P,3*sizeof(V));
}
static double reach(double a){return .063*cos(a)-.073*sin(a);}
static void step(Body *s,V *P,V *spin,double h,int n,double *o,double mass,double mu,double effort,V extra){
 double dt=h/n;
 V vel[3];for(int g=0;g<3;g++)vel[g]=mul(sub(P[g],s->last[g]),1./h);
 double open=reach(.205),stop=.063-open;
 V inertia=mul((V){.000160,.000044,.00019},mass/.038);
 memset(o,0,59*sizeof(double));
 for(int it=0;it<n;it++){
  V F=add((V){0,0,-9.81*mass},extra),M={0};
  double slide=-5.0-68*s->q-3.0*s->v-effort;
  for(int g=0;g<3;g++){
   int sign=g?-1:1;
   V pos=add(s->last[g],mul(vel[g],dt*(it+1)));
   V p=add(com,local(s,sub(pos,s->X)));
   double x0=g?open+s->q:.086;
   // Spherical finger recess, half-angle 35 degrees. Outside the cup
   // the nearest point on the rim handles separation and escape.
   double rc=.0102,sa=.573576436,ca=.819152044;
   V cup={x0+sign*(.0055+rc),g==1?-.067:g==2?-.091:-.079,0};
   V offset=sub(p,cup);
   double side=hypot(offset.y,offset.z);
   V vec=unit(offset);
   if(-sign*vec.x<ca)vec=(V){-sign*ca,sa*offset.y/fmax(side,1e-12),sa*offset.z/fmax(side,1e-12)};
   V face=add(cup,mul(vec,rc));
   V dif=sub(p,face);double gap=len(dif);
   o[24+g]=p.y-cup.y;
   o[27+g]=p.z;
   if(gap>=.0095 || sign*(p.x-x0)<0. || (side<1e-10 && sign*offset.x>0.)){s->mem[g]=(V){0};continue;}
   V normal=unit(dif),r=world(s,sub(face,com));
   V dv=local(s,sub(vel[g],add(s->U,cross(s->W,r))));dv=add(dv,cross(local(s,spin[g]),sub(face,p)));if(g)dv.x-=s->v;
   double vn=dot(dv,normal);
   double fn=fmax(0.,14000*(.0095-gap)-7.*vn);
   int slip=0;
   V vt=sub(dv,mul(normal,vn));
   // Relaxation of a rolling elastomer contact patch.
   s->mem[g]=mul(sub(s->mem[g],mul(normal,dot(s->mem[g],normal))),1.-dt/.030);
   // Log the uncapped trial before applying the friction law on every internal step.
   double raw=len(add(mul(add(s->mem[g],mul(vt,dt)),1800.),mul(vt,3.)));
   if(fn>1.e-10)o[50+g]=fmax(o[50+g],raw/(mu*fn));
   o[53+g]=fmax(o[53+g],raw-mu*fn);
   V ft=drag(&s->mem[g],vt,dt,mu*fn,1800.,3.,&slip);
   if(slip)o[56+g]=fmax(o[56+g],fn);
   V force=sub(ft,mul(normal,fn));
   V fw=world(s,force); F=add(F,fw); M=add(M,cross(r,fw));
   if(g)slide+=force.x;
   V back=mul(fw,-1./n), moment=cross(world(s,sub(face,p)),back);
   for(int u=0;u<3;u++){
     o[32+6*g+u]+=((double*)&back)[u];
     o[35+6*g+u]+=((double*)&moment)[u];
   }
   o[13+g]+=fn/n;o[16+g]+=len(ft)/n;o[19+g]+=slip/(double)n;
  }
  /* Padded ends of the two grips, underside of the hub, and blades. */
  double angle=acos((s->q+open)/hypot(.063,.073))-atan2(.073,.063);
  for(int k=0;k<8;k++){
   V pt=k<4?(V){k<2?.086:open+s->q,-.079+((k&1)?.014:-.014),.020}:
        k<6?(V){k==4?.027:.051,-.017,.020}:
        (V){.17*sin((k-6)*angle),.17*cos((k-6)*angle),0};
   V r=world(s,sub(pt,com));
   double pen=.730+(k<6?.006:.0016)-s->X.z-r.z;
   if(pen<=0){s->mem[3+k]=(V){0};continue;}
   V v=add(s->U,cross(s->W,r));
   if(k==2||k==3)v=add(v,mul(s->i,s->v));
   double fn=fmax(0.,pen*8500.-5.*v.z); v.z=0;
   int slip=0;V f=mul(drag(&s->mem[3+k],v,dt,.62*fn,6000.,3.,&slip),-1);
   f.z=fn;F=add(F,f);M=add(M,cross(r,f));o[22]+=fn/n;
   if(k==2||k==3)slide+=dot(f,s->i);
  }
  s->v+=dt*slide/.014;s->q+=s->v*dt;
  if(s->q<=0){s->q=0;s->v=fmax(0,s->v);}
  if(s->q>=stop){s->q=stop;s->v=fmin(0,s->v);}
  s->U=add(s->U,mul(F,dt/mass));s->X=add(s->X,mul(s->U,dt));
  V w=local(s,s->W),L={w.x*inertia.x,w.y*inertia.y,w.z*inertia.z};
  V torque=sub(local(s,M),cross(w,L));
  V a={torque.x/inertia.x,torque.y/inertia.y,torque.z/inertia.z};
  s->W=add(s->W,mul(world(s,a),dt));
  s->i=unit(add(s->i,mul(cross(s->W,s->i),dt)));
  s->j=add(s->j,mul(cross(s->W,s->j),dt));
  s->k=unit(cross(s->i,s->j));s->j=cross(s->k,s->i);
 }
 V C=sub(s->X,world(s,com));memcpy(o,&C,sizeof(V));
 for(int i=0;i<3;i++){o[3+3*i]=((double*)&s->i)[i];o[4+3*i]=((double*)&s->j)[i];o[5+3*i]=((double*)&s->k)[i];}
 o[12]=acos((s->q+open)/hypot(.063,.073))-atan2(.073,.063);
 o[23]=s->q;o[30]=len(s->U);o[31]=len(s->W);
 memcpy(s->last,P,3*sizeof(V));
}
API void rollout(Body *s,V *P,V *spin,double h,int n,double *o,double mass,double mu,double *forces,int frames){
 for(int j=0;j<frames;j++)step(s,P+3*j,spin+3*j,h,n,o+j*59,mass,mu,forces[4*j],*(V*)(forces+4*j+1));
}

