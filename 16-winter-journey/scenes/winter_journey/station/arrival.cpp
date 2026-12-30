// Reuse the seven coaches, cab, chassis, wheel cranks, plough, and track.
#define EXPRESS
#include "train.cpp"
#include "noise.h"
namespace stop {
constexpr float v0=14/3.6f, decel=(14-4)/3.6f/5;
float distance(float t){return (v0-.5f*decel*t)*t;}
float speed(float t){return v0-decel*t;}
constexpr float origin=87;
float centre(float t){return origin+distance(t)-distance(2.5f);}
Frame train(float t){return vehicle(centre(t),11);}
V mouth(Frame body){return body(0,5.95f,4.96f);}
void camera4(){
 auto p=road(origin);
 float a=.394f;
 front=p.d*cosf(a)+p.r*sinf(a);
 rightward=front.cross(up);
 F=947.f/640;horizon=111.f/640;
 shiftX=29.f;
 eye=p.o-front*38.7f+up*15.48f;
}
V groundAt(float x,float y,float z){
 V ray=front+rightward*((x-W*.5f-shiftX)/(F*W))+up*((horizon*W-y)/(F*W));
 return eye+ray*((eye.z-z)/-ray.z);
}
V lights[3];
void consist(float t){
 station=centre(t)+8.1f;
 seconds=(200+(20*20-v0*v0)/(2*decel)+distance(t))/20;
 shot=4;camera4();
 tris.clear();windows.clear();outward.clear();roadEnd=0;
 Frame p=train(t);
 engine(p);engineEnd=tris.size();
 for(int j=0;j<7;j++){
  auto q=vehicle(station-26.25-19.62*j,13);
  tube(p(0,j?-9.3:-7.75,1.04),q(0,9.33,1.04),.143,.143,dark,8);
  coach(q,j);p=q;
 }
 fill_n(zbuf,N,0.f);fill_n(lampmap,cone*cone,0.f);
 fill_n(shadow,SW*SH,1e6f);
 for(int i=0;i<tris.size();i++){raster<false>(i);raster<true>(i);raster<false,true>(i);}
 int j=0;
 for(auto v:{V{808,1011,786},V{924,735,601},V{994,550,461}}){
  V foot=groundAt(v.x*W/1145.f,v.y*W/1145.f,.89f);
  lights[j++]=foot+up*((v.y-v.z)/1145.f*(foot-eye).dot(front)/F);
 }
}
float luminaires(V p,V n,V view){
 float light=0;
 for(auto l:lights){
  V d=l-p;
  float cast=10/(7+d.dot(d));
  light+=cast*(max(0.f,n.dot(d.unit()))+2*powf(max(0.f,n.dot((view+d.unit()).unit())),22));
 }
 return light;
}
C surface(V p,V n,Mat m,int i){
 V view=(eye-p).unit();
 if(n.dot(view)<0)n=n*(-1);
 float key=luminaires(p,n,view),h=p.z;
 C c=shade(p,n,m,i);
 if(m.coachId>=0){
  Frame f=vehicles[m.coachId];
  float x=(p-f.o).dot(f.r),y=(p-f.o).dot(f.d);
  if(h>=3.66f){
   float seam=abs(remainder(y,2.35f));
   float cover=sat(.48f+noise3({x*2,y*2,0})+.24f*billow({x*4,y*5,3}));
   c=(C{29,40,58}+C{44,54,62}*cover)*(.50f+.4f*n.z+.2f*cos(x*2.1f));
   if(seam<.062f)c=c*.43f;
  }else if(h>1.19f&&abs(x)>1.39f){
   c=c*.78f;
  }
 }else if(i<ploughStart){
  float x=(p-loco.o).dot(loco.r),y=(p-loco.o).dot(loco.d);
  if(y<-4.44f&&h>=3.22f){
   c=C{20,26,35}*(.65f+.37f*n.z+.35f*noise3(p*6));
   if(n.z>.62f)c=c+C{44,57,73}*sat(.33f+1.2f*noise3({x*3,y*4,h*2}));
  }else if(y<-1.5&&y>=-4.44f&&h>3.95f){
   c=C{50,63,83}*(.65f+.34f*n.z+.21f*billow({x,y,h}));
  }else if(y<-1.5&&h>1.55f&&fabs(n.dot(loco.d))>.9f){
   c=C{49,15,20};
   if(y>-4.44f&&fabs(x)>.71f&&fabs(x)<1.34f&&h>2.8f&&h<3.68f)
    c=C{201,109,36}*(.8f+.25f*cos(x*6));
  }else if(y>=-1.5&&y<7.32f&&h>1.54f){
   c=c*.23f+C{4,8,14}*(.8f+.4f*n.z);
   if(h<3.67f&&y>-.95f){
    float spec=powf(sat(1.f-fabs(n.z-.43f)*1.2f),8);
    c=c+C{153,71,14}*spec*sat(-n.dot(loco.r))*(.29f+key);
   }
   if(m.shine==brass.shine)c=C{122,79,45}*(.53f+.35f*n.z);
   if(h>3.68f)c=C{22,29,39}*(1+.44f*n.z);
   if(h>3.66f&&y>5.34f&&y<6.55f&&abs(x)<.59f){
    // The chimney is silhouetted against dark firs. Resolve both sides
    // of the lip and the grazing reflection on the platform side.
    V axis=loco(0,5.95f,h);
    float side=(p-axis).dot(rightward);
    float cold=sat((-side-.035f)*5.f);
    float amber=sat((side-.035f)*5.f);
    float rim=sat(1-fabsf(h-4.82f)/.22f);
    c=C{10,14,19}+C{46,74,102}*cold+C{143,80,26}*amber*(.78f+key);
    if(h>4.947f)c=C{14,19,25};
    else c=c+C{104,114,109}*rim;
   }
  }
 }
 if(i<engineEnd&&h<1.45f)c=c*.30f;
 if(i<engineEnd&&h>1.5f&&m.emit>.92f)c=c*.6f;
 if(m.coachId>=0&&h>3.66f)key*=.25f;
 return c+C{113,51,14}*(key*(.26f+m.shine));
}
// Plume parcels start on the open rim. Turbulent entrainment grows the
// volume and mixes its momentum with the crosswind, as in train.cpp.
struct Vapor{float tau,shade;};
Vapor vol[N];
void exhaust(float t,C*out){
 fill_n(vol,N,Vapor{});
 auto air=road(origin);
 V wind=air.r*4.05f+air.d*.32f;
 for(int j=int(100*t);j>100*(t-5.2f);--j){
  float born=j*.01f,age=max(0.f,t-born);
  Frame b=train(born);
  float pulse=.5f+.5f*cosf(4*distance(born)/1.01f);
  V pos=mouth(b);
  V vel=b.d*speed(born)+up*(5.4f+1.55f*pulse+.55f*sinf(born*4.1f));
  float radius=.38f,buoy=1.5f;
  for(float a=0;a<age;a+=.04f){
   float dt=min(.04f,age-a);
   V flow=wind+up*(.19f*sinf(3*born+a)+.12f*cosf(8*born+a))+air.d*(.42f*sinf(6*born));
   float dr=(vel-flow).norm()*.109f*dt;
   float keep=powf(radius/(radius+dr),3);
   vel=flow+(vel-flow)*keep+up*(buoy*dt);
   pos=pos+vel*dt;radius+=dr;buoy*=keep;
  }
  V q=screen(pos); if(q.z<2)continue;
  float R=radius*W*F/q.z*(1+.74f*sqrtf(age))*(.67f+.33f*sat(age*6));
  float light=.79f+.27f*luminaires(pos,up,(eye-pos).unit())+.16f*expf(-age*4);
  for(int y=max(0,int(q.y-R));y<=min(L-1,int(q.y+R));y++){
   for(int x=max(0,int(q.x-R));x<=min(W-1,int(q.x+R));x++){
    float u=(x-q.x)/R,v=(y-q.y)/R;
    float g=1-u*u-v*v;
    if(g<=0)continue;
    int i=y*W+x;
    if(zbuf[i]*(q.z-.23f*radius)>1)continue;
    float tau=.26f*g*g*expf(-.67f*age)*(.74f+.31f*pulse)*sat(5.2f-age);
    vol[i].tau+=tau;
    vol[i].shade+=tau*light*(1-.4f*v);
   }
  }
 }
 for(int i=0;i<N;i++)if(vol[i].tau>0){
  float x=i%W,y=i/W;
  float f=billow({x*.043f+t*2.66f,y*.045f+t*.34f,t*.81f});
  float opacity=1-expf(-vol[i].tau*clamp(.86f+f,.2f,1.7f));
  out[i]=mix(out[i],C{145,140,148}*((1+.53f*f)*vol[i].shade/vol[i].tau),opacity);
 }
}
extern "C" void arrival(float t,C* out,float *pts){
 consist(t);
 for(int i=0;i<N;i++){
  float x=i%W,y=i/W;
  // The three posts stand between the track and the camera.
  bool obscured=false;
  for(V l:lights){
   V q=screen(l);
   float k=(q.y-110.f)/330.f,v=(y-q.y)/k;
   float width=v<-20?3.f:v<-9?16-( -9-v)*.96f:v<14?14-(v+9)*.32f:2.8f;
   if(v>-35&&v<121&&fabsf(x-q.x)<width*k)obscured=true;
  }
  if(obscured)continue;
  if(zbuf[i]==0){
   if(y<285)continue;
   V p=groundAt(x,y,0);
   if((p-eye).norm()>85)continue;
   float s=along(p);
   auto f=road(s);
   float r=(p-f.o).dot(f.r);
   float w=sat((2.55f-fabs(r))*.91f);
   if(w>0){
    float a=s-station;
    out[i]=out[i]*(1-w*.49f*sat(.9f-a));
    float d=(p-lamp).norm();
    out[i]=out[i]+C{237,124,43}*(w*beam(p)*sat(2-a*.065f)*.63f);
    if(a>0)out[i]=out[i]+C{66,33,10}*(w/(1+.055f*d*d));
   }
   if(r<-1.7f&&r>-6&&s<station-15){
    V pt=groundAt(x,y,.89f);
    float k=0;
    for(auto light:windows){
     V d=light-pt;float dd=d.dot(d);
     if(dd<25&&d.dot(f.r)>0)k+=max(0.f,1-dd/25)/(1+dd);
    }
    out[i]=out[i]+C{99,43,10}*k;
   }
   continue;
  }
  V p=eye+(front+rightward*((x-W*.5f-shiftX)/(F*W))+up*((W*horizon-y)/(F*W)))*(1/zbuf[i]);
  auto &tr=tris[face[i]];
  out[i]=surface(p,(tr.b-tr.a).cross(tr.c-tr.a).unit(),tr.mat,face[i]);
 }
 exhaust(t,out);
 auto mark=[&](V p){auto q=screen(p);*pts++=q.x;*pts++=q.y;};
 mark(mouth(loco));mark(loco(0,2.65f,4.21f));mark(loco(0,.2f,4.21f));
 mark(loco(0,5.95f,3.5f));mark(loco(0,-3.f,4.22f));mark(lamp);
 for(int i=-22;i<=24;i++){
  auto f=road(centre(t)+i);
  mark(f(-.72f,0,0));mark(f(.72f,0,0));
 }
 for(int j:{0,1,2})mark(lights[j]);
 *pts++=speed(t);*pts++=distance(t);
}
}
