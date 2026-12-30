C haze{48,66,91};
float along(V p){
 float s=station;
 for(int k=0;k<3;k++){
  Frame f=road(s);
  s+=(p-f.o).dot(f.d);
 }
 return s;
}
C background(int x,int y){
 float u=x*1145.f/W,v=y*1145.f/W;
 if(shot==1){
  C c=at(3,u,v);
  // Ground intersections for window bounce and the headlight on the bridge.
  if(v>465&&v<956){
   V ray=front+rightward*((u-572.5f)/2250)+up*((183-v)/2250);
   V pos=eye+ray*(eye.z*2250/(v-183));
   float s=along(pos);
   Frame p=road(s);float side=(pos-p.o).dot(p.r);
   if(abs(side)<2.8f){
    float stripe=exp(-sq((side+1.75f)*1.35f));
    float f=0;
    for(auto &w:windows)if(fabs(w.y-pos.y)<3)f+=1/(1+sq(pos.x-w.x)+sq(pos.y-w.y));
    c=c*(.64f+.36f*sat(abs(side)*.5f))+C{29,14,3}*(stripe*f)+C{109,59,18}*beam(pos);
   }
  }
  return c;
 }
#ifdef CONTINUOUS
 // A single skyline. The mountain pass and the tree line occupy
 // different bearings. Sample it with this pixel's camera ray.
 V ray=front+rightward*((x-.5f*W-shiftX)/(W*F))+up*((horizon*W-y)/(W*F));
 float forward=max(.01f,ray.dot(forest.axis));
 float fx=.5f+forest.lens*ray.dot(forest.axis.cross(up))/forward;
 float fy=forest.level-forest.lens*ray.z/forward;
 float fir=sat((1.40f-fx)/.40f)*sat((fy+.20f)/.20f);
 // Below the skyline the arch opens onto a second, lower tree line.
 fir*=sat((1.10f-fy)/.27f);
 float treeX=abs(wrap(366.f+719.06f*fx+1144,0,2288)-1144);
 float treeY=abs(fy)*1145.f;
 C trees=at(4,treeX,treeY)*(.91f-.45f*sat(-5*fy));
 if(fir>=1)return trees;
 float az=atan2(front.y,front.x);
 u=572.5f+1145.f*1.53f*ray.dot(rightward);
 v=1145.f*(.581f-1.53f*ray.z);
#else
 if(shot==3){
  float fx=u-1145*shiftX/W;
  return at(4,abs(fx*.628f+366),v)*.91f;
 }
 float az=atan2(front.y,front.x);
#endif
 float xx=u+1250*(az-.1f);
 float tx=abs(wrap(xx+1144,0,2288)-1144);
 float wood=85+(.55f*u+121*az);
 if(v<836){
  C mountain=at(3,tx,48+.68f*(v-196));
  C sky=at(1,tx*.68f,v*.29f);
  float md=hypot(u-(935-1420*(az-.29)),v-157);
  float cloud=at(1,972+(u-(935-1420*(az-.29))),v-80).y;
  C high=mix(sky,mountain,sat((v-136)/210))+
    C{125,135,146}*(.52f*expf(-md/105)+.54f*sat((39-md)/3))*(.71f+.26f*sat(cloud/190));
  C valley=mix(high,at(4,wood,240+(v-668)*.8f)*.68f,sat((v-561)/274));
#ifdef CONTINUOUS
  return mix(valley,trees,fir);
#else
  return valley;
#endif
 }
#ifdef CONTINUOUS
 return mix(at(4,wood,240+(v-668)*.8f)*.68f,trees,fir);
#else
 return at(4,wood,240+(v-668)*.8f)*.68f;
#endif
}
#ifdef EXPRESS
#include "express.h"
#endif
C shade(V p,V n,Mat m,int id){
 V view=(eye-p).unit();
 if(n.dot(view)<0)n=n*(-1);
 float k=lit(p),sun=max(0.f,n.dot(moon))*k;
 float shine=powf(max(0.f,n.dot((view+moon).unit())),38)*m.shine*k;
 float warm=beam(p)*(.53f+.47f*max(0.f,n.dot((lamp-p).unit())));
 if(p.z<4.5&&p.z>-2.7){
  for(auto &w:windows)if(abs(p.y-w.y)<4&&abs(p.x-w.x)<3.35){
   V d=w-p;
   #ifdef EXPRESS
   float q=d.dot(d),side=d.dot(outward[&w-windows.data()]);
   warm+=1.32f*sat((.42f-side)/.37f)*sat((22-q)*.21f)
              *max(0.f,n.dot(d.unit()))/(.68f+q);
#else
   if(d.dot(d)<22&&d.dot(outward[&w-windows.data()])<.18f)
    warm+=1.32f*max(0.f,n.dot(d.unit()))/(.68+d.dot(d));
#endif
  }
 }
#ifdef PACKED
#ifdef EXPRESS
 if(m.coachId==-2){
   float slope=sat(.51f+.49f*n.z);
   C body=mix(C{134,157,183},snowBase(along(p),p.x,p.z),.30f);
   return body*(.55f+.55f*slope+.33f*sun)+C{189,95,31}*warm;
 }
#endif
 if(m.coachId==-2)return m.c*(.76f+.24f*n.z+.19f*sun)+C{240,130,54}*warm;
#endif
 C c=m.c*(.40f+.39f*sun+.32f*m.emit);
 float h=p.z;
 if(id<roadEnd){
  float s=along(p);
  auto r=road(s);
  float x=(p-r.o).dot(r.r);
  if(s<82&&h<-.27){
   float a=wrap(s+128,0,21);
   float edge=-11+sqrtf(max(0.f,81-sq(a-10.5f)));
   float frost=expf(-sq((h-edge)*1.82f));
   C stone=sample(1,a*81+42,-h*75,5,837,264,485);
   C lip=sample(1,s*73,759-80*h,16,754,1036,72);
   c=mix(stone,lip,sat(1.4f+h));
   c=c*(.91f+.21f*sun+.26f*frost);
   if(m.c.z>210)c=c*.6f+C{43,59,76}*(.42f+frost);
   if(abs(x)<2.13f)c=c*.43f;
  }else{
#ifdef BLANKET
   if(shot==3 && s>85 && (abs(x)>1.36f || h>=.10f))
     return surfaceColour(p,n,s,x,k,sun,m,warm);
#endif
   C packed=sample(4,x*92+21*s,1015+51*s-9*x,34,992,1060,321);
   float exposed=1-sat((abs(x)-.88f)*2);
   if(h<.10&&abs(x)<1.36){
    float grain=at(4,wrap(s*143,50,976),1219+63*x).y;
    c=C{34,41,51}*(.41f+.005f*grain);
    if(s>82&&s>station-.5f)
     c=packed*(.66f+.28f*sun+.12f*k)+C{49,22,7}*sat(1-abs(s-station)*.145f);
    if(abs(abs(x)-.755f)<.052f&&h>-.01){
     c=C{95,108,124}*(.4f+.67f*abs(n.z)+.27f*k);
#ifdef CONTINUOUS
     float glint=sat((s-82)*.12f)*sat((station-71.f)*.05f);
     c=c+C{114,68,34}*(glint*(.35f+.65f*sat(1-abs(s-station)*.112f)));
#else
     if(shot==3)c=c+C{114,68,34}*(.35f+.65f*sat(1-abs(s-station)*.112f));
#endif
    }else if(h<-.075f&&s<station){
     c=c*(.8f+1.16f*sat((wrap(s,0,.66)-.35f)*15));
     c=mix(c,packed*.8f,sat(grain*.015f-1.28f));
    }
   }else{
    float lip=expf(-sq((abs(x)-1.78f)*2.55f));
    c=packed*(.60f+.23f*lip+.19f*sun+.12f*k);
    if(s<82)c=c*.74f;
   }
   if(s<station&&s>station-156)c=c*(.92f-.49f*exposed);
#ifdef LANDING
   if(shot==3 && s>106 && abs(x)>1.71f){
     float facet=clamp(.66f+.17f*n.z+.53f*sun+.14f*k,.52f,1.45f);
     c=c*facet+snow*(.33f*m.emit);
     c=c+C{195,96,28}*(bounce(p,n)*.84f);
     c=c*nearShadow(p);
   }
#endif
  }
 }else if(m.coachId>=0){
  int j=m.coachId;
  auto f=vehicles[j];
  float y=(p-f.o).dot(f.d),x=(p-f.o).dot(f.r);
  if(h>3.665){
   c=sample(0,330+13*y,575+13*x-3.8*y,0,0,1144,1373);
   c=mix(c,C{71,86,105},.34f)*(.43f+.62f*sat(n.z)+.11f*sin(y*7));
  }else if(abs(x)>1.4&&h>1.16f&&abs(y)<8.9){
#ifdef EXPRESS
   // Intersect the ray with a single reference plane. Raised detail
   // cannot displace a second image of the window across its own frame.
   float d=view.dot(f.r);
   float offset=(copysignf(1.47f,x)-x)/(copysignf(max(.055f,abs(d)),d));
   float yy=y+offset*view.dot(f.d),zz=h+offset*view.z;
   C flank=coachSide(yy,zz,j,lit(p+view*offset));
   return mix(flank,haze,sat(((eye-p).norm()-41)*.00165f));
#else
   float u=(y+8.92f)/17.84f;
   float v=(h-1.16f)/2.51f;
   float tx=318+237*u;
   float ty=709-92*u-v*(107-22*u);
   C side=at(0,tx,ty);
   int cell=int(10*u);
   float curtains=.86f+.18f*cosf(5.31f*j+1.71f*cell);
   c=side*(.96f+.24f*curtains);
   if(side.x>side.z*1.74f){
    c=c*(1.28f*curtains);
    c.x*=1.08;
   }
#endif
  }else if(h>1.1)c=c*.50f;
 }else if(id<engineEnd){
  float x=(p-loco.o).dot(loco.r),y=(p-loco.o).dot(loco.d);
  if(id>=ploughStart){
   float q=abs((p-track(station)).dot(road(station).r))/1.72f;
   c=at(2,782-248*q,1007-144*h+20*q);
   if(h<.21)c=mix(c,C{119,133,148},sat(.84f-3*h));
   if(m.shine>.45)c=C{145,141,137};
  }else if(y<-1.5&&h>1.51){
   if(y<-4.29){
    c=at(1,198+(y+7.78f)*41,667-(h-1.56f)*59);
    if(h>3.17)c=c*.48f;
   }else{
    c=at(1,348+(y+4.29f)*25,610-(h-1.53f)*50);
    if(m.emit>.9)c=at(1,392+10*(y+2.8f),541-38*(h-3.25f))*1.4f+C{76,33,4};
    if(h>3.92)c=sample(1,y*47,15*x,335,457,38,21);
    if(abs(n.dot(loco.d))>.9)c=c*.68f;
   }
  }else if(y>7.32&&h>1.38&&sq(x)+sq(h-2.54)<1.46){
   c=at(2,746+x*153,597-(h-2.54f)*158);
   if(sq(x)+sq(h-2.54)<.20)c=C{68,48,34};
   if(m.emit>.93)c=C{480,369,214};
  }else if(h>1.49&&h<3.69&&y>=-1.6&&y<7.4){
   float u=(y+1.6f)/8.95f;
   float v=(h-1.49f)/2.20f;
   c=at(1,448+460*u,575+2*u-v*(94+51*u));
   if(m.emit>.2)c=c*1.18f;
   if(abs(x)>1.146f)c=c*.52f+steel*.27f;
  }else if(h>=3.69){
   c=at(1,882+x*53,425-(h-3.69f)*49);
   if(h<4.19&&y<4)c=c*.8f+C{24,26,25};
  }else if(h<1.5){
   float q=sample(1,y*95,85*h,470,603,263,106).y;
   c=c*(.6f+.007f*q);
   if(m.shine>.53)c=c*.84f+C{16,11,6};
   if(m.emit>.9f||m.shine>.68f)c=c*1.3f+C{35,31,25};
   if(m.emit>.2f&&m.shine<.52f)c=c*1.32f+C{21,21,18};
  }
 }
 c=c+snow*(shine*.45f)+C{154,75,20}*warm;
 return mix(c,haze,sat(((eye-p).norm()-41)*.00165f));
}
