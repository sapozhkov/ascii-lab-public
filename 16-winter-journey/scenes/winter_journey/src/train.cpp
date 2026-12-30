#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
using namespace std;
struct V {
 float x,y,z;
 V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 V operator*(float k)const{return{x*k,y*k,z*k};}
 float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 float norm()const{return sqrt(dot(*this));}
 V unit()const{return *this*(1/max(.00001f,norm()));}
 V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
using C=V;
const V up{0,0,1},X{1,0,0},Y{0,1,0},moon=V{1,.274,.224}.unit();
constexpr float pi=3.14159265;
V eye,front,rightward;
float F,horizon;
int shot;
constexpr int W=640,L=768, N=W*L, SW=2048, SH=3072;
#include "texture.h"
const C steel{41,54,71},coal{15,21,32}, snow{164,207,242},red{185,29,32},gold{250,156,54},glass{455,253,94};
struct Mat {C c; float shine=0,emit=0; int coachId=-1;};
const Mat brass{gold,.6,.25},rim{{172,201,233},.7,.16},warm{glass,.3,1},dark{coal,.35},paint{red,.4,.28};
struct Tri { V a,b,c; Mat mat; };
vector<Tri> tris,base;
V lamp,heading; vector<V> windows, outward;
float station,seconds;
constexpr float start=-30.58f;
mt19937 gen;
float randf(float a=0,float b=1){return a+(b-a)*generate_canonical<float,24>(gen);}
void tri(V a,V b,V c,Mat m){tris.push_back({a,b,c,m});}
void quad(V a,V b,V c,V d,Mat m){tri(a,b,c,m);tri(c,d,a,m);}
void tube(V a,V b,float r,float r2,Mat m,int sides=14,bool cap=true){
 V dir=(b-a).unit(),u=dir.cross(abs(dir.z)>.95?X:up).unit(),v=dir.cross(u),p=u;
 for(int i=1;i<=sides;i++){
  float k=i*(2*pi/sides);
  V q=u*cos(k)+v*sin(k);
  quad(a+p*r,a+q*r,b+q*r2,b+p*r2,m);
  if(cap){tri(a,a+p*r,a+q*r,m);tri(b,b+q*r2,b+p*r2,m);}
  p=q;
 }
}
struct Frame{
 V o,r,d;
 V operator()(float x,float y,float z)const{return o+r*x+d*y+up*z;}
 void box(float x,float y,float z,float w,float len,float h,Mat m)const{
  V a=(*this)(x-w/2,y-len/2,z),b=a+r*w,c=b+d*len,e=a+d*len,f=up*h;
  quad(a,b,c,e,m);quad(a+f,b+f,c+f,e+f,m);
  quad(a,b,b+f,a+f,m);quad(b,c,c+f,b+f,m);quad(c,e,e+f,c+f,m);quad(e,a,a+f,e+f,m);
 }
};
constexpr float R=210,A=26,B=65;
V curve(float s){
 float a=(s-A)/R;
 return {-R*cos(a),-R*sin(a),0};
}
V track(float s){
 if(s<25)return curve(25)*2-curve(50-s)-(curve(B)*2-curve(2*B-120))+V{0,90,0};
 V apex=curve(B),end=apex*2-curve(2*B-120);
 return (s<B?curve(s):apex*2-curve(2*B-s))-end+V{0,90,0};
}
Frame road(float s){
 float a=(s<25?50-s-A:min(s,2*B-s)-A)/R;
 return {track(s),{cos(a),sin(a),0},{sin(a),-cos(a),0}};
}
Frame vehicle(float s,float wheelbase){
 float w=R*asin(.5f*wheelbase/R);
 V a=track(s-w),b=track(s+w),d=(b-a).unit();
 return {(a+b)*.5f,up.cross(d),d};
}
extern "C" void points(float *data,int n,int kind){
 for(int i=0;i<n;i++,data+=9){
  auto p=kind?vehicle(data[0],data[1]):road(data[0]);
  for(V v:{p.o,p.r,p.d}){*data++=v.x;*data++=v.y;*data++=v.z;}
  data-=9;
 }
}
float along(V);
void wheel(Frame p,float y,float r,float time,bool large){
 // Centre each axle on the line, including lateral play on the curves.
 p=road(along(p(0,y,0))); y=0;
 for(int sign:{-1,1}){
  float x=sign*(large?.93:.79);
  V c=p(x,y,r);
  tube(c-p.r*(sign*.21),c,r,r,dark,16);
  tube(c,c+p.r*(sign*.035),r*.98,r*.98,large?Mat{{129,135,143},.48,.34}:Mat{{80,84,91},.38,.17},16);
  if(!large){
   V a=c+p.r*(sign*.04);
   tube(a,a+p.r*(sign*.08),.12,.12,rim,7);
   continue;
  }
  V a=c+p.r*(sign*.045);
  tube(a,a+p.r*(sign*.02),r*.85,r*.85,dark);
  for(int i=0;i<15;i++){
   float ang=time*20/r+i*2*pi/15;
   V end=(p.d*sin(ang)+up*cos(ang))*(r*.80);
   tube(a+end*.2f,a+end,.049,.042,{{104,109,115},.25,.24},5,false);
  }
  tube(a,a+p.r*(sign*.18),.17,.17,brass,9);
  V pin=a+(p.d*sin(time*20/r+sign*pi/4)+up*cos(time*20/r+sign*pi/4))*.47f;
  tube(a,pin,.094,.115,rim,7);
 }
}
Frame vehicles[7],loco;
int roadEnd,engineEnd,ploughStart;
void coach(Frame p,int index){
 vehicles[index]=p;
 auto start=tris.size();
 p.box(0,0,.85,2.7,18.6,.35,dark);
 p.box(0,0,1.2,2.94,18.6,2.47,{{179,23,34},.19,.44});
 p.box(0,0,2.1,2.97,18.58,1.32,{{125,31,32},.25,.20});
 for(float z:{1.34f,2.03f,3.43f})p.box(0,0,z,2.99,18.59,.059,brass);
 for(float y:{-6.5f,6.5f}){
  road(along(p(0,y,0))).box(0,0,.61,1.47,2.9,.32,dark);
  for(int k:{-1,1})wheel(p,y+k*.94,.455,seconds,false);
 }
 for(int side:{-1,1}){
  for(int j=0;j<10;j++){
   float y=(j-4.5)*1.69;
   float brightness=.82+.26*sin(index*4+j*1.7);
   p.box(side*1.493,y,2.16,.035,1.20,1.20,dark);
   p.box(side*1.517,y,2.25,.035,1.01,1.01,{glass*brightness,0,1});
   p.box(side*1.54,y,2.98,.025,1.04,.054,dark);
   if((j+index)%3==0)p.box(side*1.55,y-.31,2.25,.02,.34,.47,dark);
   windows.push_back(p(side*1.65,y,2.64));outward.push_back(p.r*side);
  }
  p.box(0,side*9.33,1.11,1.44,.2,2.56,{{85,97,113},.3,.25});
  p.box(0,side*9.47,1.21,1.14,.17,2.25,{{130,30,25},.1,.4});
  p.box(0,side*9.57,2.3,.60,.045,.77,warm);
  for(int e:{-1,1})p.box(e*1.31,side*9.31,1.3,.105,.09,2.11,dark);
 }
 for(int j=-7;j<7;j++){
  auto roof=[&](int k,float y){float x=k*.227;return p(x,y,4.13-.174*x*x);};
  quad(roof(j,-9.4),roof(j,9.4),roof(j+1,9.4),roof(j+1,-9.4),
   j==-7||j==6?rim:Mat{{85,114,142},.5});
 }
 for(size_t k=start;k<tris.size();k++){
  auto &face=tris[k];
  face.mat.coachId=index;
 }
 for(float y=-8;y<=8;y+=4)tube(p(0,y,4.10),p(0,y,4.25),.17,.17,dark,8);
}
void engine(Frame p){
 loco=p;
 gen.seed(936);
 for(int j=0;j<240;j++){
  float x=randf(-1.37,1.37),y=randf(-7.65,-4.35);
  float z=3.23+.44*exp(-.76*x*x-.46*(y+5.84)*(y+5.84));
  tube(p(x,y,z-.34),p(x,y,z+randf(-.09,.09)),.21,.13,{{31,36,43},.4},5);
 }
 p.box(0,0,1.04,2.04,15.65,.37,dark);
 p.box(0,-6,3.13,2.93,3.55,.12,paint);
 for(int k:{-1,1}){
  p.box(k*1.49,-6,2.71,.045,3.34,.075,brass);
  p.box(k*1.49,-6,1.75,.045,3.34,.08,brass);
 }
 p.box(0,0,1.41,2.26,15.55,.16,paint);
 // cab, bunker and footplate
 p.box(0,-6.03,1.57,2.98,3.7,1.56,dark);
 p.box(0,-2.93,1.53,2.99,2.78,2.45,paint);
 p.box(0,-2.93,3.98,3.29,3.16,.18,{steel,.6});
 p.box(0,-2.93,4.16,3.31,3.17,.06,rim);
 for(int k:{-1,1}){
  p.box(k*1.06,-1.51,2.82,.652,.12,.93,{glass*.71f,.3,1});
  p.box(k*1.5,-2.8,2.76,.08,1.57,.99,warm);
  windows.push_back(p(k*1.63,-2.8,3.15));outward.push_back(p.r*k);
  for(float y:{-.6f,1.55f,3.7f})if(k==1)wheel(p,y,1.01,seconds,true);
  float a=20*seconds/1.01+k*pi/4;
  V shift=(p.d*sin(a)+up*cos(a))*.47;
  for(float y:{-.6f,1.55f,3.7f}){
   V pin=p(k*1.27,y,1)+shift;
   tube(pin,pin+p.r*(k*.14),.13,.13,brass);
  }
  tube(p(k*1.28,-.6,1)+shift,p(k*1.28,3.7,1)+shift,.113,.113,{{224,217,202},.55,.93},6);
  tube(p(k*1.15,5.07,1.02),p(k*1.15,6.69,1.02),.39,.39,{steel,.45},20);
  for(float dy:{5.11f,5.27f,6.48f})tube(p(k*1.15,dy,1.02),p(k*1.15,dy+.044,1.02),.417,.417,rim,20);
  V pin=p(k*1.39,1.55,1)+shift;
  tube(pin,p(k*1.39,5.12+shift.dot(p.d),1.02),.071,.079,rim,8);
  for(float z:{1.71f,1.86f,2.86f}){
   tube(p(k*1.18,-1.6,z),p(k*1.18,6.7,z),.036,.036,{steel,.53},7);
   for(float y=-1.1;y<6.7;y+=.86)tube(p(k*1.18,y,z),p(k*1.18,y+.059,z),.052,.052,rim,6);
  }
  p.box(k*1.51,-2.86,2.66,.08,.073,1.16,dark);
  p.box(k*1.51,-2.83,3.01,.09,1.75,.063,dark);
 }
 for(float y:{-6.8f,-4.9f,-2.7f,5.46f,6.86f})wheel(p,y,.53,seconds,false);
 auto disk=[&](float y,float len,float r,Mat m){tube(p(0,y,2.54),p(0,y+len,2.54),r,r,m,36);};
 disk(-1.6,8.76,1.093,{{21,42,51},.58});
 for(float y:{-.4f,1.27f,3.08f,4.68f,6.93f})disk(y,.09,1.134,brass);
 disk(5.04,2.29,1.15,dark);
 disk(7.34,.10,1.181,rim); disk(7.45,.05,1.07,dark);
 disk(7.515,.05,.977,{{340,186,44},.5,.58});disk(7.58,.10,.844,{{14,23,32},.3});
 for(int j=0;j<16;j++){
  float a=j*pi/8; V c=p(cos(a)*1.005,7.53,2.54+sin(a)*1.005);
  tube(c,c+p.d*.1,.043,.042,rim,6);
 }
 for(int k:{-1,1}){
  tube(p(k*1.24,6.2,1.62),p(k*1.24,6.2,2.88),.035,.035,brass,6);
  tube(p(k*1.24,6.2,2.88),p(k*1.24,-1.4,2.88),.046,.046,brass,6);
  tube(p(k*1.01,7.84,1.21),p(k*1.01,8.10,1.21),.219,.219,dark);
  tube(p(k*1.01,8.11,1.21),p(k*1.01,8.16,1.21),.147,.13,rim);
 }
 for(float y:{.2f,2.65f}){
  tube(p(0,y,3.49),p(0,y,4.08),.47,.37,{steel,.5});
  tube(p(0,y,4.07),p(0,y,4.21),.38,.17,brass);
 }
 tube(p(0,5.95,3.49),p(0,5.95,3.95),.58,.33,dark);
 tube(p(0,5.95,3.93),p(0,5.95,4.78),.32,.47,dark);
 tube(p(0,5.95,4.72),p(0,5.95,4.83),.53,.53,brass);
 tube(p(0,5.95,4.83),p(0,5.95,4.96),.54,.54,dark);
 disk(7.69,.24,.413,brass);disk(7.94,.08,.273,{{1170,730,264},0,1});
 lamp=p(0,8.07,2.54);heading=p.d;
 p.box(0,7.81,.99,3.06,.35,.5,paint);
 ploughStart=tris.size();
 // V plough, station of release passes through both outer edges
 auto q=road(station);
 for(int k:{-1,1}){
  V a=q(0,.982,.065),b=q(1.7*k,0,.065),c=q(1.7*k,-.14,1.22),d=q(0,.79,1.52);
  quad(a,b,c,d,{{k<0?255.f:129.f,23,24},.23,.60});
  tube(d,c,.054,.055,rim,6);
  for(float u:{.3f,.66f})tube(a+(b-a)*u,d+(c-d)*u,.035,.045,paint,6);
 }
 tube(q(0,.99,.054),q(0,.8,1.52),.094,.096,{{324,148,36},.25,.7},8);
}
void landscape(){
 gen.seed(531);
 for(float s=-117;s<183;s+=1){
  auto p=road(s),q=road(s+1);
  float width=s<82?2.12:min(6.3f,2.1f+(s-82)*.4f);
  for(int k:{-1,1}){
   if(s<82){
    quad(p(k*1.03,0,-.112),q(k*1.03,0,-.112),q(k*2.01,0,-.035),p(k*2.01,0,-.035),{snow*.84f});
    tube(p(k*.755,0,.048),q(k*.755,0,.048),.031,.031,rim,5,false);
   }
   quad(p(0,0,-.2),q(0,0,-.2),q(k*width,0,-.2),p(k*width,0,-.2),{s<82?steel:snow*.55f});
   if(s<82){
    float line=2.2*k;
    quad(p(line,0,-.26),q(line,0,-.26),q(line,0,-1.57),p(line,0,-1.57),{{118,143,162}});
    tube(p(line,0,-.2),q(line,0,-.2),.16,.16,{snow},6,false);
   }else{
    quad(p(k*width,0,-.2),q(k*width,0,-.2),q(k*25,0,-15),p(k*25,0,-15),{snow*.69f});
   }
   if(s<82){
    tube(p(k*1.98,0,.00),q(k*1.98,0,.00),.064,.064,{snow},6,false);
    p.box(k*2.02,0,-.26,.14,.23,.34,{snow});
   }
   V a=p(.755*k,0,-.055),b=q(.755*k,0,-.055);
   tube(a,b,.061,.061,dark,6,false);
   tube(a+up*.056,b+up*.056,.036,.036,rim,5,false);
  }
  p.box(0,.51,-.185,2.36,.27,.065,{coal});
 }
 for(float s=-128;s<81;s+=21){
  auto p=road(s);
  p.box(0,0,-45,4.52,3.23,44,{{107,139,155}});
  for(int k:{-1,1}){
   p.box(k*2.36,0,-35,.24,1.70,34.6,{{155,188,211}});
   p.box(k*2.43,0,-2.3,.28,2.51,.23,{snow});
   p.box(k*2.34,0,-.78,.23,1.81,.78,{snow});
   p.box(k*2.48,0,-1.53,.15,1.43,.42,{{185,214,229}});
  }
  p.box(0,0,-3.2,4.64,3.38,.65,{{115,139,154}});
  for(int k:{-1,1})for(int j=0;j<24;j++){
   auto arch=[&](int i,int layer){
    float a=i*pi/24;
    return road(s+10.5+(9-layer*.68)*cos(a))(k*(2.16+.076*layer),0,-11+(9-layer*.68)*sin(a));
   };
   V a=arch(j,0),b=arch(j+1,0);
   quad(a,b,V{b.x,b.y,-1},V{a.x,a.y,-1},{{122,151,172}});
   quad(a,b,arch(j+1,1),arch(j,1),{C{94,209,255}*randf(.82,1.12),.54,.74});
   V u=arch(j,1),v=arch(j+1,1);
   for(int l=0;l<4;l++){
    V tip=u+(v-u)*randf()+V{.08f*k,0,0};
    tube(tip,tip-up*randf(.09,1.36),randf(.02,.1),.008,{{112,196,252},.62,.26},4,false);
   }
   auto inside=[&](int i){
    float t=i*pi/24;
    return road(s+10.5+8.32*cos(t))(0,0,-11+8.32*sin(t));
   };
   quad(u,v,inside(j+1),inside(j),{{10,16,25}});
   if(j==0||j==23){
    V x=j? v:u,w=inside(j?j+1:j);
    quad(x,w,w-up*14,x-up*14,{{13,24,35}});
   }
  }
 }
 base=tris;
}
#ifdef CONTACT
#include "impact.h"
float depth(float s){return layer(s,0);}
#else
float depth(float s){
 // A deep drift interrupted by a wind-scoured patch.
 float envelope=max(0.f,min(.70f,min((s-86)*.033f,(125-s)*.035f)));
 float gap=(s-109.f)/3.9f;
 return envelope*(1-.54f*expf(-gap*gap));
}
#endif
constexpr int bins=68;
float banks[400][bins];
#ifdef LANDING
#include "shore.h"
#endif
void ground(){
 for(int i=0;i<400;i++)for(int k=0;k<bins;k++)banks[i][k]=0;
}
#ifdef BLANKET
extern float surfaceZ[400][bins];
#endif
void drift(){
 auto bed=[](int i,int j){
  float s=61+i*.32f,x=(j-34)*.18;
#ifdef CONTACT
  float h=layer(s,x)*min(1.f,max(0.f,1.84f-abs(x)*.26f));
#else
  float h=depth(s)*min(1.f,max(0.f,1.84f-abs(x)*.26f));
  h*=1+clamp(x/1.7f,-1.f,1.f)*(.82f+.10f*sinf(.48f*s)+.06f*cosf(1.24f*s));
#endif
#ifdef SURGE
  h+=crest(s,x)*clamp(1-(abs(x)-1.62f)*.72f,0.f,1.f)*clamp((s-station+1.8f)*.44f+.22f*max(0.f,abs(x)-2.f),.08f,1.f);
#endif
  float tip=station+.982f-.57735f*abs(x);
  if(abs(x)<1.71 && s<tip)h=0;
  else h+=.012f+.07f*min(1.f,max(0.f,(abs(x)-1.66f)*3));
#ifdef LANDING
  if(abs(x)>1.71f && s>106){
    float edge=verge(s,x)+.09f;
    float retained=crest(s,x)*clamp(1-(abs(x)-1.62f)*.72f,0.f,1.f);
    h=edge+retained*clamp((s-station+1.8f)*.44f+.22f*max(0.f,abs(x)-2.f),0.f,1.f);
  }
  h+=clamp(dent[i][j],-.21f,.21f);
#endif
#ifdef LANDING
  h+=.36f*tanhf(banks[i][j]/.36f);
#else
  h+=banks[i][j];
#endif
  float k=min(6.3f,2.1f+(s-82)*.4f);
  return road(s)(x,0,h-.09-max(0.f,abs(x)-k)*.78);
 };
 V prev[bins];
 for(int i=66;i<348;i++){
  V left,old;
  for(int j=0;j<bins;j++){
   V a=bed(i,j);
#ifdef BLANKET
   surfaceZ[i][j]=a.z;
#endif
   if(i>66&&j){
    float cover=min(1.f,banks[i][j]*11);
    // The lip exposed by the plough and the fresh open-grain deposit
    // scatter skylight. Old snow on the downslope stays in shade.
    float side=abs(j-34);
    float s=61+i*.32f;
    bool cut=s<station && depth(s)>.02f;
    float lip=cut&&side>=9&&side<=12?min(1.f,depth(s)*4):0;
    float fresh=max(cover,lip);
#ifdef LANDING
    fresh=max(fresh,freshSnow[i][j]);
#endif
    C ice=snow*(abs(j-34)<10&&61+i*.32f<station?.44f:.97f);
    float slope=clamp((side-14.f)/9.f,0.f,1.f);
    ice=ice*(1-.40f*slope+.12f*fresh);
    quad(old,prev[j],a,left,{ice,.24f*fresh,.27f*fresh});
   }
   old=prev[j];left=prev[j]=a;
  }
 }
}
float shadow[SW*SH],zbuf[N];
int face[N];
float shiftX;
#ifdef CONTINUOUS
#include "bridge.h"
#endif
void camera(float t){
 shiftX=0;
#ifdef CONTINUOUS
 shot=t<122.f/24?1:3;
#else
 shot=t<122.f/24?1:t<12?2:3;
#endif
 if(shot==1){
  auto p=road(-23);
  front=p.r*sin(.53)+p.d*cos(.53);
  eye=p.o-front*102+up*19.91;
  F=2250.f/1145; horizon=183.f/1145;
#ifdef CONTINUOUS
 }else{
  setTrackingView(station);
#else
 }else if(shot==2){
  float a=(station-20.25f)/69.17f;
  auto p=road(station-8.8f+3.6f*a);
  float angle=1.165f-.685f*a*a;
  front=p.r*sin(angle)-p.d*cos(angle);
  eye=p.o-front*(33.f-4*a)+up*(1.26f+.45f*a);
  F=1.53f;horizon=.581f;
 }else{
  auto p=road(115);
  front=p.r*sin(.227f)-p.d*cos(.227f);
  eye=p.o-front*22-front.cross(up)*1.13+up*1.48;
  F=2.67;horizon=815.f/1145;
  // Wide film gate. Follow the approaching head until it meets the snow bank.
  float follow=114.f-3.f*log1pf(expf((114.f-station)/3.f));
  V lead=track(follow)-eye;
  shiftX=(.114f-F*lead.dot(front.cross(up))/lead.dot(front))*W;
#endif
 }
 rightward=front.cross(up);
}
V screen(V p){
 V d=p-eye;
 float z=d.dot(front),k=F*W/max(z,.00001f);
 return {W*.5f+shiftX+d.dot(rightward)*k,W*horizon-d.z*k,z};
}
extern "C" void project(float* xyz,int n){
 for(int i=0;i<n;i++,xyz+=3){
  V p=screen({xyz[0],xyz[1],xyz[2]});
  xyz[0]=p.x;xyz[1]=p.y;xyz[2]=p.z;
 }
}
constexpr int cone=384;
float lampmap[cone*cone];
V lampproj(V p){
 V d=p-lamp;
 float z=d.dot(heading),f=cone/max(z,.0001f);
 return {cone*.5f+f*d.dot(up.cross(heading)),cone*.5f+f*(d.z+z*.086f),z};
}
V shproj(V p){return {SW*.35f+(p.x-p.z/.224f)*9,(p.y-p.z*.274f/.224f-13)*8,-p.z};}
template<bool sh,bool spot=false>void triangle(int i,const Tri &t){
 auto proj=spot?lampproj:(sh?shproj:screen);
 V a=proj(t.a),b=proj(t.b),c=proj(t.c);
 int w=spot?cone:(sh?SW:W),h=spot?cone:(sh?SH:L);
 if(!sh&&min({a.z,b.z,c.z})<(spot?.1:1))return;
 int x0=max(0,(int)ceil(min({a.x,b.x,c.x}))),x1=min(w-1,(int)max({a.x,b.x,c.x}));
 int y0=max(0,(int)ceil(min({a.y,b.y,c.y}))),y1=min(h-1,(int)max({a.y,b.y,c.y}));
 if(x1<x0||y1<y0)return;
 if(!sh){a.z=1/a.z;b.z=1/b.z;c.z=1/c.z;}
 V u=b-a,v=c-a;float det=u.x*v.y-u.y*v.x;
 if(abs(det)<.0001)return;
 float rx=v.y/det,ry=-v.x/det,sx=-u.y/det,sy=u.x/det;
 for(int y=y0;y<=y1;y++){
  float r=(x0-a.x)*rx+(y-a.y)*ry,s=(x0-a.x)*sx+(y-a.y)*sy;
  for(int x=x0;x<=x1;x++,r+=rx,s+=sx){
   if(r<-.0001f||s<-.0001f||s+r>1.0001f)continue;
   float z=a.z+r*u.z+s*v.z;
   int j=y*w+x;
   if(spot)lampmap[j]=max(lampmap[j],z);
   else if(sh)shadow[j]=min(shadow[j],z);
   else if(z>zbuf[j]){zbuf[j]=z;face[j]=i;}
  }
 }
}
// Clip crossing faces instead of discarding the complete side of a coach.
template<bool sh,bool spot=false>void raster(int i){
 const Tri &t=tris[i];
 if constexpr(sh||spot){triangle<sh,spot>(i,t);return;}
 float d[3]={(t.a-eye).dot(front),(t.b-eye).dot(front),(t.c-eye).dot(front)};
 if(min({d[0],d[1],d[2]})>=1.05f){triangle<false>(i,t);return;}
 if(max({d[0],d[1],d[2]})<1.05f)return;
 V pts[3]={t.a,t.b,t.c},poly[5]; int n=0;
 for(int j=0;j<3;j++){
  int k=(j+1)%3;
  if(d[j]>=1.05f)poly[n++]=pts[j];
  if((d[j]>=1.05f)!=(d[k]>=1.05f))poly[n++]=pts[j]+(pts[k]-pts[j])*((1.05f-d[j])/(d[k]-d[j]));
 }
 for(int j=2;j<n;j++)triangle<false>(i,{poly[0],poly[j-1],poly[j],t.mat});
}
float lit(V p){
 V q=shproj(p);int x=q.x,y=q.y;
 if(x<0||x>=SW-1||y<0||y>=SH-1)return 1;
 int i=y*SW+x;
 float s=q.z-.13;
 return .25f*((shadow[i]>s)+(shadow[i+1]>s)+(shadow[i+SW]>s)+(shadow[i+SW+1]>s));
}
float beam(V p){
 V v=p-lamp; float s=heading.dot(v);
 if(s<=0||s>83)return 0;
 V vis=lampproj(p);
 if(vis.x<0||vis.y<0||vis.x>=cone||vis.y>=cone)return 0;
 int a=int(vis.x),b=int(vis.y);
 float flux=0;
 for(int j=b-1;j<=b+1;j++)for(int i=a-1;i<=a+1;i++){
  if(j<0||j>=cone||i<0||i>=cone)continue;
  float bias=.25f+.0028f*s*s;
  if(lampmap[j*cone+i]*(s-bias)<=1)flux+=1.f/9;
 }
 float w=.62+.122*s;
 V dv=v-heading*s+up*(.107*s);
 float r=dv.dot(dv)/(w*w);
 return r>5?0:flux*expf(-r)/(1+.00048*s*s);
}
#ifdef LANDING
#include "snowlight.h"
#endif
#ifdef BLANKET
#include "blanket.h"
#endif
#include "light.h"
struct Puff{V pos;float radius,opacity,kind;};
vector<Puff> clouds;
#ifdef PACKED
#include "packed.h"
#endif
void flurry(float* data,int n){
 ground(); clouds.clear();
#ifdef LANDING
 fill_n(&dent[0][0],400*bins,0.f);fill_n(&freshSnow[0][0],400*bins,0.f);
 occluders.clear();
#endif
 for(int i=0;i<n;i++,data+=7){
  auto f=road(data[0]);
  V p=f(data[2],data[1],data[3]);
#ifdef PACKED
#ifdef LANDING
  if(data[6]==-2){impression(data[0],data[2],data[4],data[5],data[3]);continue;}
  if(data[6]>=8 && data[4]>.048f)occluders.push_back({p,data[4]});
  if(data[6]==-4){clouds.push_back({p,data[4],data[5],6});continue;}
  if(data[6]==-3){clouds.push_back({p,data[4],data[5],8});continue;}
#endif
  if(data[6]>=8){chunk(p,f,data[4],data[5],int(data[6])-8);continue;}
#endif
  if(data[5]<0){
   int u=round((data[0]+data[1]-61)/.32),v=round(data[2]/.18)+34;
   if(u<1||u>=398||v<1||v>=bins-1)continue;
   for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++)
    banks[u+j][v+k]+=data[4]*(j==0?2:1)*(k==0?2:1)/(.32f*.18f*185*16);
  }else clouds.push_back({p,data[4],data[5],data[6]});
 }
}
void smoke(){
 gen.seed(770);
 for(int i=0;i<int((seconds+5)*85);i++){
  float birth=i/85.f-5,age=seconds-birth;
  float dx=randf(-.6,.6),dz=randf(.60,2.1),dy=randf(-.48,.48),radius=randf(.27,.58);
  if(age>4.45)continue;
  auto p=vehicle(start+20*birth-8.1,11);
  V pos=p(0,5.95,4.96)+V{dx*.42f,dy*.4f,0};
  V vel=p.d*20+up*(dz*11.7f)+p.r*(dx*3);
  V wind{1.6,.5,0};
  float buoy=1.5;
  vel=vel+V{.55f*sinf(birth*8),.41f*cosf(birth*9),2.3f*sinf(birth*5)};
  float stroke=.5f+.5f*cos(birth*4*20/1.01);
  vel=vel+up*(stroke*1.8f);
  radius*=.87f+.38f*stroke;
  for(float t=0;t<age;t+=.045){
   float dt=min(age-t,.045f);
   float dr=(vel-wind).norm()*.093*dt;
   float ratio=radius/(radius+dr);
   float retained=ratio*ratio*ratio;
   vel=wind+(vel-wind)*retained+up*(buoy*dt);
   pos=pos+vel*dt;
   radius+=dr;
   buoy*=retained;
  }
  clouds.push_back({pos,radius*(1+.35f*age),.76f*expf(-age*.79f),2});
 }
}
#ifdef SURGE
#include "mist.h"
#endif
void particles(C *out){
#ifdef SURGE
 clearMist();
#endif
 sort(clouds.begin(),clouds.end(),[](Puff a,Puff b){return a.pos.dot(front)>b.pos.dot(front);});
 for(auto b:clouds){
  V a=screen(b.pos);
  if(a.z<2)continue;
  float r=max(.61f,b.radius*W*F/a.z);
  if(a.x<-r||a.x>W+r||a.y<-r||a.y>L+r)continue;
  float light=lit(b.pos);
#ifdef SURGE
#ifdef PACKED
  // Extra diffuse interreflection inside a thick aggregate.
#ifdef BLANKET
  if(b.kind==8){mist(b,a,r,light);continue;}
#else
  if(b.kind==8){mist(b,a,r,light+.86f);continue;}
#endif
#endif
  if(b.kind==7)continue;
  if(b.kind==6){mist(b,a,r,light);continue;}
#endif
#ifdef BLANKET
  C grainColour{};float gap=0;
  if(b.kind>=3) {
     float surf=along(b.pos);
     auto ff=road(surf);
     float cross=(b.pos-ff.o).dot(ff.r);
     gap=b.pos.z-heightAt(surf,cross);
     grainColour=snowBase(surf,cross,b.pos.z);
  }
#endif
  float amber=0;
  for(auto &w:windows){
   V delta=b.pos-w;
   if(delta.dot(delta)<19&&delta.dot(outward[&w-windows.data()])>0)amber+=.29f/(1+delta.dot(delta));
  }
  C col=(b.kind==2?C{148,185,220}:C{204,241,270})*(.66+.41*light)+C{235,107,24}*(beam(b.pos)+amber);
  if(b.kind==1)col=col*(shot==1?.50f:.84f);
  if(b.kind==2)col=C{73,86,103}*(.68f+.44f*light);
  if(b.kind==0)col=col*.73f;
  if(b.kind==1&&b.radius>.19f)col=col*.67f;
  for(int y=max(0,int(a.y-r));y<=min(L-1,int(a.y+r));y++)
   for(int x=max(0,int(a.x-r));x<=min(W-1,int(a.x+r));x++){
    int i=y*W+x;
    if(zbuf[i]*(a.z-b.radius)>1)continue;
    float u=(x-a.x)/r,v=(y-a.y)/r,q=1-u*u-v*v;
    if(q<0)continue;
    float grain=1.f+.31f*sinf(u*8+v*13+b.pos.y)+.23f*cosf(u*16-v*6+b.pos.x);
    float f=min(1.f,b.opacity*q*q*grain);
#ifdef CONTACT
    if(b.kind>=3){
     if(zbuf[i]*(a.z-b.radius*sqrtf(q))>1)continue;
     float distance=(b.pos-lamp).norm();
     float under=clamp((b.pos.z+.08f)*.95f,.16f,1.f);
     float fall=1/(1+.34f*distance*distance);
     float spark=b.kind==4?1.27f:1.f;
     float t1=u*cosf(45*b.pos.x)+v*sinf(45*b.pos.x);
     float rough=.88f+.16f*grain+.095f*sinf(18*t1+2*b.pos.y);
     float slope=.87f-.27f*v-.13f*u+.12f*q;
     float edge=clamp(q-.17f+.08f*sinf(t1*14+3*b.pos.y)+.09f*cosf(v*17-11*u+b.pos.x),0.f,1.f);
     float alpha=b.kind==5?f:min(1.f,b.opacity*edge*rough);
     C ice=C{112,143,180}*((.48f+.24f*under+.18f*light)*slope*spark*rough);
     ice=ice+C{181,90,29}*(fall*(.38f+under*.68f)+.27f*beam(b.pos)+amber);
#ifdef BLANKET
     C body=grainColour*((.79f+.22f*light)*slope*rough);
     body=body+C{166,87,30}*(fall*(.38f+under*.68f)+.27f*beam(b.pos)+amber);
     ice=mix(body,ice,sat(gap/1.12f));
#endif
     out[i]=mix(out[i],ice,alpha);
     continue;
    }
#endif
    if(b.kind==0)f*=.68f/(1+.24f*max(0.f,b.pos.z-1));
    if(b.kind==2||b.kind==0){
     C tex=sample(1,500+215*u+65*b.pos.x,235+102*v+27*b.pos.z,135,165,705,120);
     float fog=.42f+tex.y*.010f;
     f=std::clamp(f*fog,0.f,1.f);
     out[i]=out[i]*(1-f)+col*(f*(1-.34f*v-.14f*u)*fog);continue;
    }
    out[i]=out[i]*(1-f)+col*(f*(1-.21f*v-.14f*u));
   }
 }
}
extern "C" void render(float t,float *data,int n,C *out){
 seconds=t;station=start+t*20;camera(t*2);
 if(base.empty())landscape();
 tris.clear();if(shot!=1)tris=base;windows.clear();outward.clear();
 flurry(data,n);if(shot!=1)drift();roadEnd=tris.size();
 auto p=vehicle(station-8.1,11);
 engine(p);engineEnd=tris.size();
 for(int i=0;i<7;i++){
  auto q=vehicle(station-26.25-19.62*i,13);
  tube(p(0,i?-9.3:-7.75,1.04),q(0,9.33,1.04),.143,.143,dark,8);
  coach(q,i);p=q;
 }
 fill_n(lampmap,cone*cone,0.f);
 fill_n(shadow,SW*SH,1e6f); fill_n(zbuf,N,0.f);
 for(int j=0;j<tris.size();j++){raster<true>(j);raster<false>(j);raster<false,true>(j);}
#ifdef LANDING
 if(shot==3)castSnow();
#endif
 for(int y=0;y<L;y++)for(int x=0;x<W;x++){
  int i=y*W+x;
  if(zbuf[i]==0){
   out[i]=background(x,y);continue;
  }
  float d=1/zbuf[i];
  V p=eye+front*d+rightward*((x-W*.5f-shiftX)*d/(W*F))+up*((horizon*W-y)*d/(W*F));
  auto &f=tris[face[i]];
  out[i]=shade(p,(f.b-f.a).cross(f.c-f.a).unit(),f.mat,face[i]);
 }
 smoke();
 // A thin snowfall, advected in the same local air as the small grains.
 gen.seed(2244);
 for(int j=0;j<26000;j++){
  float y=randf(19,332)+seconds*.5f;
  float x=randf(-116,54)+1.6f*seconds;
  float z=randf(-28,43)-seconds*randf(.55,1.15);
  float r=randf(.009,.024);
  V a=screen({x,y,z});
  if(a.z>7&&a.x>0&&a.x<W&&a.y>0&&a.y<L)
   clouds.push_back({{x,y,z},r,1.2f,1});
 }
 particles(out);
 V glow=screen(lamp);
 if(heading.dot(eye-lamp)>1.8f&&glow.z>4&&glow.x>-80&&glow.x<W+80){
  float r=W*F*.395/glow.z;
  for(int y=0;y<L;y++)for(int x=0;x<W;x++){
#ifdef PACKED
   if(zbuf[y*W+x]*(glow.z-.55f)>1)continue;
#endif
   float d=hypot(x-glow.x,y-glow.y)/r;
   out[y*W+x]=out[y*W+x]+C{240,139,53}*(exp(-d*1.25)+.12*exp(-d*.40));
  }
 }
#ifdef SURGE
 if(shot==3) scatter(out);
#endif
}
extern "C" int steam_data(float *out,int capacity){
 int count=0;
 for(auto &b:clouds)if(b.kind==2&&count<capacity){
  *out++=b.pos.x;*out++=b.pos.y;*out++=b.pos.z;
  *out++=b.radius;*out++=b.opacity;count++;
 }
 return count;
}
