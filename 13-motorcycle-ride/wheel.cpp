#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct V {
 float x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(float s)const{return {x*s,y*s,z*s};}
 float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 V unit()const{return *this*(1/sqrtf(dot(*this)+1e-14f));}
 V pitch(float a)const{return {x,y*cosf(a)+z*sinf(a),z*cosf(a)-y*sinf(a)};}
 V yaw(float a)const{return {x*cosf(a)+z*sinf(a),y,z*cosf(a)-x*sinf(a)};}
 V roll(float a)const{return {x*cosf(a)+y*sinf(a),y*cosf(a)-x*sinf(a),z};}
};
float sat(float a){return clamp(a,0.f,1.f);}
float sm(float x){x=sat(x);return x*x*(3-2*x);}
float sq(float x){return x*x;}
float peak(float x){return 1/(1+x*x);}
V mix(V a,V b,float s){return a+(b-a)*sat(s);}
V ink(float r,float g,float b){return {r,g,b};}
const int W=432,H=768,F=652;
constexpr float tilt=.603,pan=.258;
V refEye{.024,1.54,-.36};
V ray(float x,float y){return V{(x-270)/F,(480-y)/F,1}.pitch(-tilt).yaw(pan);}
struct State{
 float time,dist,body,pitch,bar,torso,head,hp,roll,headroll,steer,slide,fore,shake,aim,bend,flutter;
};
State s;
V eye;float look,zoom;
float grain(int x,int z){
 unsigned v=(unsigned)x*0x8da6b343u+(unsigned)z*0xd8163841u;
 v=(v^(v>>16))*0x45d9f3bu;v=(v^(v>>16))*0x45d9f3bu;
 return (v^(v>>16))*(1.f/4294967296.f);
}
float noise(float x,float z){
 int a=floorf(x),b=floorf(z);float t=sm(x-a),u=sm(z-b);
 return ((1-t)*grain(a,b)+t*grain(a+1,b))*(1-u)+((1-t)*grain(a,b+1)+t*grain(a+1,b+1))*u;
}
V light(V c,float a){return {c.x*a,c.y*(.18f+.82f*a),c.z*(.42f+.58f*a)};}
V cliff(float z,float y){
 float q=z*.365f+.15f*sinf(1.2f*y+.3f*z)+.1f*y;
 float h=.75f*noise(q*.65f,y*.13f)+.39f*noise(1.9f*q,y*.5f)+.16f*noise(q*5,y*4);
 float strata=.93f+.13f*noise(q,6*y);
 return mix({59,31,34},{255,152,68},sm(1.45f*h-.44f))*strata;
}
V glint(V p,V n,float dist,float sun){
 V e=(eye-p).unit();
 n=n.pitch(s.pitch).roll(s.roll);
 V r=n*(2*e.dot(n))-e;
 float k=(6.8f-p.x)/max(.05f,r.x);
 float z=p.z+dist+k*r.z,y=p.y+k*r.y;
 float h=1.2f+5.1f*noise(.058f*z,5)+1.6f*noise(.21f*z,3);
 V air=mix({255,208,151},{95,132,175},sm(r.y*1.45f));
 air=mix(air,{27,34,54},sm((r.y-.65f)*3.f));
 float slope=noise(.43f*z+.13f*y,.22f*y+2);
 V stone=cliff(z,y)*(.39f+1.10f*sm((slope-.12f)*1.6f));
 // Sun-facing facets on the common sandstone wall.
 float rim=peak((slope-.69f)*20.f)*sm((y+.08f)*6);
 stone=stone+V{171,123,73}*rim;
 V env=mix(stone,air,sm((y-h+.32f)*1.65f));
 env=mix(env,{25,16,22},sm(-5*r.x+.32f));
 if(r.y<0){
   float d=-p.y/r.y;
   float gx=p.x+d*r.x,gz=dist+p.z+d*r.z;
   V asphalt=V{28,21,23}+V{41,32,29}*noise(gz*.68f,gx*4);
   asphalt=mix(asphalt,{198,157,111},sm((.15f-abs(gx-2.48f))*14));
   env=mix(env,asphalt,sm((k-d)*3));
 }
 float cosi=sat(r.dot(V{.92f,.32f,.22f}.unit()));
 env=env+V{255,202,148}*((powf(cosi,43)*.58f+powf(cosi,530)*3.5f)*sun);
 if(r.x>.05f){
   float d=(3.14f-p.x)/r.x;
   float xx=abs(remainderf(dist+p.z+d*r.z-9.3f,21.f)),yy=p.y+d*r.y;
   if(yy>0&&yy<1.04f)env=mix(env,(yy>.65f&&yy<.87f)?V{55,35,31}:V{251,223,177},sm((.23f-xx)*9));
 }
 return env;
}
// Camera is in front and to the right, looking back at the front hub.
// x right, y up, z forward. At the ground the camera is pitched down 21 degrees.
float lit(float z,float x,float h){
 float q=z+1.18f*x-.84f*h;
 return 1-.55f*sm((q-178)*.88f)*sm((183-q)*.94f);
}
V land(float u,float v,float travel,float wet0){
 float a=(u-258)/965.f,b=(v-865)/345.f;
 float x=.615f*b-.789f*a,z=.789f*b+.615f*a;
 float shadow=1-.78f*peak(x/.105f)*peak(z/.31f);
 V out{};
 for(int j=-2;j<=2;j++){
    float q=travel+z+j*.035f;
    float fh=noise(q*.48f,x*9)*.50f+noise(q*1.56f,x*48)*.26f+noise(q*3,x*121)*.24f;
    float seam=peak(remainderf(q+1.12f*x+.03f*sinf(7*x)-6.5f,17.4f)/.08f);
    V tar=mix({39,34,41},{119,96,86},fh);
    float r=abs(abs(x+.56f)-.118f);
    tar=mix(tar,{235,162,70},sm((.079f-r)*66)*(.68f+.3f*fh));
    tar=tar*(1-.49f*seam);
    tar=tar*(1-.83f*peak((q-158.33f+.16f*x)/.055f));
    float rip=noise(q*3.1f+6*x,x*89+1.5f*sinf(q*2.3f));
    float edge=.051f*(q-wet0)-x+(.044f*(rip-.5f)+.045f*(noise(q*2.7f,x*8)-.5f))*sm(abs(q-wet0));
    float sky=sm(.5f-.46f*cosf(x*18+3.9f*rip+q*.94f+noise(q*6,x*58)*2.6f)+.7f*(rip-.5f));
    V water=mix({23,24,36},{134,174,204},sky);
    water=mix(water,{255,187,102},sm((rip-.66f)*5.4f)*sm(.79f+cosf(24*x+q*1.2f)));
    V c=mix(tar,water,sm(edge*92));
    c=c+V{155,182,202}*peak(edge/.008f);
    out=out+light(c,lit(q,x,0))*shadow;
 }
 return out*.2f;
}
V wall(float u,float v,float travel){
 float z=travel+(u-260)*.012f;
 float y=(471-v)*.013f+.0019f*(u-320);
 V c{};
 for(int k=-2;k<=2;k++){
    float q=z+.055f*k;
    c=c+cliff(q,y)*(.28f+.60f*noise(.19f*q,y*.45f)+.11f*noise(q,9*y));
 }
 return mix(c*.2f,{35,32,28},.72f*sm((noise(z*.32f,y)-.38f)*3)*sm(2-y));
}
extern "C" void wheel(unsigned char* tex,unsigned char* mask,float* state,unsigned char* rgb,unsigned char* ids){
 float travel=state[0],lift=state[1],frame=state[2],tilt=state[3],roll=state[4],shift=state[5],wet0=state[6];
 s={};s.dist=travel;eye={.78,.74,1.0};
 for(int j=0;j<H;j++)for(int i=0;i<W;i++){
    float U=(i+.5f)*1.25f,VV=(j+.5f)*1.25f;
    int off=j*W+i;

    // Upper clamp is fixed to frame. Lower sleeve follows axle and fender.
    // Inverse map the chrome along its axis between the two collars.
    float u,v,road=state[7],stroke=(lift-frame)*965;
    float Y0=VV+.43f*shift;
    float f=sm((Y0-231+965*frame)/(117-stroke));
    float y=Y0+965*frame+stroke*f;
    float u0=U+shift+.79f*roll*(865-y)*.994f;
    float v0=Y0-.615f*roll*(865-y)*.355f;
    int id=0,idx=0;
    for(int k=0;k<3;k++){
        float z=k==0?f:(k==1?1.f:0.f);
        v=v0+965*frame+stroke*z;
        u=u0+.257f*stroke*z;
        if(k==1)v+=sm((v-791)/69)*(road-lift)*965;
        idx=clamp(int(v*2),0,1919)*1080+clamp(int(u*2),0,1079);
        int cid=mask[idx];
        if(k==0 && cid==3 || k==1 && (cid==2||cid==4) || k==2 && cid!=0 && (cid==5 || u0<134 && v0<505)){
            id=cid;break;
        }
    }
    V c={float(tex[idx*3]),float(tex[idx*3+1]),float(tex[idx*3+2])};
    if(!id){
       float X=U+shift,Y=VV+shift*.43f;
       c=Y<469+.17f*(X-465)?wall(X,Y,travel):land(X+.257f*stroke,Y+965*road,travel,wet0);
    }else{
       float h=(865-v)*.00103f, z=(u-240)*.0016f, sun=lit(travel+z,.07f,h);
       float b=(v-549)/196.f,a=(u-191-23*b)/118.f,r=hypotf(a,b),phi=atan2f(b,a);
       float omega=travel/.33f;
       if(id==2 && r>.37f && r<.966f){
          float gl=0,metal=0;
          for(int n=-6;n<=6;n++){
             float theta=phi-omega-n*.030f;
             // Paired curved straps and narrow wires crossing at the outer hub.
             float wide=peak(remainderf(theta-.26f*r,1.256637f)*r/.074f);
             float fine=peak(remainderf(theta+.44f*r,.628319f)*r/.015f);
             metal+=wide+fine*.65f;
             gl+=(wide+fine)*powf(max(.0f,.5f+.5f*cosf(2*phi+.73f+2.1f*r)),4);
          }
          V wire=V{17,12,14}+V{165,144,125}*(metal/13)+V{249,197,129}*(gl/13);
          c=mix(c,wire,.92f*sm((r-.37f)*16)*sm((.966f-r)*16));
       }
       if(id==2){
          float phase=atan2f((v-550)/319,(u-250-.05f*(v-550))/211)-omega;
          float tread=sm((r-1.15f)*7);
          float groove=.65f*noise(cosf(phase)*4,sinf(phase)*4)+.35f*noise(cosf(phase)*9,sinf(phase)*9);
          c=c*(1+tread*(groove-.5f)*.54f);
          if((r>.96f&&r<1.108f)||r<.36f){
             float refl=noise(2*cosf(phi)*r+travel*.51f,2.3f*sinf(phi));
             c=c*(.70f+.52f*refl)+V{150,101,67}*(sm((refl-.62f)*4)*sm((c.x-44)/73));
          }
       }
       if(id==3||id==4||id==5){
          float t=id==3?(u-.25f*v+15)/22.f:(u-221)/258.f;
          float l=id==3?.12f:(346-v+.24f*(u-210))/274;
          V n=V{.79f-.79f*t,l,.57f+.65f*t}.unit();
          V p={.105f,h,z};
          V refl=glint(p,n,travel,sun);
          float w=id==3?.38f:(id==4?.32f*sm((170-c.y)/110.f):.16f);
          if(id==5&&hypotf((u-152)/65,(v-61)/72)<1)w=0;
          c=mix(c,refl,w*sm((c.x-12)*.035f));
       }
       if(!(id==5&&hypotf((u-152)/65,(v-61)/72)<1))c=light(c,sun);
    }
    ids[off]=id;for(int k=0;k<3;k++)rgb[off*3+k]=clamp((&c.x)[k],0.f,255.f);
 }
}
