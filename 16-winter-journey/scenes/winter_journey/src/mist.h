#include "noise.h"
// Screen integrals of optical density, front depth, and two directional lights.
struct Cell {float tau,front,weight,moon,fire;
#ifdef LANDING
 float edge,key,amber;
#ifdef BLANKET
 float separation,grain;
#endif
#endif
};
Cell volume[N];
void clearMist(){fill_n(volume,N,Cell{});}
void mist(Puff b,V a,float r,float light){
 float r2=1/(r*r);
 float d=(b.pos-lamp).norm();
 float fire=beam(b.pos)*.76f+.56f/(1+d*d);

#ifdef LANDING
 V from=(lamp-b.pos).unit();
 float axis=heading.dot(b.pos-lamp);
 float spill=sat((axis+.36f)*1.62f)*sat(.45f+.55f*axis/(d+.01f));
 float directional=beam(b.pos)+spill*1.36f/(1.f+.49f*d*d);
 // Local diffuse return from the lit side of the plough under the lens.
 V bounceDir=b.pos-lamp+up*1.43f-heading*.73f;
 directional+=.54f*sat((axis+1.03f)*.72f)/(1+bounceDir.dot(bounceDir));
 float amber=bounce(b.pos,up);
 float lr=from.dot(rightward),vr=-from.z;
 float block=b.kind==8?1.f:.24f;
 float visibility=b.pos.z<1.1f?sat(.54f+b.pos.z*.45f):1.f;
 light*=visibility;
#endif
#ifdef BLANKET
 float s=along(b.pos);
 auto trackFrame=road(s);
 float across=(b.pos-trackFrame.o).dot(trackFrame.r);
 float clearance=max(0.f,b.pos.z-heightAt(s,across)-.54f*b.radius);
 float lift=sat(clearance*.64f);
 // The small-scale pattern follows each flying parcel. At contact the
 // stationary rough surface takes over without a change in albedo.
 float surfaceY=snowBase(s,across,b.pos.z).y/106.f;
#endif
 float off=screen(lamp).z-a.z;
 float bias=expf(clamp(off*.8f,-13.f,9.f));
 for(int y=max(0,int(a.y-r));y<=min(L-1,int(a.y+r));y++){
  float q=1-sq(y-a.y)*r2;
  for(int x=max(0,int(a.x-r));x<=min(W-1,int(a.x+r));x++){
   float h=q-sq(x-a.x)*r2;
   if(h<=0)continue;
   int i=y*W+x;
   float chord=b.radius*sqrtf(h);
   float w=b.opacity*h*h;
   if(zbuf[i]>0){
    float front=1/zbuf[i]-a.z;
    if(front<-chord)continue;
    w*=sat(.5f+.5f*front/chord);
   }
   auto &p=volume[i];
   p.tau+=w;
   w*=bias;
   p.weight+=w;
   p.front+=w*(off+chord);
   p.moon+=light*w;
   p.fire+=fire*w;
#ifdef LANDING
   float u=(x-a.x)/r,v=(y-a.y)/r;
   p.edge+=w*block;
#ifdef BLANKET
   p.separation+=w*lift;
   p.grain+=w*surfaceY;
#endif
   float facing=sat(.45f+u*lr+v*vr);
   p.key+=w*block*directional*(.30f+1.15f*facing+.55f*(1-h));
   p.amber+=w*amber*(.52f+block*.62f)*sat(.87f-v*.46f+u*.3f);
#endif
  }
 }
}
float thick(int x,int y){
 Cell &v=volume[clamp(y,0,L-1)*W+clamp(x,0,W-1)];
 return log1pf(v.tau);
}
float curtain[N];
void scatter(C *out){
 for(int y=0;y<L;y++)for(int x=0;x<W;x++){
  int i=y*W+x;
  auto &v=volume[i];
  curtain[i]=1;
  if(v.tau<.0005f)continue;
  float z=v.front/v.weight;
  float dx=(thick(x+4,y)-thick(x-4,y))*.62f;
  float dy=(thick(x,y+4)-thick(x,y-4))*.62f;
  float t=thick(x,y);
  float depth=screen(lamp).z-z;
  V p=eye+front*depth+rightward*((x-W*.5f-shiftX)*depth/(W*F))+up*((horizon*W-y)*depth/(W*F));
  V center=p-road(106.50f).o;
  float age=seconds-(106.50f-start)/20;
  float wind=sat(age*2);
  V flow=road(106.50f).d*(age*16/(1+.31f*max(age,0.f)))+up*(age*(8-3.8f*age));
  float grain=billow((center-flow)*(1.f/(1+.32f*wind)));

  float noisy=clamp(1+grain*.62f,.61f,1.34f);
  float alpha=1-expf(-v.tau*noisy*noisy);
  float wash=clamp((dy-.6f*dx)/sqrtf(.62f+dy*dy+dx*dx),-.85f,.85f);
  float sky=.47f+.21f*(v.moon/v.weight)+.42f*wash+.24f*sat(z*.63f)+.18f/(1+t);
  float fire=(v.fire/v.weight)*(.004f+2.06f/(1+.67f*v.tau+.077f*v.tau*v.tau));
  C ice=(C{133,169,205}*sky+C{226,119,42}*fire)*noisy;
#ifdef LANDING
  float solid=v.edge/v.weight;
  float rim=sat(.55f-.64f*dx+.49f*dy);
  float direct=(v.key/v.weight)*(1.82f/(1+v.tau*.13f+.039f*v.tau*v.tau));
  float cabin=(v.amber/v.weight)*(.78f+1.28f*solid);
  float heat=.90f*tanhf((direct+cabin)*(.23f+1.18f*rim));
  ice=ice*(1.f-.45f*sat(heat))+C{248,126,31}*heat;
  ice=ice+C{38,51,62}*((rim-.38f)*solid);
#endif
#ifdef BLANKET
  float lifted=sat(v.separation/v.weight);
  float groundMix=1.f-lifted;
  float s=along(p);
  auto basis=road(s);
  float xw=(p-basis.o).dot(basis.r);
  C albedo=snowBase(s,xw,p.z);
  C driftColour=mix(C{78,106,137}*(.55f+.45f*v.grain/v.weight),albedo,groundMix);
  float moonlight=sat(v.moon/v.weight);
  float facet=sat(.35f+wash);
  float diffuse=snowIrradiance(moonlight,moonlight*facet,facet);
  float relief=1.02f+.32f*wash+.08f*solid*rim;
  C grains=driftColour*(diffuse*relief*(1+grain*.40f));
  // A thin layer of scattered grains remains brighter than settled snow.
  float loose=1-sat((v.tau-.8f)/5.f);
  float scattering=.51f*lifted+.075f+.19f*loose*groundMix;
  C pale=mix(grains,C{133,169,205}*(sky*noisy)+C{38,51,62}*((rim-.38f)*solid),scattering);
  float warmth=heat*(.68f+.32f*lifted);
  ice=(pale+C{213,112,43}*(fire*noisy))*(1.f-.45f*warmth)+C{234,116,30}*warmth;
  // At a crossing, attenuate the short chord that enters the bed.
  if(zbuf[i]>0 && face[i]<roadEnd){
   float gap=max(0.f,1/zbuf[i]-depth);
   float blend=(1.f-sat(gap/.39f))*groundMix;
   ice=mix(ice,out[i],blend*.62f);
  }
#endif
  curtain[i]=1-alpha;
  out[i]=mix(out[i],ice,alpha);
 }
 // Retain individual pieces on the illuminated lip of a plume.
 for(const auto &b:clouds)if(b.kind==7 && b.pos.z>.08f){
   V a=screen(b.pos);
   if(a.z<3||a.x<-8||a.y<-8||a.x>W+8||a.y>L+8)continue;
   float r=max(.74f,W*F*b.radius/a.z);
   float z=screen(lamp).z-a.z;
   float l=lit(b.pos);
   float hot=beam(b.pos);
#ifdef LANDING
   hot+=min(.48f,bounce(b.pos,up)*.45f);
#endif
   for(int y=max(0,int(a.y-r));y<=min(L-1,int(a.y+r));y++)
   for(int x=max(0,int(a.x-r));x<=min(W-1,int(a.x+r));x++){
    int i=y*W+x;
    if(zbuf[i]*a.z>1)continue;
    float h=1-sq((x-a.x)/r)-sq((y-a.y)/r);
    if(h<=0)continue;
    auto &v=volume[i];
    float fade=v.tau>.005f?sat(.68f+(z-v.front/v.weight)*1.64f):1;
    float f=h*b.opacity*max(fade,curtain[i]);
#ifdef LANDING
    f*=.30f+.70f*sat((a.z-3)/12);
#endif
    out[i]=mix(out[i],C{181,213,237}*(.78f+.40f*l+.25f*(a.y-y)/r)+C{190,104,30}*hot,f);
   }
 }
}
extern "C" void cover(float *out){copy(curtain,curtain+N,out);}
