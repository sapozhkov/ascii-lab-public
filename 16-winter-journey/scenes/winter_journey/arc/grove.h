// World coordinates are in metres. No frame index or screen-space pan in the forest.
namespace woods {
struct Tip {V p;float r,light;};
struct Fir {V foot;float height;vector<Tip> tips;};
vector<Fir> grove;
float depth[N];C rgb[N];
int isolate=0;
extern "C" void layers(int pass){isolate=pass;}
// A distant ridge and the lower slopes are sampled where this ray crosses
// their respective vertical cylinders. The observer is inside both.
V shell(V ray,float R){
 V o=eye-V{0,108,0};
 float a=sq(ray.x)+sq(ray.y),b=ray.x*o.x+ray.y*o.y;
 float u=(sqrtf(b*b+a*(R*R-sq(o.x)-sq(o.y)))-b)/a;
 return o+ray*u;
}
C valley(int x,int y){
 V ray=front+rightward*((x-.5f*W-shiftX)/(F*W))+up*((horizon*W-y)/(F*W));
 V m=shell(ray,1800);
 float az=atan2f(m.y,m.x),e=m.z/1800;
 // Keep the night sky above the ridge, including the original moon.
 float u=565.f+1570.f*(1.036f-az);
 float v=279.f-1630.f*e;
 float a=atan2f(ray.y,ray.x);
 float cloudX=810-447*a,cloudY=177-346*ray.z;
 C sky=at(1,cloudX,cloudY)*.87f;
 float disk=1750*hypotf(a-.422f,ray.z/hypotf(ray.x,ray.y)-.287f);
 float mist=at(1,cloudX+105,cloudY).y;
 sky=sky+C{141,151,163}*((.36f*expf(-disk/94)+.7f*sat((39-disk)/3))*(.72f+.28f*sat(mist/130)));
 float cover=sat((v+12)/72)*sat(u/145)*sat((1144-u)/180);
 C cliff=at(3,u,v)*1.12f+C{6,10,16};
 C ridge=mix(sky,cliff,cover);
 V trees=shell(ray,217.f);
 float theta=atan2f(trees.y,trees.x);
 float tx=1390.f-796.f*theta;
 float ty=767.f-2050.f*trees.z/217.f;
 C pines=at(4,tx,clamp(ty,0.f,879.f))*.71f+C{7,13,20};
 float horizonBlend=sat((ty-436)/203.f);
 C c=mix(ridge,pines,horizonBlend);
 // The view through the arches falls into the mist below the tracks.
 float fog=sat((ty-698)/181);
 V valley=shell(ray,141.f);
 float gx=1300-681*atan2f(valley.y,valley.x);
 float gy=141-1190*valley.z/141;
 C gorge=at(4,gx,gy)*.57f+C{7,12,19};
 return mix(c,gorge,fog);
}
void spruce(float x,float y,float z,float H,float width,float frost){
 Fir f{{x,y,z},H,{}};
 auto add=[&](V p,float r,float l){f.tips.push_back({p,r,l});};
 // Radial whorls with hanging branchlets. All geometry is built once.
 int tiers=int(H/.49f);
 float phase=randf(0,6.28);
 for(float k=0;k<H;k+=.075f)add(f.foot+up*k,.035f+.14f*(1-k/H),-.55f);
 for(int j=0;j<tiers;j++){
  float t=(j+.45f)/tiers, h=H*(1-.94f*t);
  float len=width*(.042f+1.29f*t-.39f*t*t);
  phase+=randf(1.43f,2.74f);
  int n=6+int(4*t);
  for(int k=0;k<n;k++){
   float a=phase+2*pi*(k+randf(-.28f,.28f))/n;
   V dir{cosf(a),sinf(a),0},normal=up.cross(dir);
   float l=len*randf(.74,1.23),curve=randf(.17,.42);
   V root=f.foot+up*(h+randf(-.15,.15));
   float cold=(.41f+.43f*sat(dir.dot(moon)+.34f)+.16f*randf())*frost;
   int steps=3+int(l*6);
   for(int m=0;m<=steps;m++){
    float u=(float)m/steps;
    V p=root+dir*(l*u)+up*(l*u*(.13f-curve*u-.105f*t));
    float w=(.05f+.115f*min(1.f,l))*(1.17f-.5f*u);
    add(p,w*1.17f,-.28f);
    float snowLight=cold*(.3f+.70f*u)*randf(.66,1.23);
    if(randf()>.115f)add(p+up*(.77f*w),.79f*w,snowLight);
    for(int side:{-1,1}){
     float spread=(1-.79f*u)*min(l*.46f,.46f)*randf(.59,1.24);
     V lateral=(normal*side+dir*.63f)*spread;
     for(int h=1;h<=3;h++){
      float b=h*.3333f;
      V q=p+lateral*b-up*(spread*(b*b*.78f+randf(-.04,.19)));
      float r=w*(1.06f-.15f*h)*randf(.79,1.22);
      add(q,r*1.31f,-.48f+.32f*randf());
      if(h<3&&randf()>.18f)add(q+up*r,r*(.61f+.38f*randf()),snowLight*randf(.45,1.19));
     }
    }
   }
  }
 }
 grove.push_back(std::move(f));
}
void plant(){
 if(!grove.empty())return;
 auto saved=gen;gen.seed(530083);
 // Cut at the edge of the embankment, beyond the carriage roofs.
 spruce(7.9,91.0,-1.7,13.8,2.85,.95);
 spruce(10.0,96.0,-3.0,11.5,2.8,.67);
 spruce(8.4,108.0,-2.1,13.25,3.5,1.03);
 spruce(9.3,114.6,-2.6,17.2,3.9,.91);
 spruce(14.0,120.2,-6.1,15.4,3.6,.73);
 spruce(10.5,129.0,-3.7,19.3,4.3,.85);
 spruce(13.8,135.0,-6.8,17.6,3.4,.82);
 spruce(12.7,141.2,-6,21.6,4.4,.98);
 spruce(18.1,155,-7,23.4,5,.89);
 for(int i=0;i<21;i++){
  float h=randf(15,26);
  spruce(randf(26,44),105+i*6.6f,randf(-12,-5),h,h*randf(.17,.24),randf(.59,.96));
 }
 gen=saved;
}
void draw(){
 plant();
 fill_n(depth,N,0.f);
 for(auto &tree:grove){
  V center=tree.foot+up*(tree.height*.55f);
  V loc=screen(center);
  if(loc.z<3||fabsf(loc.x-.5f*W)>W*.5f+W*F*(.39f*tree.height)/loc.z)continue;
  float fog=1-expf(-.0105f*max(0.f,loc.z-18.f));
  for(const auto &t:tree.tips){
   V q=screen(t.p);
   if(q.z<1)continue;
   float r=max(.73f,t.r*W*F/q.z);
   if(q.x<-r||q.x>W+r||q.y<-r||q.y>L+r)continue;
   float inv=1/q.z, rr=1/(r*r);
   C shade=t.light>0 ? C{14,22,33}+C{118,159,197}*t.light : C{18,32,45}*(.85f+t.light);
   // At night only the margins nearest the beam catch forward scatter.
   if(t.light>0&&t.p.z<8){
    shade=shade+C{152,83,31}*(beam(t.p)*.95f);
   }
   C col=mix(shade,C{25,42,61},fog);
   for(int y=max(0,int(ceilf(q.y-r)));y<=min(L-1,int(q.y+r));y++){
    float v=(y-q.y)/r,span=1-v*v;
    for(int x=max(0,int(ceilf(q.x-r)));x<=min(W-1,int(q.x+r));x++){
     int i=y*W+x;
     if(zbuf[i]>=inv||depth[i]>=inv)continue;
     float u=x-q.x;
     if(u*u*rr>span)continue;
     depth[i]=inv;
     C bough=col*(.86f-.24f*v+.09f*u/r);
     float air=sat(.13f*(3-t.p.z));
     rgb[i]=mix(bough,C{19,30,46},air);
    }
   }
  }
 }
}
}
