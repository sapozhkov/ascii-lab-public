// Move from a tracking camera to the fixed position beyond the viaduct.
// Same world, same lens centre for every object, including distant spruce.
struct Rig{V position,axis;float lens,level,offset;};
Rig beside(float s){
 float u=(s-20.25f)/69.17f;
 auto p=road(s-8.8f+3.6f*u);
 float a=1.165f-.685f*u*u;
 V axis=p.r*sinf(a)-p.d*cosf(a);
 return {p.o-axis*(33.f-4*u)+up*(1.26f+.45f*u),axis,1.53f,.581f,0};
}
Rig vergeView(float s){
 auto p=road(115);
 V axis=p.r*sinf(.227f)-p.d*cosf(.227f);
 V eye=p.o-axis*22-axis.cross(up)*1.13f+up*1.48f;
 V lead=track(114.f-3.f*log1pf(expf((114.f-s)/3.f)))-eye;
 float offset=.114f-2.67f*lead.dot(axis.cross(up))/lead.dot(axis);
 return {eye,axis,2.67f,815.f/1145.f,offset};
}
// Minimum integrated squared jerk for prescribed boundary positions,
// velocities and accelerations. Use samples 0.1 screen seconds apart.
template<class T>T settle(T pre,T from,T next,T prior,T to,T post,float duration,float u){
 float k=duration*10.f;
 T v0=(next-pre)*(.5f*k), v1=(post-prior)*(.5f*k);
 T a0=((next-from)+(pre-from))*(k*k);
 T a1=((post-to)+(prior-to))*(k*k);
 T d=to-from-v0-a0*.5f;
 T v=v1-v0-a0, a=a1-a0;
 return from+v0*u+a0*(.5f*u*u)
     +(d*(10+u*(-15+6*u))+v*(-4+u*(7-3*u))+a*(.5f*(1-u)*(1-u)))*(u*u*u);
}
float yaw(V v){return atan2f(v.y,v.x);}
V head(float s){return vehicle(s-8.1f,11)(0,8.07f,2.54f);}
float framing(Rig a,float s){
 V d=head(s)-a.position;
 return a.offset+a.lens*d.dot(a.axis.cross(up))/d.dot(a.axis);
}
Rig travel(float s){
 constexpr float begin=8.5f,end=13.35f;
 constexpr float s0=start+10*begin,s1=start+10*end;
 if(s<s0)return beside(s);
 if(s>=s1)return vergeView(s);
 Rig a=beside(s0),p=beside(s0-1),n=beside(s0+1);
 Rig b=vergeView(s1),q=vergeView(s1-1),r=vergeView(s1+1);
 float T=end-begin,u=(s-s0)/(10*T);
 V pos=settle(p.position,a.position,n.position,b.position,b.position,b.position,T,u);
 float az=yaw(b.axis);
 float azi=settle(yaw(p.axis),yaw(a.axis),yaw(n.axis),az,az,az,T,u);
 V axis{cosf(azi),sinf(azi),0};
 float h=settle(a.level,a.level,a.level,b.level,b.level,b.level,T,u);
 V ray=head(s)-pos;
 float x=settle(framing(p,s0-1),framing(a,s0),framing(n,s0+1),
                framing(q,s1-1),framing(b,s1),framing(r,s1+1),T,u);
 float dist=ray.dot(axis);
 float lens=settle(a.lens,a.lens,a.lens,b.lens,b.lens,b.lens,T,u);
 // The dolly pulls ahead fastest near u=.36. Trim the focal length
 // to keep the projected boiler growing. Both endpoint jets stay fixed.
 float bell=u*(1-u);
 lens+=17.f*(u-.36f)*bell*bell*bell;
 return {pos,axis,lens,h,x-lens*ray.dot(axis.cross(up))/dist};
}
Rig forest;
void setTrackingView(float s){
 Rig a=travel(s);
 eye=a.position;front=a.axis;
 F=a.lens;horizon=a.level;shiftX=a.offset*W;
 forest=vergeView(s);
}
extern "C" void rig_sample(float t,float *data){
 float s=start+t*10;
 auto a=travel(s);
 auto p=head(s)-a.position;
 float z=p.dot(a.axis);
 float x=.5f+a.offset+a.lens*p.dot(a.axis.cross(up))/z;
 float y=a.level-a.lens*p.z/z;
 float vals[]={a.position.x,a.position.y,a.position.z,yaw(a.axis),a.lens,a.offset,x,y,a.lens/z};
 copy(vals,vals+9,data);
}
