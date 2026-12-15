#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct V {float x,y,z,r,g,b;};
extern "C" void draw(const V *v, int w,int h, float *out, float *buf,int W,int H) {
 auto tri=[&](const V &a,const V &b,const V &c){
   if(min(a.z,min(b.z,c.z)) < -900) return;
   float ux=b.x-a.x,uy=b.y-a.y,vx=c.x-a.x,vy=c.y-a.y;
   float det=ux*vy-uy*vx;
   if(abs(det)<.0001f) return;
   int left=max(0,int(ceil(min({a.x,b.x,c.x})))),right=min(W-1,int(max({a.x,b.x,c.x})));
   int top=max(0,int(ceil(min({a.y,b.y,c.y})))),bottom=min(H-1,int(max({a.y,b.y,c.y})));
   for(int y=top;y<=bottom;y++)for(int x=left;x<=right;x++){
     float u=((x-a.x)*vy-(y-a.y)*vx)/det,s=((y-a.y)*ux-(x-a.x)*uy)/det,t=1-u-s;
     if(min(u,min(s,t))<-.0001f) continue;
     float z=t*a.z+u*b.z+s*c.z;
     int i=y*W+x;
     if(z<=buf[i])continue;
     buf[i]=z;
     float *rgb=out+3*i;
     rgb[0]=a.r*t+b.r*u+c.r*s;
     rgb[1]=a.g*t+b.g*u+c.g*s;
     rgb[2]=a.b*t+b.b*u+c.b*s;
   }
 };
 for(int j=0;j<h-1;j++)for(int i=0;i<w-1;i++){
    const V *a=v+j*w+i;
    tri(*a,a[1],a[w]);tri(a[1],a[w+1],a[w]);
 }
}
