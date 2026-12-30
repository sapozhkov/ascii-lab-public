// A small opacity core shadows both the projected lamp and the lunar map.
// Keep it out of the camera depth buffer so the fringe remains permeable.
struct Core{V p;float r;};
vector<Core> occluders;
void castSnow(){
 for(auto q:occluders){
   V p=q.p;
   float r=q.r*.81f;
   V a=shproj(p);
   float w=42*r,h=13*r;
   for(int y=max(0,int(a.y-h));y<min(SH,int(a.y+h+1));y++)
   for(int x=max(0,int(a.x-w));x<min(SW,int(a.x+w+1));x++){
     float u=(x-a.x)/w,v=(y-a.y-.24f*(x-a.x))/(8.6f*r);
     float f=1-u*u-v*v;
     if(f>0) shadow[y*SW+x]=min(shadow[y*SW+x],a.z+u*r);
   }
   a=lampproj(p);
   if(a.z<.24f)continue;
   w=r*cone/a.z;
   for(int y=max(0,int(a.y-w));y<min(cone,int(a.y+w+1));y++)
   for(int x=max(0,int(a.x-w));x<min(cone,int(a.x+w+1));x++)
    if(sq(x-a.x)+sq(y-a.y)<w*w)
     lampmap[y*cone+x]=max(lampmap[y*cone+x],1/a.z);
 }
}
float bounce(V p,V normal){
 float result=0;
 for(int j=0;j<int(windows.size());j++){
   V d=windows[j]-p;
   if(abs(d.y)>6.8f||abs(d.x)>5.6f)continue;
   float r2=d.dot(d);
   if(r2>46)continue;
   float facing=-outward[j].dot(d);
   if(facing<.05f)continue;
   float inv=1/sqrtf(r2+.001f);
   result+=(j<2?3.6f:1.f)*sat(facing*inv)*(.34f+.66f*sat(normal.dot(d)*inv))*
      (1-r2/46)/(1+r2*.41f);
 }
 return result;
}
float nearShadow(V p){
 float a=1;
 for(auto b:occluders){
  if(b.r<.13f||b.p.z>2.4f)continue;
  V q=b.p-p;
  if(q.z<-.1f)continue;
  float height=max(.0f,q.z-b.r*.8f);
  float w=b.r*1.18f+.27f*height;
  float d=(q.x*q.x+q.y*q.y)/(w*w);
  if(d<6)a=min(a,1-.82f*expf(-d*.74f)/(1+4.2f*height));
 }
 return a;
}
