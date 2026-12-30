// Snow outside the swept gauge. Same bank for geometry and impacts.
float verge(float s,float x){
 float width=abs(x);
 float base=layer(s,x)*clamp(1.84f-.26f*width,0.f,1.f);
 float shoulder=sat((width-1.71f)*.72f);
 float profile=.195f+.068f*sinf(.85f*s+1.4f*x)+.037f*sinf(4.7f*s-2.1f*x)+.045f*cosf(4.35f*x);
 return base-.008f+shoulder*(profile+.088f*sat((width-3.25f)*.68f))*sat((s-105)*.18f)-
         max(0.f,width-6.3f)*.78f;
}
extern "C" void surface(float* a,int n){
 for(int i=0;i<n;i++,a+=2)a[0]=verge(a[0],a[1]);
}
float dent[400][bins],freshSnow[400][bins];
void impression(float s,float x,float radius,float depth,float t){
 float z=sat(t/.049f),amp=depth*z;
 int a=round((s-61)/.32f),b=round(x/.18f)+34;
 for(int i=max(a-8,0);i<min(400,a+9);i++)
 for(int j=max(b-7,0);j<min(bins,b+8);j++){
   float u=(i*.32f+61-s)/(1.42f*radius),v=((j-34)*.18f-x)/radius;
   float d=sqrtf(u*u+v*v);
   float bowl=expf(-2*d*d),lip=expf(-sq((d-1.04f)*4.2f));
   dent[i][j]+=amp*(.46f*lip*(1+.38f*clamp(u,-1.f,1.f))-bowl);
   freshSnow[i][j]=max(freshSnow[i][j],z*lip);
 }
}
