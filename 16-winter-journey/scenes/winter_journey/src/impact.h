// Drift depth in the same coordinates for the bed mesh and all impact samples.
float layer(float s,float x){
 float shallow=clamp(min((s-86)*.016f,(125-s)*.029f),0.f,.17f);
 #ifdef SURGE
 float u=(s-107.45f+.49f*x)/(s<107.45f-.49f*x?4.4f:3.4f);
#else
 float u=(s-110.85f+1.08f*x)/(s<110.85f-1.08f*x?4.36f:2.88f);
#endif
 #ifdef SURGE
 float ridge=.305f*expf(-u*u);
#else
 float ridge=.64f*expf(-u*u);
#endif
 float ripple=1+.055f*sin(2.71f*s+4.5f*x)+.038f*cos(4.3f*s-1.78f*x);
 return (shallow+ridge)*(1+.17f*clamp(x/1.7f,-1.f,1.f))*ripple;
}
extern "C" void profile(float* a,int n){
 for(int i=0;i<n;i++,a+=2)a[0]=layer(a[0],a[1]);
}

#ifdef SURGE
float crest(float s,float x){
 float k=s-106.50f+.73f*x+.34f*sin(3*x);
 float ridge=expf(-sq(k/(k<0?4.25f:3.15f)));
 return 1.00f*ridge*(1-.14f*sin(2.2f*x+.21f*s)+.060f*cos(4.1f*x-1.3f*s)+.038f*sin(3*s+3*x));
}
#endif
