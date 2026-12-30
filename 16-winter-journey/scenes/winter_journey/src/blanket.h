// The drift, exposed lip and dense airborne snow use the same reflectance.
// Coordinates are distance along the rail, transverse offset and height.
float surfaceZ[400][bins];
float heightAt(float s,float x){
 float u=clamp((s-61.f)/.32f,67.f,346.f),v=clamp(x/.18f+34,1.f,float(bins-2));
 int i=int(u),j=int(v);u-=i;v-=j;
 return (1-u)*((1-v)*surfaceZ[i][j]+v*surfaceZ[i][j+1])
       +u*((1-v)*surfaceZ[i+1][j]+v*surfaceZ[i+1][j+1]);
}
float snowFold(float x,float origin,float w){
 return origin+w-fabsf(w-wrap(x-origin,0,2*w));
}
C snowBase(float s,float x,float h){
 float u=snowFold(x*92+21*s+15*h,34,1059);
 float v=snowFold(1015+51*s-9*x-31*h,992,320);
 C tint=at(4,u,v);
 float a=.39f*tanhf((tint.y-106.f)/41.f);
 return C{78,106,137}*(1+.65f*a)+C{tint.x-.74f*tint.y,0,tint.z-1.29f*tint.y}*.43f;
}
float snowIrradiance(float sky,float sun,float slope){
 return .62f+.16f*sky+.35f*sun+.10f*slope;
}
C surfaceColour(V p,V n,float s,float x,float k,float sun,Mat m,float warm){
 // Preserve grain across shadow boundaries. The freshly cut lip is rough,
 // but is not itself a source of light.
 float slope=clamp(n.z,-.5f,1.f);
 float light=snowIrradiance(k,sun,slope);
 C body=snowBase(s,x,p.z)*light;
 float windows=bounce(p,n);
 float contact=nearShadow(p);
 float f=1-.69f*(1-contact);
 C radiance=body*f+C{158,82,24}*(warm+.78f*windows)*(.62f+.38f*contact);
 return radiance;
}
