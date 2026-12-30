// The accepted stills are used as materials, in the local frame of each solid.
const int TX=1145,TY=1374;
unsigned char *tex;
extern "C" void bindtex(unsigned char *p){tex=p;}
float wrap(float x,float origin,float width){
 float t=(x-origin)/width;
 return origin+width*(t-floorf(t));
}
C get(int k,int u,int v){
 u=clamp(u,0,TX-1);v=clamp(v,0,TY-1);
 auto p=tex+((k*TY+v)*TX+u)*3;
 return {float(p[0]),float(p[1]),float(p[2])};
}
C at(int k,float x,float y){
 int u=floor(x),v=floor(y);float a=x-u,b=y-v;
 return (get(k,u,v)*(1-a)+get(k,u+1,v)*a)*(1-b)
      +(get(k,u,v+1)*(1-a)+get(k,u+1,v+1)*a)*b;
}
C sample(int k,float x,float y,float x0,float y0,float w,float h){
 return at(k,wrap(x,x0,w),wrap(y,y0,h));
}
float sat(float f){return clamp(f,0.f,1.f);}
float sq(float f){return f*f;}
C mix(C a,C b,float k){return a*(1-k)+b*k;}
