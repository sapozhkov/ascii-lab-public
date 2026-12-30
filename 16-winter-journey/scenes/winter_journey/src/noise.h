// Continuous turbulent structure in the moving front. Hash the lattice, then interpolate.
inline float lattice(unsigned x){
 x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;x^=x>>16;
 return (x>>8)*(1.f/16777216.f)-.5f;
}
inline float sstep(float x){return x*x*(3-2*x);}
inline float noise3(V q){
 int i=floorf(q.x),j=floorf(q.y),k=floorf(q.z);
 unsigned id=i*503U+j*17401U+k*982157U;
 float a=sstep(q.x-i),b=sstep(q.y-j),c=sstep(q.z-k);
 auto xy=[&](unsigned h){
  float s=(1-a)*lattice(h)+a*lattice(h+503);
  float t=(1-a)*lattice(h+17401)+a*lattice(h+17904);
  return s+(t-s)*b;
 };
 return xy(id)*(1-c)+xy(id+982157)*c;
}
inline float billow(V p){
 float g=noise3(p*1.55f);
 p=p+V{g*.53f,g*.31f,-g*.46f};
 return .57f*g+.44f*noise3(p*3.5f)+.35f*noise3(p*8.1f)+.25f*noise3(p*17.9f)+.17f*noise3(p*39.f);
}
