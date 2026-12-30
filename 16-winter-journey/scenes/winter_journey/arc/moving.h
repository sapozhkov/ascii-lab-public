float dotAdvance(float t){return 1.95f*(t-15);}
// Run along the shoulder, or carry the camera out over the snow.
// Distance s is the train odometer, 10 metres per screen second.
Rig moving(float s){
 float t=(s-start)*.1f, dt=t-15.f;
 auto roadEdge=road(135.f+dt*2.65f);
 Rig ref=vergeView(s);
 V pos=roadEdge.o-roadEdge.r*5.35f+up*1.56f;
 float h=.714f,lens=2.59f,limit=115.2f;
#ifdef ARC
 // A lateral boom under a steady yaw rate, with a low vertical lift.
 float a=.26f*(t-13.15f);
 auto base=road(132.3f);
 pos=base.o+base.d*(7.4f*(sinf(a-.86f)+.758f))
    -base.r*(3.88f+7.4f*(cosf(a-.86f)-.6524f)+.91f*(t-13.15f))
    +up*(2.79f+.21f*(t-13.15f));
 h=.548f; lens=2.53f;limit=114.4f;
#endif
 // Pan only with the approach. Release the lamp before it passes the lens.
 float stop=limit+dotAdvance(t);
 float focus=stop-4.4f*log1pf(expf((stop-s)/4.4f));
 V d=track(focus)-pos;
 float offset=.063f-lens*d.dot(ref.axis.cross(up))/d.dot(ref.axis);
 return {pos,ref.axis,lens,h,offset};
}
Rig travel(float s){
#ifdef ARC
 constexpr float begin=7.65f,end=13.44f;
#else
 constexpr float begin=8.17f,end=13.54f;
#endif
 constexpr float s0=start+10*begin,s1=start+10*end;
 if(s<s0)return beside(s);
 if(s>=s1)return moving(s);
 Rig a=beside(s0),p=beside(s0-1),n=beside(s0+1);
 Rig b=moving(s1),q=moving(s1-1),r=moving(s1+1);
 float T=end-begin,u=(s-s0)/(10*T);
 V pos=settle(p.position,a.position,n.position,q.position,b.position,r.position,T,u);
 float az=yaw(b.axis);
 float azi=settle(yaw(p.axis),yaw(a.axis),yaw(n.axis),az,az,az,T,u);
 V axis{cosf(azi),sinf(azi),0};
 float h=settle(a.level,a.level,a.level,b.level,b.level,b.level,T,u);
 V ray=head(s)-pos;
 float x=settle(framing(p,s0-1),framing(a,s0),framing(n,s0+1),
                framing(q,s1-1),framing(b,s1),framing(r,s1+1),T,u);
 float dist=ray.dot(axis);
 float lens=settle(a.lens,a.lens,a.lens,b.lens,b.lens,b.lens,T,u);
 float bell=u*(1-u);
 lens+=16.f*(u-.36f)*bell*bell*bell;
 return {pos,axis,lens,h,x-lens*ray.dot(axis.cross(up))/dist};
}
