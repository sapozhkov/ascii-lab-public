// Window bays are fixed to the coach. Integrate the moving sash over a
// 1/96 s shutter at 20 m/s rather than flickering between two window grids.
C coachSide(float y,float z,int car,float moonlight){
 float pitch=1.69f;
 int j=clamp(int(floorf(5+y/pitch)),0,9);
 float dx=y-(j-4.5f)*pitch;
 float hx=fabsf(dx),hz=fabsf(z-2.755f);
 auto cover=[&](float w,float h){
    return sat(.5f+(w-hx)/.2083f)*sat(.5f+(h-hz)/.038f);
 };
 float casing=cover(.637f,.613f),pane=cover(.526f,.51f);
 float level=.82f+.20f*sinf(car*4+j*1.7f);
 float grain=sample(0,318+12*y,701-6*z,315,686,150,11).y;
 float light=.90f+.10f*moonlight+.08f*tanhf((grain-31)/16);
 float glow=expf(-.98f*dx*dx-2.58f*sq(z-2.46f));
 C enamel=C{51,13,20}*light+C{43,15,4}*(glow*level);
 float gold=sat(1-fabsf(z-2.03f)/.042f)+sat(1-fabsf(z-1.39f)/.042f);
 enamel=enamel+C{42,26,10}*gold;
 float jamb=sat((hx-.705f)*12)*sat((z-1.34f)*5);
 enamel=enamel*(1-.13f*jamb);
 C edge=mix(enamel,C{32,19,20}+C{77,31,8}*glow,casing);
 float curtain=((j+car)%3==0 ? .28f:.08f);
 float inner=sat((dx+.5f-curtain)*9);
 float trans=.57f+.38f*inner+.12f*cosf(4*dx-1.7f*j)-.30f*hz;
 float shine=expf(-10*sq(dx-.12f*sinf(j+car))-6*sq(z-2.68f));
 C glassLight=C{278,145,51}*(trans*level)+C{64,55,23}*shine+C{17,8,3};
 // Frost and the reflected night landscape move with each window.
 float frost=at(0,327+21.5f*j+17*dx,634-8*j-38*(z-2.755f)).y;
 glassLight=glassLight*(.93f+.10f*tanhf((frost-89)*.018f));
 glassLight=glassLight+C{17,21,26}*sat((hz-.41f)*9);
 float sash=1-.34f*sat(1-fabsf(z-3.063f)/.051f);
 return mix(edge,glassLight*sash,pane);
}
