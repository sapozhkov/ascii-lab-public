// Mass-weighted solid cores with a fractured double rim. The seed fixes
// each piece in material space. The off-centre impulse sets its tumble.
void chunk(V p,Frame f,float r,float age,int seed){
 if(screen(p).z<1)return;
 bool slab=seed>=100000;
 unsigned u=seed*2654435761u;
 auto noise=[&](){u=u*1664525u+1013904223u;return float(u>>8)/16777216.f;};
 float phi=age*((noise()-.5f)*5.9f+.7f)/(.35f+r)+noise()*.58f;
 float skew=noise()-.5f;
 V a=(f.r+f.d*skew+up*(sinf(phi*1.6f)*.7f)).unit(),b=up.cross(a).unit();
 V axis=a.cross(b);
 V v=b*cosf(phi)+axis*sinf(phi),n=axis*cosf(phi)-b*sinf(phi);
 float t=r*(slab?.62f:.78f);
 V top=p+n*t,bot=p-n*t;
 V hi[9],lo[9];
 Mat crust{snow*(.82f+.22f*noise()),0,0,-2};
 for(int j=0;j<9;j++){
   float q=(j+.48f*noise())*(2*pi/9);
   V rim=(a*(cosf(q)*(slab?1.47f:1.05f))+v*sinf(q))*(r*(.74f+.51f*noise()));
   hi[j]=p+rim+n*(t*(.36f+.56f*noise()));
   lo[j]=p+rim*(.71f+.41f*noise())-n*(t*(.32f+.59f*noise()));
 }
 for(int j=0;j<9;j++){
   int k=(j+1)%9;
   // Friable granules follow the turning lip, breaking its silhouette.
   V c=(hi[j]+lo[j])*.5f;
   c=c+(hi[j]-lo[j])*(noise()-.5f);
#ifdef EXPRESS
   if(seed>=40000 && !slab){
     clouds.push_back({hi[j],r*(.24f+.34f*noise()),1.33f,6});
     clouds.push_back({lo[j],r*(.23f+.29f*noise()),1.16f,6});
     for(int g=0;g<5;g++){
       V u=hi[j]*(1-g*.2f)+lo[j]*(g*.2f);
       V tip=u+(u-p)*(.43f*(noise()-.38f));
       clouds.push_back({tip,r*(.1f+.24f*noise()),1.58f,8});
     }
     V q=hi[j]+(hi[j]-p)*(.31f*noise());
     clouds.push_back({q,r*(.09f+.17f*noise()),.87f,7});
   }else
#endif
   clouds.push_back({c,r*(.44f+.53f*noise()),.87f+1.5f*noise(),6});
   if(slab){
     // Overlapping compact grains replace the faceted shell. Bleed
     // light through the broken edges instead of outlining solid rock.
     if(!j)clouds.push_back({p,r*1.31f,6.9f,8});
     clouds.push_back({hi[j]*.74f+p*.26f,r*(.50f+.42f*noise()),4.4f,8});
     clouds.push_back({lo[j]*.78f+p*.22f,r*(.48f+.42f*noise()),3.3f,8});
     clouds.push_back({hi[j],r*(.23f+.31f*noise()),1.5f,8});
     clouds.push_back({hi[j]+(hi[j]-p)*(.39f*noise()),r*.14f,1.7f,8});
     continue;
   }
#ifdef EXPRESS
   if(seed>=40000 && !slab){
     auto crag=[&](V a,V b,V c){
        V v=(a+b+c)*(1.f/3.f);
        V d=v+(v-p)*((noise()-.15f)*.39f);
        tri(a,b,d,crust);tri(b,c,d,crust);tri(c,a,d,crust);
     };
     crag(hi[j],hi[k],top);crag(lo[k],lo[j],bot);
     crag(hi[j],lo[j],lo[k]);crag(hi[j],lo[k],hi[k]);
     continue;
   }
#endif
   tri(hi[j],hi[k],top,crust);tri(lo[k],lo[j],bot,crust);
   quad(hi[j],lo[j],lo[k],hi[k],crust);
 }
}
