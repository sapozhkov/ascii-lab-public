// Ray tracing for the canopy study. Geometry and distance units are metres.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

namespace {
constexpr float far_distance = 65.f;
constexpr float bias = .001f;

struct Vec {
    float x, y, z;
    float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
    Vec operator*(float s) const { return {x*s, y*s, z*s}; }
    Vec operator/(float s) const { return *this * (1.f/s); }
    float dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
    Vec cross(Vec b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    Vec unit() const { return *this / std::sqrt(dot(*this)); }
};
Vec load(const float* p) { return {p[0],p[1],p[2]}; }
float smooth(float x) {
    const float v = std::clamp(x, 0.f, 1.f);
    return v*v*(3.f-2.f*v);
}

struct Ray {
    Vec o, d, inv;
    Ray(Vec start,Vec direction): o(start), d(direction) {
        const auto reciprocal=[](float v) { return 1.f/std::copysign(std::max(std::abs(v),1e-9f),v); };
        inv={reciprocal(d.x),reciprocal(d.y),reciprocal(d.z)};
    }
};

struct Box {
    Vec lo{1e8f,1e8f,1e8f}, hi{-1e8f,-1e8f,-1e8f};
    void add(Vec p) {
        lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
        hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
    }
    bool hits(const Ray& ray,float limit) const {
        float entry=bias, exit=limit;
        for (int i=0; i<3; ++i) {
            const float a=(lo[i]-ray.o[i])*ray.inv[i], b=(hi[i]-ray.o[i])*ray.inv[i];
            entry=std::max(entry,std::min(a,b));
            exit=std::min(exit,std::max(a,b));
        }
        return entry <= exit;
    }
};

struct Tri {
    Vec a,e,f,n,color;
    float transmission;
    explicit Tri(const float* p)
        : a(load(p)),e(load(p+3)-a),f(load(p+6)-a),n(e.cross(f)),color(load(p+9)),transmission(p[12]) {
        if (n.dot(n)>1e-14f) n=n.unit();
    }
    Vec center() const { return a+(e+f)/3.f; }
    float hit(const Ray& ray,float limit) const {
        const Vec p=ray.d.cross(f);
        const float det=e.dot(p);
        if (std::abs(det)<1e-9f) return limit;
        const float inv=1.f/det;
        const Vec delta=ray.o-a;
        const float u=delta.dot(p)*inv;
        if (u<0 || u>1) return limit;
        const Vec q=delta.cross(e);
        const float v=ray.d.dot(q)*inv;
        if (v<0 || u+v>1) return limit;
        const float t=f.dot(q)*inv;
        return t>bias && t<limit ? t : limit;
    }
};

struct Hit { float t; const Tri* tri=nullptr; };
struct Node { Box box; int begin=0, end=0, right=-1; };

class Mesh {
    std::vector<Tri> triangles;
    std::vector<Node> nodes;

    int build(int begin, int end) {
        Node node;
        node.begin=begin;
        node.end=end;
        Box centers;
        for (int i=begin;i<end;++i) {
            const auto& tri=triangles[i];
            node.box.add(tri.a);
            node.box.add(tri.a+tri.e);
            node.box.add(tri.a+tri.f);
            centers.add(tri.center());
        }
        const int index=int(nodes.size());
        nodes.push_back(node);
        if (end-begin<=7) return index;
        const Vec extent=centers.hi-centers.lo;
        const int axis=extent.x>extent.y ? (extent.x>extent.z ? 0 : 2) : (extent.y>extent.z ? 1 : 2);
        const int mid=(begin+end)/2;
        std::nth_element(triangles.begin()+begin,triangles.begin()+mid,triangles.begin()+end,
            [axis](const Tri& a,const Tri& b) { return a.center()[axis]<b.center()[axis]; });
        build(begin,mid);
        nodes[index].right=build(mid,end);
        return index;
    }
public:
    Mesh(const float* source,int n) {
        triangles.reserve(n);
        for (int i=0;i<n;++i) triangles.emplace_back(source+i*13);
        if (n) build(0,n);
    }

    Hit nearest(const Ray& ray,float limit) const {
        Hit result{limit};
        if (nodes.empty()) return result;
        int stack[64], size=1;
        stack[0]=0;
        while (size) {
            const int index=stack[--size];
            const Node& node=nodes[index];
            if (!node.box.hits(ray,result.t)) continue;
            if (node.right>=0) {
                stack[size++]=node.right;
                stack[size++]=index+1;
                continue;
            }
            for (int i=node.begin;i<node.end;++i) {
                const float d=triangles[i].hit(ray,result.t);
                if (d<result.t) result={d,&triangles[i]};
            }
        }
        return result;
    }

    float transmit(const Ray& ray) const {
        if (nodes.empty()) return 1.f;
        float result=1.f;
        int stack[64], size=1;
        stack[0]=0;
        while(size) {
            const int index=stack[--size];
            const Node& node=nodes[index];
            if (!node.box.hits(ray,far_distance)) continue;
            if (node.right>=0) {
                stack[size++]=node.right;
                stack[size++]=index+1;
                continue;
            }
            for (int i=node.begin;i<node.end;++i) {
                const auto& tri=triangles[i];
                if (tri.hit(ray,far_distance)<far_distance) {
                    result*=tri.transmission;
                    if (result<.003f) return 0.f;
                }
            }
        }
        return result;
    }
};

struct World {
    Mesh forest;
    Vec sun;
    bool low_mist;
    bool a2_profile;
    bool wing_shadow;
    World(const float* source,int n,Vec axis,int profile)
        : forest(source,n),sun(axis.unit()),low_mist(profile==1),a2_profile(profile>=2),
          wing_shadow(profile==3) {}
};

std::array<float,3> direct_at_lens(const World& world,const Mesh& bird,Vec eye) {
    const Vec a=world.sun.cross({0,1,0}).unit(), b=world.sun.cross(a);
    constexpr float solar_radius=.00465f;  // 0.2665 degrees
    std::array<float,3> result{};
    constexpr int samples=29;
    for (int k=0;k<samples;++k) {
        const float spread=solar_radius*std::sqrt((k+.5f)/samples), phi=k*2.39996323f;
        const Vec direction=(world.sun+(a*std::cos(phi)+b*std::sin(phi))*spread).unit();
        const Ray ray(eye,direction);
        const float forest=world.forest.transmit(ray), wings=bird.transmit(ray);
        result[0]+=forest;
        result[1]+=forest*wings;
        result[2]+=wings;
    }
    for (float& value:result) value/=samples;
    return result;
}

float fog_density(const World& world,Vec p) {
    const float level=(p.z-4.8f)/5.5f;
    const float drift=.78f+.13f*std::sin(.83f*p.x+.45f*p.z)+.09f*std::sin(.72f*p.y-.37f*p.x);
    if (world.low_mist) {
        const float layer=(p.z-3.7f)/2.65f;
        const float pocket_x=(p.x-.95f)/3.25f, pocket_y=(p.y-2.10f)/4.3f;
        const float pocket_z=(p.z-5.9f)/2.9f;
        const float pocket=std::exp(-.5f*(pocket_x*pocket_x+pocket_y*pocket_y+pocket_z*pocket_z));
        return .004f+.044f*std::exp(-.5f*layer*layer)*drift+.014f*pocket;
    }
    return .058f*std::exp(-.5f*level*level)*drift + .005f;
}

float fog_to_sun(const World& world,Vec p) {
    const float height=std::max(14.f-p.z,0.f);
    if (!world.low_mist) return std::exp(-.023f*height/world.sun.z);
    const float distance=height/world.sun.z;
    constexpr int steps=4;
    const float step=distance/steps;
    float total=0.f;
    for (int i=0;i<steps;++i) {
        total+=fog_density(world,p+world.sun*((i+.5f)*step));
    }
    return std::exp(-total*step);
}

float visibility(const World& world,const Mesh& bird,Vec point) {
    const Ray shadow(point,world.sun);
    const float canopy=world.forest.transmit(shadow);
    return canopy>0 ? canopy*bird.transmit(shadow) : 0.f;
}

// Values are in linear working RGB. Camera scattering and lens glare are separate.
void pixel(const World& world,const Mesh& bird,const Ray& ray,int steps,float glare,float* out) {
    const Hit forest=world.forest.nearest(ray,far_distance);
    const Hit wings=bird.nearest(ray,forest.t);
    const Hit hit=wings.tri ? wings : forest;
    const float cos_angle=std::clamp(ray.d.dot(world.sun),-1.f,1.f);
    const float g=world.a2_profile ? .72f : world.low_mist ? .60f : .68f;
    const float phase=(1-g*g)/std::pow(1+g*g-2*g*cos_angle,1.5f); // 4π absorbed by light exposure
    Vec fog{0,0,0};
    float light_total=0, transmission=1, wing_loss=0;
    const float distance=std::min(hit.t,29.f);
    const float ds=distance/steps;
    for (int step=0;step<steps;++step) {
        const Vec p=ray.o+ray.d*((step+.5f)*ds);
        const float depth=fog_density(world,p)*ds;
        const float loss=1.f-std::exp(-depth);
        const float scattered=transmission*loss*.74f;
        float direct;
        if (world.wing_shadow) {
            const Ray sunlight(p,world.sun);
            const float canopy=world.forest.transmit(sunlight);
            const float wings_clear=canopy>0.f ? bird.transmit(sunlight) : 1.f;
            const float attenuation=canopy>0.f ? fog_to_sun(world,p) : 0.f;
            direct=(canopy*wings_clear)*attenuation;
            wing_loss+=scattered*canopy*(1.f-wings_clear)*attenuation*phase;
        } else {
            const float visible=visibility(world,bird,p);
            direct=visible>0.f ? visible*fog_to_sun(world,p) : 0.f;
        }
        const Vec scattered_sun=world.a2_profile ? Vec{.174f,.293f,.314f}
                                                : world.low_mist ? Vec{.178f,.325f,.345f}
                                                                 : Vec{.133f,.267f,.302f};
        fog=fog+(Vec{.010f,.035f,.043f}+scattered_sun*(direct*phase))*scattered;
        light_total+=scattered*direct*phase;
        transmission*=1.f-loss;
    }
    Vec surface=world.low_mist ? Vec{.015f,.042f,.052f} : Vec{.021f,.051f,.071f};
    if (hit.tri) {
        const Tri& tri=*hit.tri;
        Vec n=tri.n;
        if(n.dot(ray.d)>0) n=n*-1.f;
        const float facing=n.dot(world.sun);
        const Vec to_light=facing>=0 ? n : n*-1.f;
        const float direct=visibility(world,bird,ray.o+ray.d*hit.t+to_light*.003f);
        const float reflected=std::max(facing,0.f)*direct*.92f;
        const float through=std::max(-facing,0.f)*direct*tri.transmission*1.45f;
        surface=tri.color*(.13f+.12f*std::max(n.z,0.f)+reflected+through);
        if ((world.low_mist || world.a2_profile) && tri.transmission>0.f) {
            surface=surface+Vec{tri.color.x*.65f,tri.color.y*.31f,tri.color.z*.08f}*(through+reflected*.47f);
        }
        if (!wings.tri) surface=surface+Vec{.003f,.008f,.010f}*(.60f+.40f*std::max(n.z,0.f));
    } else {
        // Small extended photosphere. Integrate the same lens visibility used by glare.
        surface=surface+Vec{2.1f,1.84f,1.42f}*glare*smooth((cos_angle-.999965f)/.000028f);
    }
    const float off_axis=1.f-cos_angle;
    const float broad=std::exp(-off_axis/.052f), core=std::exp(-off_axis/.0057f);
    const float veil=glare*(world.a2_profile ? .026f*broad+.13f*core
                                          : world.low_mist ? .033f*broad+.19f*core
                                                           : .047f*broad+.25f*core);
    const Vec color=surface*transmission+fog+Vec{1.f,.94f,.79f}*veil;
    out[0]=color.x; out[1]=color.y; out[2]=color.z;
    out[3]=light_total;
    out[4]=wings.tri ? 1.f : 0.f;
    out[5]=world.wing_shadow ? wing_loss : hit.t;
}
}

extern "C" {
void* canopy_create(const float* xyz,int size,const float* sun,int profile) {
    return new World(xyz,size,load(sun),profile);
}

void canopy_destroy(void* ptr) { delete static_cast<World*>(ptr); }

void canopy_probe(void* ptr,const float* bird,int n,const float* eye,float* out) {
    const auto& world=*static_cast<const World*>(ptr);
    const auto illumination=direct_at_lens(world,Mesh(bird,n),load(eye));
    std::copy(illumination.begin(),illumination.end(),out);
}

void canopy_render(void* ptr,const float* bird,int n,const float* camera,int width,int height,
                   float tangent,int steps,float* out,float* metrics) {
    const auto& world=*static_cast<const World*>(ptr);
    const Mesh wings(bird,n);
    const Vec eye=load(camera), right=load(camera+3), up=load(camera+6), forward=load(camera+9);
    const auto direct=direct_at_lens(world,wings,eye);
    std::copy(direct.begin(),direct.end(),metrics);
    std::atomic<int> next{0};
    const auto worker=[&]() {
        for (int y=next.fetch_add(1);y<height;y=next.fetch_add(1)) {
            // Sampling grid has twice as many samples per ASCII cell on each axis.
            // The displayed aspect ratio is 9:16 regardless of the grid shape.
            const float sy=(1.f-(y+.5f)*2.f/height)*tangent;
            for(int x=0;x<width;++x) {
                const float sx=((x+.5f)*2.f/width-1.f)*tangent*(9.f/16.f);
                const Vec d=(forward+right*sx+up*sy).unit();
                pixel(world,wings,Ray(eye,d),steps,direct[1],out+6*(y*width+x));
            }
        }
    };
    const int workers=std::clamp(int(std::thread::hardware_concurrency()),1,10);
    std::vector<std::thread> pool;
    for(int i=1;i<workers;++i) pool.emplace_back(worker);
    worker();
    for(auto& thread:pool) thread.join();
}
}
