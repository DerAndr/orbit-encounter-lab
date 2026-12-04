#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "rk_coeffs.h"

#define HD __host__ __device__
constexpr double AU = 149597870.7;
constexpr double EARTH_RADIUS = 6378.1363 / AU;
constexpr double C_AU_DAY = 299792.458 * 86400 / AU;
constexpr int BODIES = 10, STAGES = 12, FIELDS = BODIES * 3 + 3;

struct Point { double x[6]; };
struct Closest { double squared, day, offset[3]; };
struct Track { Point state; Closest encounter[2]; };

#ifdef ORBIT_COMPENSATED
// Neumaier summation preserves the rounding residual even when the new term is larger.
struct Sum {
    double hi, lo;
    HD void add(double term) {
        double result = hi + term;
        lo += fabs(hi) >= fabs(term) ? (hi - result) + term : (term - result) + hi;
        hi = result;
    }
    HD double value() const { return hi + lo; }
};
#endif

HD inline double dot(const double* u, const double* v) {
    return u[0]*v[0]+u[1]*v[1]+u[2]*v[2];
}

HD void derivative(const Point& y, const double* bodies, const double* mu, Point& out) {
    for (int k=0;k<3;++k) { out.x[k] = y.x[k+3]; out.x[k+3] = 0; }
    for (int b=0;b<BODIES;++b) {
        double d[3];
        for (int k=0;k<3;++k) d[k] = y.x[k] - bodies[b*3+k];
        double d2 = dot(d,d);
        // Uniform interior field only continues tracks after a surface crossing.
        if (b==3 && d2 < EARTH_RADIUS*EARTH_RADIUS) d2=EARTH_RADIUS*EARTH_RADIUS;
        double inv = 1.0/sqrt(d2), factor = mu[b]*inv*inv*inv;
        for (int k=0;k<3;++k) out.x[k+3] -= factor*d[k];
        if (b==0) {
            double v[3];
            for (int k=0;k<3;++k) v[k]=y.x[k+3]-bodies[30+k];
            double radial = 4*mu[0]*inv-dot(v,v), velocity = 4*dot(d,v);
            for (int k=0;k<3;++k)
                out.x[k+3] += factor/(C_AU_DAY*C_AU_DAY)*(radial*d[k]+velocity*v[k]);
        }
    }
}

HD void step(Point& y, double h, const double* stages, const double* mu, Point& remainder) {
    Point deriv[STAGES], stage;
    #include "rk_steps.h"
}

#ifdef ORBIT_LEGACY_ENCOUNTERS
HD void encounter(const Point& start, const Point& end, const double* earth,
                  double day, double h, Closest& best) {
    double r[3], v[3], r1[3], v1[3], a[3], b[3];
    for (int k=0;k<3;++k) {
        r[k]=start.x[k]-earth[k]; v[k]=(start.x[k+3]-earth[k+3])*h;
        r1[k]=end.x[k]-earth[k+6]; v1[k]=(end.x[k+3]-earth[k+9])*h;
        a[k]=3*(r1[k]-r[k])-2*v[k]-v1[k]; b[k]=2*(r[k]-r1[k])+v[k]+v1[k];
    }
    double u = dot(r,r) < dot(r1,r1) ? 0 : 1;
    if (dot(r,v)<0 && dot(r1,v1)>0) {
        double lo=0, hi=1;
        for (int j=0;j<35;++j) {
            u=.5*(lo+hi); double f=0;
            for (int k=0;k<3;++k)
                f+=(r[k]+u*(v[k]+u*(a[k]+u*b[k])))*(v[k]+u*(2*a[k]+3*u*b[k]));
            if (f<0) lo=u; else hi=u;
        }
    }
    double near[3];
    for (int k=0;k<3;++k) near[k]=r[k]+u*(v[k]+u*(a[k]+u*b[k]));
    double d2=dot(near,near);
    if (d2 < best.squared) {
        best.squared=d2; best.day=day+u*h;
        for (int k=0;k<3;++k) best.offset[k]=near[k];
    }
}
#else
#include "encounter_cubic.h"
#endif

struct Grid { const double *t,*stages,*earth,*mu; const int* window; };
HD void advance(Track& track, const Grid& g, int begin, int end, Point& remainder) {
    for (int i=begin;i<end;++i) {
        Point previous=track.state;
        double h=g.t[i+1]-g.t[i];
        step(track.state,h,g.stages+(size_t)i*STAGES*FIELDS,g.mu,remainder);
        int target=g.window[i];
        if(target>=0) encounter(previous,track.state,g.earth+i*6,g.t[i],h,track.encounter[target]);
    }
}
__global__ void advance_gpu(Track* tracks, int n, Grid grid, int start, int end, Point* residuals) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) {
        Track value=tracks[i];
        Point remainder{};
#ifdef ORBIT_COMPENSATED
        if (start) remainder=residuals[i];
#endif
        advance(value,grid,start,end,remainder);
        tracks[i]=value;
#ifdef ORBIT_COMPENSATED
        residuals[i]=remainder;
#endif
    }
}

#define API extern "C" __declspec(dllexport)
API int orbit_flags() {
    int flags=0;
#ifdef ORBIT_COMPENSATED
    flags|=1;
#endif
#ifndef ORBIT_LEGACY_ENCOUNTERS
    flags|=2;
#endif
    return flags;
}
static Grid device={};
static int count=0;
static char error[512]={};
API const char* last_error() { return error; }
static int check(cudaError_t status) {
    if(status==cudaSuccess) return 0;
    snprintf(error,sizeof(error),"%s",cudaGetErrorString(status)); return 1;
}
template<class T> int upload(const T*& dst, const T* src, size_t n) {
    T* p=nullptr;
    if(check(cudaMalloc(&p,n*sizeof(T)))) return 1;
    dst=p; return check(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));
}
API void release_grid() {
    cudaFree((void*)device.t); cudaFree((void*)device.stages); cudaFree((void*)device.earth);
    cudaFree((void*)device.mu); cudaFree((void*)device.window); device={}; count=0;
}
API int set_grid(int n,const double* t,const double* s,const double* e,const double* m,const int* w) {
    release_grid(); count=n;
    return upload(device.t,t,n+1)||upload(device.stages,s,(size_t)n*STAGES*FIELDS)||
           upload(device.earth,e,(n+1)*6)||upload(device.mu,m,BODIES)||upload(device.window,w,n);
}
API int run_gpu(Track* host,int n) {
    Track *p=nullptr;
    Point *residuals=nullptr;
    if(check(cudaMalloc(&p,n*sizeof(Track)))) return 1;
    int err=check(cudaMemcpy(p,host,n*sizeof(Track),cudaMemcpyHostToDevice));
#ifdef ORBIT_COMPENSATED
    if(!err) err=check(cudaMalloc(&residuals,n*sizeof(Point)));
#endif
    for(int i=0;!err && i<count;i+=32) {
        advance_gpu<<<(n+63)/64,64>>>(p,n,device,i,i+32<count?i+32:count,residuals);
        err=check(cudaGetLastError());
    }
    if(!err) err=check(cudaMemcpy(host,p,n*sizeof(Track),cudaMemcpyDeviceToHost));
    if(residuals) cudaFree(residuals);
    cudaFree(p); return err;
}
API void run_cpu(Track* host,int n,int count,const double* t,const double* s,
                 const double* e,const double* m,const int* w) {
    Grid g={t,s,e,m,w};
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;++i) {
        Point remainder{};
        advance(host[i],g,0,count,remainder);
    }
}
