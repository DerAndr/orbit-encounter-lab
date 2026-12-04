/* One test particle, barycentric IAS15/ASSIST. The public Earth J2 radius
 * in Apophis #220 Horizons metadata is one astronomical unit. */
#include "assist.h"
#include "forces.h"
#include <math.h>

static __typeof__(assist_additional_forces)* assist_forces;
static __typeof__(assist_all_ephem)* get_body;

void bind_gate(void* forces, void* ephemeris) {
    assist_forces=forces;
    get_body=ephemeris;
}

void gate_layout(size_t* sizes) {
    size_t v[] = {offsetof(struct reb_simulation,t),offsetof(struct reb_simulation,particles),
        offsetof(struct reb_simulation,extras),offsetof(struct reb_simulation,additional_forces),
        offsetof(struct reb_particle,x),offsetof(struct assist_extras,ephem),
        offsetof(struct assist_extras,ephem_cache),offsetof(struct assist_extras,forces),
        offsetof(struct assist_ephem,jd_ref),offsetof(struct assist_ephem,J2E),
        offsetof(struct assist_ephem,Re_eq),offsetof(struct reb_particle,ax)};
    for (unsigned i=0;i<sizeof(v)/sizeof(*v);++i) sizes[i]=v[i];
}

static void gated(struct reb_simulation* sim, int pole_of_date) {
    struct assist_extras* assist=sim->extras;
    const int original=assist->forces;
    if (!(original & ASSIST_FORCE_EARTH_HARMONICS)) {
        assist_forces(sim);
        return;
    }
    double v[10];
    if (get_body(assist->ephem,assist->ephem_cache,ASSIST_BODY_EARTH,sim->t,
                 v,v+1,v+2,v+3,v+4,v+5,v+6,v+7,v+8,v+9)!=ASSIST_SUCCESS) {
        sim->status=REB_STATUS_GENERIC_ERROR;
        return;
    }
    struct reb_particle* p=sim->particles;
    const double x=p->x-v[1],y=p->y-v[2],z=p->z-v[3];
    const double r2=x*x+y*y+z*z;
    if (r2>1. || pole_of_date) assist->forces &= ~ASSIST_FORCE_EARTH_HARMONICS;
    assist_forces(sim);
    assist->forces=original;
    if (pole_of_date && r2<=1.) {
        const struct assist_ephem* ep=assist->ephem;
        const double T=(sim->t+(ep->jd_ref-2451545.))/36525.;
        const double rad=0.017453292519943295769;
        const double ra=-.641*T*rad, dec=(90.-.557*T)*rad;
        const double nx=cos(dec)*cos(ra), ny=cos(dec)*sin(ra), nz=sin(dec);
        const double rn=nx*x+ny*y+nz*z;
        const double q=5.*rn*rn/r2-1.;
        const double scale=1.5*v[0]*ep->J2E*ep->Re_eq*ep->Re_eq/(r2*r2*sqrt(r2));
        p->ax+=scale*(q*x-2.*rn*nx);
        p->ay+=scale*(q*y-2.*rn*ny);
        p->az+=scale*(q*z-2.*rn*nz);
    }
}

static void fixed_gate(struct reb_simulation* sim) { gated(sim,0); }
static void dated_gate(struct reb_simulation* sim) { gated(sim,1); }

int install_gate(struct reb_simulation* sim,int pole_of_date) {
    struct assist_extras* assist=sim->extras;
    if (!assist || sim->N!=1 || sim->N_var || assist->geocentric ||
        sim->additional_forces!=assist_forces || !get_body) return 1;
    sim->additional_forces=pole_of_date ? dated_gate : fixed_gate;
    return 0;
}
