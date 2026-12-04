/* Fourteen-stage left Gauss-Radau collocation on accelerations. */
#include "rebound.h"
#include "assist.h"
#include "spk.h"
#include <float.h>
#include <math.h>

enum { S = 14 };

/* ASSIST keys its cache by offset alone. On changing its JD reference,
   discard old offsets before the force callback can observe the new epoch. */
void radau_rebase_ephemeris(struct assist_extras *extra, double epoch) {
    if (extra->ephem->jd_ref == epoch) return;
    struct assist_ephem_cache *cache = extra->ephem_cache;
    if (cache) {
        int bodies = ASSIST_BODY_NPLANETS;
        if (extra->ephem->spk_asteroids) bodies += extra->ephem->spk_asteroids->num;
        for (int i=0; i<7*bodies; i++) cache->t[i] = -1e306;
    }
    extra->ephem->jd_ref = epoch;
}

static int acceleration(struct reb_simulation *s, double t, const long double q[3],
                        const long double v[3], double a[3]) {
    struct reb_particle *p = s->particles;
    s->t=t;
    p->x=q[0]; p->y=q[1]; p->z=q[2];
    p->vx=v[0]; p->vy=v[1]; p->vz=v[2];
    p->ax=p->ay=p->az=0.;
    s->additional_forces(s);
    a[0]=p->ax; a[1]=p->ay; a[2]=p->az;
    return s->status<=0 && isfinite(a[0]) && isfinite(a[1]) && isfinite(a[2]);
}

/* The last row of A and B contains endpoint integration weights.
   No step is committed until the stage residual meets the stated tolerance. */
int radau_step(struct reb_simulation *s, double t, double h, long double y[6],
               const double nodes[S], const double A[S+1][S], const double B[S+1][S],
               double acc[S][3], double *relative_change, int *rhs_calls) {
    double latest[S][3],initial[3];
    *rhs_calls=1;
    if (!acceleration(s,t,y,y+3,initial)) return -1;
    for(int i=0;i<S;i++) for(int k=0;k<3;k++) acc[i][k]=initial[k];
    for(int iter=1;iter<=40;iter++){
        double delta=0.,scale=0.;
        for(int i=1;i<S;i++){
            long double q[3],v[3];
            for(int k=0;k<3;k++){
                long double ai=0.,bi=0.;
                for(int j=0;j<S;j++){
                    ai+=(long double)A[i][j]*acc[j][k];
                    bi+=(long double)B[i][j]*acc[j][k];
                }
                q[k]=y[k]+(long double)h*(nodes[i]*y[3+k]+h*bi);
                v[k]=y[k+3]+(long double)h*ai;
            }
            ++*rhs_calls;
            if (!acceleration(s,t+h*nodes[i],q,v,latest[i])) return -1;
            for(int k=0;k<3;k++){
                double d=fabs(latest[i][k]-acc[i][k]),a=fabs(latest[i][k]);
                if(d>delta) delta=d;
                if(a>scale) scale=a;
            }
        }
        for(int i=1;i<S;i++) for(int k=0;k<3;k++) acc[i][k]=latest[i][k];
        *relative_change=scale>0.?delta/scale:delta;
        if(*relative_change<=32.*DBL_EPSILON){
            for(int k=0;k<3;k++){
                long double ai=0.,bi=0.;
                for(int j=0;j<S;j++){
                    ai+=(long double)A[S][j]*acc[j][k];
                    bi+=(long double)B[S][j]*acc[j][k];
                }
                y[k]+=(long double)h*(y[k+3]+h*bi);
                y[k+3]+=(long double)h*ai;
            }
            return iter;
        }
    }
    return -40;
}
