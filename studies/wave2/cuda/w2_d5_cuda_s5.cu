#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cuda_runtime.h>
#include <omp.h>

#define HD __host__ __device__
#define API extern "C" __declspec(dllexport)

constexpr double AU = 149597870.7;
constexpr double EARTH_RADIUS_KM = 6378.1363;
constexpr double EARTH_RADIUS = EARTH_RADIUS_KM / AU;
constexpr double C_AU_DAY = 299792.458 * 86400.0 / AU;
constexpr double J2E = 1.08262545e-3;
constexpr double DEG2RAD = 0.017453292519943295769;
constexpr double SUBSTEP_TRIGGER_RADII = 4.0;
constexpr double SUBSTEP_TRIGGER_AU = SUBSTEP_TRIGGER_RADII * EARTH_RADIUS;
constexpr int BODIES = 10;
constexpr int STAGES = 12;
constexpr int FIELDS = BODIES * 3 + 3;

// ============================================================================
// Feature 1: Two-part FP64 time with re-anchoring
// ============================================================================
struct SplitTime {
    double ref_jd;    // Reference epoch on an exact 2^-16 day grid
    double offset_d;  // Local offset in days, |offset_d| < 2^-16
};

HD inline SplitTime split_canonicalize(SplitTime t) {
    // Shift exact 2^-16 day chunks (~1.32 s) into ref_jd so |offset_d| < 2^-16 d.
    // Since |ref_jd| ~ 2.46e6 < 2^22 (ULP = 2^-31 d), adding multiples of 2^-16 d
    // to ref_jd and subtracting from offset_d is 100% bit-exact in IEEE-754 FP64.
    if (fabs(t.offset_d) >= (1.0 / 65536.0)) {
        double chunks = trunc(t.offset_d * 65536.0);
        double shift = chunks / 65536.0;
        t.ref_jd += shift;
        t.offset_d -= shift;
    }
    return t;
}

HD inline SplitTime split_from_jd(double jd) {
    double q = trunc(jd * 65536.0) / 65536.0;
    return SplitTime{q, jd - q};
}

HD inline SplitTime split_add(SplitTime t, double dt) {
    t.offset_d += dt;
    return split_canonicalize(t);
}

HD inline double split_diff(SplitTime b, SplitTime a) {
    return (b.ref_jd - a.ref_jd) + (b.offset_d - a.offset_d);
}

HD inline double split_to_jd(SplitTime t) {
    return t.ref_jd + t.offset_d;
}

// ============================================================================
// Neumaier compensated summation & state types
// ============================================================================
struct Sum {
    double hi, lo;
    HD inline void add(double term) {
        double result = hi + term;
        lo += fabs(hi) >= fabs(term) ? (hi - result) + term : (term - result) + hi;
        hi = result;
    }
    HD inline double value() const { return hi + lo; }
};

struct Point { double x[6]; };
struct ClosestSplit { double squared; SplitTime t; double offset[3]; };
struct TrackSplit { Point state; ClosestSplit encounter[2]; };

HD inline double dot3(const double* u, const double* v) {
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
}

// ============================================================================
// Ephemeris cubic Hermite evaluator using SplitTime (zero J2000 cancellation)
// ============================================================================
struct EphemTable {
    int n_eph;
    double t0;
    double dt;
    const double* pos; // [n_eph * 10 * 3]
    const double* vel; // [n_eph * 10 * 3]
    const double* mu;  // [10]
};

HD inline void ephem_index_u(const EphemTable& eph, SplitTime t, int& ix, double& u) {
    double dt_from_t0 = (t.ref_jd - eph.t0) + t.offset_d;
    double pos = dt_from_t0 / eph.dt;
    int i = (int)floor(pos);
    if (i < 0) i = 0;
    if (i > eph.n_eph - 2) i = eph.n_eph - 2;
    ix = i;
    double node_jd = eph.t0 + (double)i * eph.dt;
    u = ((t.ref_jd - node_jd) + t.offset_d) / eph.dt;
}

HD void ephem_eval_stage(const EphemTable& eph, SplitTime t, double* out_stage) {
    int ix;
    double u;
    ephem_index_u(eph, t, ix, u);
    const double h = eph.dt;
    const double u2 = u * u, u3 = u2 * u;
    const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 = (u3 - 2.0 * u2 + u) * h;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 = (u3 - u2) * h;

    const double* p0 = eph.pos + (size_t)ix * 30;
    const double* p1 = p0 + 30;
    const double* v0 = eph.vel + (size_t)ix * 30;
    const double* v1 = v0 + 30;
    for (int c = 0; c < 30; ++c) {
        out_stage[c] = h00 * p0[c] + h10 * v0[c] + h01 * p1[c] + h11 * v1[c];
    }
    // Sun velocity at out_stage[30..32]
    const double dh00 = (6.0 * u2 - 6.0 * u) / h;
    const double dh10 = 3.0 * u2 - 4.0 * u + 1.0;
    const double dh01 = (-6.0 * u2 + 6.0 * u) / h;
    const double dh11 = 3.0 * u2 - 2.0 * u;
    for (int k = 0; k < 3; ++k) {
        out_stage[30 + k] = dh00 * p0[k] + dh10 * v0[k] + dh01 * p1[k] + dh11 * v1[k];
    }
}

HD void ephem_eval_earth(const EphemTable& eph, SplitTime t, double* out_earth6) {
    int ix;
    double u;
    ephem_index_u(eph, t, ix, u);
    const double h = eph.dt;
    const double u2 = u * u, u3 = u2 * u;
    const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 = (u3 - 2.0 * u2 + u) * h;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 = (u3 - u2) * h;
    const double dh00 = (6.0 * u2 - 6.0 * u) / h;
    const double dh10 = 3.0 * u2 - 4.0 * u + 1.0;
    const double dh01 = (-6.0 * u2 + 6.0 * u) / h;
    const double dh11 = 3.0 * u2 - 2.0 * u;

    const double* p0 = eph.pos + (size_t)ix * 30 + 9; // body 3 = Earth
    const double* p1 = p0 + 30;
    const double* v0 = eph.vel + (size_t)ix * 30 + 9;
    const double* v1 = v0 + 30;
    for (int k = 0; k < 3; ++k) {
        out_earth6[k]     = h00 * p0[k] + h10 * v0[k] + h01 * p1[k] + h11 * v1[k];
        out_earth6[3 + k] = dh00 * p0[k] + dh10 * v0[k] + dh01 * p1[k] + dh11 * v1[k];
    }
}

// ============================================================================
// Cubic Hermite minimum distance locator (adapted from encounter_cubic.h)
// ============================================================================
struct RelativeCubicSplit {
    double r[3], v[3], a[3], b[3];
    HD void record(double u, SplitTime t_start, double h, ClosestSplit& best) const {
        double p[3];
        for (int k = 0; k < 3; ++k) p[k] = r[k] + u * (v[k] + u * (a[k] + u * b[k]));
        double d2 = dot3(p, p);
        if (d2 < best.squared) {
            best.squared = d2;
            best.t = split_add(t_start, u * h);
            for (int k = 0; k < 3; ++k) best.offset[k] = p[k];
        }
    }
};

struct RadialInterval { double lo, hi, c[6]; };

HD inline int variations(const double* c) {
    int last = 0, changes = 0;
    for (int i = 0; i < 6; ++i) {
        int sign = (c[i] > 0.0) - (c[i] < 0.0);
        if (sign) {
            changes += (last != 0 && sign != last);
            last = sign;
        }
    }
    return changes;
}

HD inline void halve(const RadialInterval& node, RadialInterval& left, RadialInterval& right) {
    double row[6];
    for (int i = 0; i < 6; ++i) row[i] = node.c[i];
    left.lo = node.lo;
    right.hi = node.hi;
    left.hi = right.lo = (node.lo + node.hi) * 0.5;
    for (int j = 0; j < 6; ++j) {
        left.c[j] = row[0];
        right.c[5 - j] = row[5 - j];
        for (int i = 0; i < 5 - j; ++i) row[i] = 0.5 * (row[i] + row[i + 1]);
    }
}

HD void encounter_split(const Point& start, const Point& end, const double* earth12,
                        SplitTime t_start, double h, ClosestSplit& best) {
    RelativeCubicSplit curve;
    double p[4][3], d[3][3], lower2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        p[0][k] = curve.r[k] = start.x[k] - earth12[k];
        p[3][k] = end.x[k] - earth12[k + 6];
        d[0][k] = curve.v[k] = (start.x[k + 3] - earth12[k + 3]) * h;
        d[2][k] = (end.x[k + 3] - earth12[k + 9]) * h;
        p[1][k] = p[0][k] + d[0][k] / 3.0;
        p[2][k] = p[3][k] - d[2][k] / 3.0;
        double delta = p[3][k] - p[0][k];
        d[1][k] = 3.0 * delta - d[0][k] - d[2][k];
        curve.a[k] = d[1][k] - d[0][k];
        curve.b[k] = d[0][k] + d[2][k] - 2.0 * delta;
        double low = fmin(fmin(p[0][k], p[1][k]), fmin(p[2][k], p[3][k]));
        double high = fmax(fmax(p[0][k], p[1][k]), fmax(p[2][k], p[3][k]));
        double gap = fmax(0.0, fmax(low, -high));
        lower2 += gap * gap;
    }
    if (lower2 > best.squared * (1.0 + 3e-14)) return;
    for (int i = 0; i <= 3; i += 3) {
        double d2 = dot3(p[i], p[i]);
        if (d2 < best.squared) {
            best.squared = d2;
            best.t = (i == 0) ? t_start : split_add(t_start, h);
            for (int k = 0; k < 3; ++k) best.offset[k] = p[i][k];
        }
    }
    RadialInterval root{0.0, 1.0, {}};
    root.c[0] = dot3(p[0], d[0]);
    root.c[1] = (2.0 * dot3(p[0], d[1]) + 3.0 * dot3(p[1], d[0])) / 5.0;
    root.c[2] = (dot3(p[0], d[2]) + 6.0 * dot3(p[1], d[1]) + 3.0 * dot3(p[2], d[0])) / 10.0;
    root.c[3] = (3.0 * dot3(p[1], d[2]) + 6.0 * dot3(p[2], d[1]) + dot3(p[3], d[0])) / 10.0;
    root.c[4] = (3.0 * dot3(p[2], d[2]) + 2.0 * dot3(p[3], d[1])) / 5.0;
    root.c[5] = dot3(p[3], d[2]);
    if (!variations(root.c)) return;

    RadialInterval pending[6];
    int n = 1;
    pending[0] = root;
    while (n) {
        RadialInterval node = pending[--n];
        int changes = variations(node.c);
        if (changes == 1 && node.c[0] != 0.0 && node.c[5] != 0.0) {
            if (node.c[0] > 0.0) continue;
            double lo = node.lo, hi = node.hi;
            for (int j = 0; j < 46; ++j) {
                double u = (lo + hi) * 0.5, radial = 0.0;
                for (int k = 0; k < 3; ++k) {
                    double x = curve.r[k] + u * (curve.v[k] + u * (curve.a[k] + u * curve.b[k]));
                    radial += x * (curve.v[k] + u * (2.0 * curve.a[k] + 3.0 * u * curve.b[k]));
                }
                if (radial < 0.0) lo = u; else hi = u;
            }
            curve.record((lo + hi) * 0.5, t_start, h, best);
        } else if (node.hi - node.lo < 1.5e-14) {
            curve.record((node.lo + node.hi) * 0.5, t_start, h, best);
        } else {
            RadialInterval left, right;
            halve(node, left, right);
            if (left.c[5] == 0.0) curve.record(left.hi, t_start, h, best);
            if (variations(right.c)) pending[n++] = right;
            if (variations(left.c)) pending[n++] = left;
        }
    }
}

// ============================================================================
// Force evaluation: 10-body Newtonian + Sun 1PN GR + optional Pole-of-Date Earth J2
// ============================================================================
HD void derivative(const Point& y, const double* bodies, const double* mu,
                   SplitTime t_stage, bool with_earth_j2, Point& out) {
    for (int k = 0; k < 3; ++k) {
        out.x[k] = y.x[k + 3];
        out.x[k + 3] = 0.0;
    }
    for (int b = 0; b < BODIES; ++b) {
        double d[3];
        for (int k = 0; k < 3; ++k) d[k] = y.x[k] - bodies[b * 3 + k];
        double d2 = dot3(d, d);
        if (b == 3 && d2 < EARTH_RADIUS * EARTH_RADIUS) {
            d2 = EARTH_RADIUS * EARTH_RADIUS;
        }
        double inv = 1.0 / sqrt(d2);
        double factor = mu[b] * inv * inv * inv;
        for (int k = 0; k < 3; ++k) out.x[k + 3] -= factor * d[k];
        if (b == 0) {
            double v[3];
            for (int k = 0; k < 3; ++k) v[k] = y.x[k + 3] - bodies[30 + k];
            double radial = 4.0 * mu[0] * inv - dot3(v, v);
            double velocity = 4.0 * dot3(d, v);
            double inv_c2 = 1.0 / (C_AU_DAY * C_AU_DAY);
            for (int k = 0; k < 3; ++k) {
                out.x[k + 3] += factor * inv_c2 * (radial * d[k] + velocity * v[k]);
            }
        } else if (b == 3 && with_earth_j2 && d2 <= 1.0) {
            // IAU_EARTH pole-of-date quadrupole (matching apophis_forces_gate.c)
            double T = ((t_stage.ref_jd - 2451545.0) + t_stage.offset_d) / 36525.0;
            double ra = -0.641 * T * DEG2RAD;
            double dec = (90.0 - 0.557 * T) * DEG2RAD;
            double cd = cos(dec);
            double nx = cd * cos(ra), ny = cd * sin(ra), nz = sin(dec);
            double rn = nx * d[0] + ny * d[1] + nz * d[2];
            double q = 5.0 * rn * rn / d2 - 1.0;
            double scale = 1.5 * mu[3] * J2E * EARTH_RADIUS * EARTH_RADIUS / (d2 * d2 * sqrt(d2));
            out.x[3] += scale * (q * d[0] - 2.0 * rn * nx);
            out.x[4] += scale * (q * d[1] - 2.0 * rn * ny);
            out.x[5] += scale * (q * d[2] - 2.0 * rn * nz);
        }
    }
}

// ============================================================================
// DOP853 12-stage step with Neumaier compensated state update
// ============================================================================
HD inline double get_c(int s) {
    constexpr double C_COEFF[12] = {
        0.0, 0.05260015195876773, 0.0789002279381516, 0.1183503419072274,
        0.2816496580927726, 0.3333333333333333, 0.25, 0.3076923076923077,
        0.6512820512820513, 0.6, 0.8571428571428571, 1.0
    };
    return C_COEFF[s];
}

template <bool USE_PRECOMPUTED_STAGES>
HD void dop853_step(Point& y, SplitTime t, double h,
                    const double* stages, const EphemTable& eph,
                    const double* mu, bool with_j2, Point& remainder) {
    Point deriv[STAGES], stage;

    auto get_stage_ptr = [&](int s, double* buf) -> const double* {
        if constexpr (USE_PRECOMPUTED_STAGES) {
            (void)buf;
            return stages + s * FIELDS;
        } else {
            ephem_eval_stage(eph, split_add(t, get_c(s) * h), buf);
            return buf;
        }
    };

    double local_stage[USE_PRECOMPUTED_STAGES ? 1 : FIELDS];

    // Stage 0
    derivative(y, get_stage_ptr(0, local_stage), mu, t, with_j2, deriv[0]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.05260015195876773) * deriv[0].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 1
    derivative(stage, get_stage_ptr(1, local_stage), mu, split_add(t, get_c(1) * h), with_j2, deriv[1]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.0197250569845379) * deriv[0].x[k]);
        inc.add((0.059175170953613701) * deriv[1].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 2
    derivative(stage, get_stage_ptr(2, local_stage), mu, split_add(t, get_c(2) * h), with_j2, deriv[2]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.029587585476806851) * deriv[0].x[k]);
        inc.add((0.088762756430420545) * deriv[2].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 3
    derivative(stage, get_stage_ptr(3, local_stage), mu, split_add(t, get_c(3) * h), with_j2, deriv[3]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.24136513415926669) * deriv[0].x[k]);
        inc.add((-0.88454947932828609) * deriv[2].x[k]);
        inc.add((0.92483400326179199) * deriv[3].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 4
    derivative(stage, get_stage_ptr(4, local_stage), mu, split_add(t, get_c(4) * h), with_j2, deriv[4]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.037037037037037035) * deriv[0].x[k]);
        inc.add((0.17082860872947386) * deriv[3].x[k]);
        inc.add((0.12546768756682242) * deriv[4].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 5
    derivative(stage, get_stage_ptr(5, local_stage), mu, split_add(t, get_c(5) * h), with_j2, deriv[5]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.037109375) * deriv[0].x[k]);
        inc.add((0.17025221101954405) * deriv[3].x[k]);
        inc.add((0.060216538980455959) * deriv[4].x[k]);
        inc.add((-0.017578125) * deriv[5].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 6
    derivative(stage, get_stage_ptr(6, local_stage), mu, split_add(t, get_c(6) * h), with_j2, deriv[6]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.037092000118504789) * deriv[0].x[k]);
        inc.add((0.17038392571223998) * deriv[3].x[k]);
        inc.add((0.10726203044637328) * deriv[4].x[k]);
        inc.add((-0.015319437748624402) * deriv[5].x[k]);
        inc.add((0.0082737891638140233) * deriv[6].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 7
    derivative(stage, get_stage_ptr(7, local_stage), mu, split_add(t, get_c(7) * h), with_j2, deriv[7]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.62411095871607569) * deriv[0].x[k]);
        inc.add((-3.3608926294469414) * deriv[3].x[k]);
        inc.add((-0.86821934684172597) * deriv[4].x[k]);
        inc.add((27.59209969944671) * deriv[5].x[k]);
        inc.add((20.154067550477894) * deriv[6].x[k]);
        inc.add((-43.489884181069961) * deriv[7].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 8
    derivative(stage, get_stage_ptr(8, local_stage), mu, split_add(t, get_c(8) * h), with_j2, deriv[8]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.47766253643826434) * deriv[0].x[k]);
        inc.add((-2.4881146199716677) * deriv[3].x[k]);
        inc.add((-0.59029082683684297) * deriv[4].x[k]);
        inc.add((21.230051448181193) * deriv[5].x[k]);
        inc.add((15.279233632882423) * deriv[6].x[k]);
        inc.add((-33.288210968984863) * deriv[7].x[k]);
        inc.add((-0.020331201708508627) * deriv[8].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 9
    derivative(stage, get_stage_ptr(9, local_stage), mu, split_add(t, get_c(9) * h), with_j2, deriv[9]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((-0.9371424300859873) * deriv[0].x[k]);
        inc.add((5.1863724288440638) * deriv[3].x[k]);
        inc.add((1.0914373489967295) * deriv[4].x[k]);
        inc.add((-8.1497870107469268) * deriv[5].x[k]);
        inc.add((-18.520065659996959) * deriv[6].x[k]);
        inc.add((22.739487099350505) * deriv[7].x[k]);
        inc.add((2.4936055526796523) * deriv[8].x[k]);
        inc.add((-3.0467644718982196) * deriv[9].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 10
    derivative(stage, get_stage_ptr(10, local_stage), mu, split_add(t, get_c(10) * h), with_j2, deriv[10]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((2.273310147516538) * deriv[0].x[k]);
        inc.add((-10.534495466737249) * deriv[3].x[k]);
        inc.add((-2.0008720582248625) * deriv[4].x[k]);
        inc.add((-17.958931863118799) * deriv[5].x[k]);
        inc.add((27.94888452941996) * deriv[6].x[k]);
        inc.add((-2.8589982771350235) * deriv[7].x[k]);
        inc.add((-8.8728569335306293) * deriv[8].x[k]);
        inc.add((12.360567175794303) * deriv[9].x[k]);
        inc.add((0.64339274601576357) * deriv[10].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        stage.x[k] = y.x[k] + delta;
    }
    // Stage 11 & final state update
    derivative(stage, get_stage_ptr(11, local_stage), mu, split_add(t, h), with_j2, deriv[11]);
    for (int k = 0; k < 6; ++k) {
        Sum inc{0.0, 0.0};
        inc.add((0.054293734116568765) * deriv[0].x[k]);
        inc.add((4.4503128927524092) * deriv[5].x[k]);
        inc.add((1.8915178993145003) * deriv[6].x[k]);
        inc.add((-5.8012039600105849) * deriv[7].x[k]);
        inc.add((0.3111643669578199) * deriv[8].x[k]);
        inc.add((-0.15216094966251609) * deriv[9].x[k]);
        inc.add((0.20136540080403034) * deriv[10].x[k]);
        inc.add((0.044710615727772587) * deriv[11].x[k]);
        double delta = h * inc.value() + remainder.x[k];
        Sum state{y.x[k], 0.0};
        state.add(delta);
        y.x[k] = state.hi;
        remainder.x[k] = state.lo;
    }
}

// ============================================================================
// Grid & adaptive close-encounter propagation (shared by CPU & GPU)
// ============================================================================
struct SplitGrid {
    int n_steps;
    const double* t_ref;
    const double* t_off;
    const double* stages;
    const int* window;
};

HD inline void earth_from_stage(const double* stage, double* earth3) {
    earth3[0] = stage[9];
    earth3[1] = stage[10];
    earth3[2] = stage[11];
}

HD void advance_track(TrackSplit& track, const SplitGrid& g, const EphemTable& eph,
                      int begin, int end, bool adaptive_substep, bool with_j2,
                      Point& remainder) {
    for (int i = begin; i < end; ++i) {
        SplitTime t_i{g.t_ref[i], g.t_off[i]};
        SplitTime t_next{g.t_ref[i + 1], g.t_off[i + 1]};
        double h = split_diff(t_next, t_i);
        int target = g.window[i];

        int n_sub = 1;
        if (adaptive_substep && target >= 0) {
            const double* st0 = g.stages + (size_t)i * STAGES * FIELDS;
            double d0[3];
            for (int k = 0; k < 3; ++k) d0[k] = track.state.x[k] - st0[9 + k];
            double r0_sq = dot3(d0, d0);
            // Also check linear inward motion over h so high-speed grazers trigger cleanly
            if (r0_sq <= SUBSTEP_TRIGGER_AU * SUBSTEP_TRIGGER_AU * 4.0) {
                double e0[6];
                ephem_eval_earth(eph, t_i, e0);
                double rv = 0.0, vv = 0.0;
                for (int k = 0; k < 3; ++k) {
                    double dv = track.state.x[3 + k] - e0[3 + k];
                    rv += d0[k] * dv;
                    vv += dv * dv;
                }
                double u_lin = (vv > 0.0) ? fmin(1.0, fmax(0.0, -rv / (vv * h))) : 0.0;
                double r_est = sqrt(fmax(0.0, r0_sq + 2.0 * u_lin * h * rv + (u_lin * h) * (u_lin * h) * vv));
                if (r_est <= SUBSTEP_TRIGGER_AU) {
                    double frac = fmax(r_est / SUBSTEP_TRIGGER_AU, 0.125);
                    double h_target = 0.00025 * frac;
                    n_sub = (int)ceil(h / h_target);
                    if (n_sub < 16) n_sub = 16;
                    if (n_sub > 64) n_sub = 64;
                }
            }
        }

        if (n_sub == 1) {
            Point previous = track.state;
            dop853_step<true>(track.state, t_i, h,
                              g.stages + (size_t)i * STAGES * FIELDS,
                              eph, eph.mu, with_j2, remainder);
            if (target >= 0) {
                double earth12[12];
                ephem_eval_earth(eph, t_i, earth12);
                ephem_eval_earth(eph, t_next, earth12 + 6);
                encounter_split(previous, track.state, earth12, t_i, h, track.encounter[target]);
            }
        } else {
            double h_sub = h / (double)n_sub;
            SplitTime t_sub = t_i;
            double earth12[12];
            ephem_eval_earth(eph, t_sub, earth12);
            for (int s = 0; s < n_sub; ++s) {
                Point previous = track.state;
                SplitTime t_sub_next = (s == n_sub - 1) ? t_next : split_add(t_sub, h_sub);
                double step_h = split_diff(t_sub_next, t_sub);
                dop853_step<false>(track.state, t_sub, step_h,
                                   nullptr, eph, eph.mu, with_j2, remainder);
                ephem_eval_earth(eph, t_sub_next, earth12 + 6);
                encounter_split(previous, track.state, earth12, t_sub, step_h, track.encounter[target]);
                for (int k = 0; k < 6; ++k) earth12[k] = earth12[6 + k];
                t_sub = t_sub_next;
            }
        }
    }
}

// ============================================================================
// CUDA Kernels
// ============================================================================
__global__ void clock_drift_kernel(double t0_jd, double dt, int n_steps,
                                   double* out_double_t, SplitTime* out_split_t) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double td = t0_jd;
        SplitTime ts = split_from_jd(t0_jd);
        for (int k = 0; k < n_steps; ++k) {
            td += dt;
            ts = split_add(ts, dt);
        }
        *out_double_t = td;
        *out_split_t = ts;
    }
}

__global__ void advance_all_gpu(TrackSplit* tracks, Point* residuals, int n,
                                SplitGrid g, EphemTable eph, int begin, int end,
                                bool adaptive_substep, bool with_j2) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        TrackSplit val = tracks[i];
        Point rem = (begin > 0) ? residuals[i] : Point{{0, 0, 0, 0, 0, 0}};
        advance_track(val, g, eph, begin, end, adaptive_substep, with_j2, rem);
        tracks[i] = val;
        residuals[i] = rem;
    }
}

// Phase A screening + warp-aggregated stream compaction of active (core + audited_tail) clones
__global__ void screen_and_compact_gpu(const TrackSplit* tracks_a, const double* coins,
                                       int n, double d_screen_km, double pi_tail,
                                       double* out_d36_cheap_km, int* out_xi, double* out_pi,
                                       int* active_indices, TrackSplit* active_tracks,
                                       const double* init_states6, int* d_core_count, int* d_active_count) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    bool is_active = false;
    bool is_core = false;
    if (i < n) {
        double d36_km = AU * sqrt(tracks_a[i].encounter[1].squared);
        out_d36_cheap_km[i] = d36_km;
        double g_val = d36_km - d_screen_km; // signed keyhole distance
        is_core = (g_val <= 0.0);
        int xi = (is_core || coins[i] < pi_tail) ? 1 : 0;
        double pi = is_core ? 1.0 : pi_tail;
        out_xi[i] = xi;
        out_pi[i] = pi;
        is_active = (xi != 0);
    }

    // Warp-aggregated atomic compaction into contiguous active_indices / active_tracks
    unsigned mask = __activemask();
    unsigned active_mask = __ballot_sync(mask, is_active);
    unsigned core_mask = __ballot_sync(mask, is_core);
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    if (lane == leader) {
        int n_core_w = __popc(core_mask);
        if (n_core_w > 0) atomicAdd(d_core_count, n_core_w);
    }
    if (active_mask) {
        int total_w = __popc(active_mask);
        int base = 0;
        int first_active = __ffs(active_mask) - 1;
        if (lane == first_active) {
            base = atomicAdd(d_active_count, total_w);
        }
        base = __shfl_sync(mask, base, first_active);
        if (is_active) {
            int offset = __popc(active_mask & ((1u << lane) - 1u));
            int dst = base + offset;
            active_indices[dst] = i;
            TrackSplit tr{};
            for (int k = 0; k < 6; ++k) tr.state.x[k] = init_states6[(size_t)i * 6 + k];
            tr.encounter[0].squared = 1e80;
            tr.encounter[1].squared = 1e80;
            active_tracks[dst] = tr;
        }
    }
}

__global__ void scatter_active_d36_gpu(const TrackSplit* active_tracks, const int* active_indices,
                                       int m, double* out_d36_high_km) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j < m) {
        int orig_idx = active_indices[j];
        out_d36_high_km[orig_idx] = AU * sqrt(active_tracks[j].encounter[1].squared);
    }
}

// ============================================================================
// Host state & CUDA helpers
// ============================================================================
static char g_error[512] = {};
static EphemTable g_eph_host = {};
static EphemTable g_eph_dev = {};
static SplitGrid g_coarse_host = {};
static SplitGrid g_coarse_dev = {};
static SplitGrid g_fine_host = {};
static SplitGrid g_fine_dev = {};

static int check_cuda(cudaError_t st) {
    if (st == cudaSuccess) return 0;
    snprintf(g_error, sizeof(g_error), "%s", cudaGetErrorString(st));
    return 1;
}

template <typename T>
static int upload_buf(const T*& dst, const T* src, size_t count) {
    T* p = nullptr;
    if (check_cuda(cudaMalloc(&p, count * sizeof(T)))) return 1;
    dst = p;
    return check_cuda(cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice));
}

API const char* w2d5_last_error() { return g_error; }

API int w2d5_device_name(char* name, size_t capacity) {
    int index;
    cudaDeviceProp device;
    if (check_cuda(cudaGetDevice(&index))) return 1;
    if (check_cuda(cudaGetDeviceProperties(&device, index))) return 1;
    snprintf(name, capacity, "%s", device.name);
    return 0;
}

API int w2d5_check_build_flags() {
    // Bit 0: compensated sum, Bit 1: cubic encounter, Bit 2: SplitTime, Bit 3: Earth J2
    return 1 | 2 | 4 | 8;
}

API void w2d5_release() {
    cudaFree((void*)g_eph_dev.pos);
    cudaFree((void*)g_eph_dev.vel);
    cudaFree((void*)g_eph_dev.mu);
    g_eph_dev = {};
    g_eph_host = {};

    auto free_grid = [](SplitGrid& g) {
        cudaFree((void*)g.t_ref);
        cudaFree((void*)g.t_off);
        cudaFree((void*)g.stages);
        cudaFree((void*)g.window);
        g = {};
    };
    free_grid(g_coarse_dev);
    free_grid(g_fine_dev);
    g_coarse_host = {};
    g_fine_host = {};
}

API int w2d5_set_ephem(int n_eph, double t0, double dt,
                       const double* pos, const double* vel, const double* mu) {
    cudaFree((void*)g_eph_dev.pos);
    cudaFree((void*)g_eph_dev.vel);
    cudaFree((void*)g_eph_dev.mu);
    g_eph_host = {n_eph, t0, dt, pos, vel, mu};
    g_eph_dev = {n_eph, t0, dt, nullptr, nullptr, nullptr};
    return upload_buf(g_eph_dev.pos, pos, (size_t)n_eph * 30) ||
           upload_buf(g_eph_dev.vel, vel, (size_t)n_eph * 30) ||
           upload_buf(g_eph_dev.mu, mu, BODIES);
}

API int w2d5_set_grids(int n_coarse, const double* tc_ref, const double* tc_off,
                       const double* sc, const int* wc,
                       int n_fine, const double* tf_ref, const double* tf_off,
                       const double* sf, const int* wf) {
    auto free_grid = [](SplitGrid& g) {
        cudaFree((void*)g.t_ref);
        cudaFree((void*)g.t_off);
        cudaFree((void*)g.stages);
        cudaFree((void*)g.window);
        g = {};
    };
    free_grid(g_coarse_dev);
    free_grid(g_fine_dev);

    g_coarse_host = {n_coarse, tc_ref, tc_off, sc, wc};
    g_fine_host   = {n_fine,   tf_ref, tf_off, sf, wf};
    g_coarse_dev.n_steps = n_coarse;
    g_fine_dev.n_steps   = n_fine;

    return upload_buf(g_coarse_dev.t_ref, tc_ref, n_coarse + 1) ||
           upload_buf(g_coarse_dev.t_off, tc_off, n_coarse + 1) ||
           upload_buf(g_coarse_dev.stages, sc, (size_t)n_coarse * STAGES * FIELDS) ||
           upload_buf(g_coarse_dev.window, wc, n_coarse) ||
           upload_buf(g_fine_dev.t_ref, tf_ref, n_fine + 1) ||
           upload_buf(g_fine_dev.t_off, tf_off, n_fine + 1) ||
           upload_buf(g_fine_dev.stages, sf, (size_t)n_fine * STAGES * FIELDS) ||
           upload_buf(g_fine_dev.window, wf, n_fine);
}

// ============================================================================
// Feature 1 Exports: Clock-drift benchmark & orbit encounter residual check
// ============================================================================
API int w2d5_clock_drift_test(double t0_jd, double dt, int n_steps,
                              double* out_cpu_double_err_ns, double* out_cpu_split_err_ns,
                              double* out_gpu_double_err_ns, double* out_gpu_split_err_ns,
                              double* out_gpu_double_elapsed_d, double* out_gpu_split_elapsed_d) {
    // CPU reference
    double cpu_td = t0_jd;
    SplitTime cpu_ts = split_from_jd(t0_jd);
    for (int k = 0; k < n_steps; ++k) {
        cpu_td += dt;
        cpu_ts = split_add(cpu_ts, dt);
    }
    long double exact_elapsed = (long double)n_steps * (long double)dt;
    long double cpu_d_elapsed = (long double)cpu_td - (long double)t0_jd;
    long double cpu_s_elapsed = (long double)(cpu_ts.ref_jd - t0_jd) + (long double)cpu_ts.offset_d;
    *out_cpu_double_err_ns = (double)(fabsl(cpu_d_elapsed - exact_elapsed) * 86400.0L * 1e9L);
    *out_cpu_split_err_ns  = (double)(fabsl(cpu_s_elapsed - exact_elapsed) * 86400.0L * 1e9L);

    // GPU kernel
    double* d_td = nullptr;
    SplitTime* d_ts = nullptr;
    if (check_cuda(cudaMalloc(&d_td, sizeof(double))) ||
        check_cuda(cudaMalloc(&d_ts, sizeof(SplitTime)))) {
        cudaFree(d_td); cudaFree(d_ts); return 1;
    }
    clock_drift_kernel<<<1, 1>>>(t0_jd, dt, n_steps, d_td, d_ts);
    int err = check_cuda(cudaGetLastError()) || check_cuda(cudaDeviceSynchronize());
    double gpu_td = 0.0;
    SplitTime gpu_ts{};
    if (!err) {
        err = check_cuda(cudaMemcpy(&gpu_td, d_td, sizeof(double), cudaMemcpyDeviceToHost)) ||
              check_cuda(cudaMemcpy(&gpu_ts, d_ts, sizeof(SplitTime), cudaMemcpyDeviceToHost));
    }
    cudaFree(d_td); cudaFree(d_ts);
    if (err) return 1;

    long double gpu_d_elapsed = (long double)gpu_td - (long double)t0_jd;
    long double gpu_s_elapsed = (long double)(gpu_ts.ref_jd - t0_jd) + (long double)gpu_ts.offset_d;
    *out_gpu_double_elapsed_d = (double)gpu_d_elapsed;
    *out_gpu_split_elapsed_d  = (double)gpu_s_elapsed;
    *out_gpu_double_err_ns = (double)(fabsl(gpu_d_elapsed - exact_elapsed) * 86400.0L * 1e9L);
    *out_gpu_split_err_ns  = (double)(fabsl(gpu_s_elapsed - exact_elapsed) * 86400.0L * 1e9L);
    return 0;
}

API int w2d5_orbit_time_impact_test(const double* init_state6, double t_start_jd, double duration_d,
                                    int n_sub_steps,
                                    double* out_d_double_km, double* out_d_split_km,
                                    double* out_t_double_jd, double* out_t_split_ref, double* out_t_split_off,
                                    double* out_pos_diff_m, double* out_t_diff_ns) {
    // Compare single-double JD naive stepping (t += dt_step) vs SplitTime stepping
    // across fine encounter sub-steps over a 2-day 2036 close encounter window.
    double dt_step = duration_d / (double)n_sub_steps;

    // 1) Single-double JD stepping
    Point y_dbl;
    for (int k = 0; k < 6; ++k) y_dbl.x[k] = init_state6[k];
    Point rem_dbl{};
    ClosestSplit best_dbl{1e80, {t_start_jd, 0.0}, {0, 0, 0}};
    double t_dbl = t_start_jd;
    double e_dbl[12];
    {
        SplitTime st_tmp{t_dbl, 0.0};
        ephem_eval_earth(g_eph_host, st_tmp, e_dbl);
    }
    for (int s = 0; s < n_sub_steps; ++s) {
        Point prev = y_dbl;
        double t_next_dbl = t_dbl + dt_step;
        double h_eff = t_next_dbl - t_dbl; // quantized step in single-double JD!
        SplitTime st_cur = split_from_jd(t_dbl);
        if (h_eff > 0.0) {
            dop853_step<false>(y_dbl, st_cur, h_eff, nullptr, g_eph_host, g_eph_host.mu, true, rem_dbl);
            SplitTime st_nxt = split_from_jd(t_next_dbl);
            ephem_eval_earth(g_eph_host, st_nxt, e_dbl + 6);
            encounter_split(prev, y_dbl, e_dbl, st_cur, h_eff, best_dbl);
            for (int k = 0; k < 6; ++k) e_dbl[k] = e_dbl[6 + k];
        }
        t_dbl = t_next_dbl;
    }

    // 2) SplitTime stepping
    Point y_spl;
    for (int k = 0; k < 6; ++k) y_spl.x[k] = init_state6[k];
    Point rem_spl{};
    SplitTime t_spl = split_from_jd(t_start_jd);
    ClosestSplit best_spl{1e80, t_spl, {0, 0, 0}};
    double e_spl[12];
    ephem_eval_earth(g_eph_host, t_spl, e_spl);
    for (int s = 0; s < n_sub_steps; ++s) {
        Point prev = y_spl;
        SplitTime t_next_spl = split_add(t_spl, dt_step);
        double h_eff = split_diff(t_next_spl, t_spl);
        dop853_step<false>(y_spl, t_spl, h_eff, nullptr, g_eph_host, g_eph_host.mu, true, rem_spl);
        ephem_eval_earth(g_eph_host, t_next_spl, e_spl + 6);
        encounter_split(prev, y_spl, e_spl, t_spl, h_eff, best_spl);
        for (int k = 0; k < 6; ++k) e_spl[k] = e_spl[6 + k];
        t_spl = t_next_spl;
    }

    *out_d_double_km = AU * sqrt(best_dbl.squared);
    *out_d_split_km  = AU * sqrt(best_spl.squared);
    *out_t_double_jd = split_to_jd(best_dbl.t);
    *out_t_split_ref = best_spl.t.ref_jd;
    *out_t_split_off = best_spl.t.offset_d;

    double dr2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        double d = y_dbl.x[k] - y_spl.x[k];
        dr2 += d * d;
    }
    *out_pos_diff_m = sqrt(dr2) * AU * 1000.0;
    *out_t_diff_ns = fabs(split_diff(best_dbl.t, best_spl.t)) * 86400.0 * 1e9;
    return 0;
}

// ============================================================================
// Strategy S1 & Strategy S5 (CPU OpenMP reference + CUDA GPU)
// ============================================================================
static void init_tracks_from_states(TrackSplit* tracks, const double* init_states6, int n) {
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < 6; ++k) tracks[i].state.x[k] = init_states6[(size_t)i * 6 + k];
        tracks[i].encounter[0].squared = 1e80;
        tracks[i].encounter[1].squared = 1e80;
    }
}

API int w2d5_run_s1_cpu(const double* init_states6, int n,
                        double* out_d29_km, double* out_d36_km,
                        double* out_t36_ref, double* out_t36_off) {
    TrackSplit* tracks = (TrackSplit*)malloc((size_t)n * sizeof(TrackSplit));
    if (!tracks) return 1;
    init_tracks_from_states(tracks, init_states6, n);

    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; ++i) {
        Point rem{};
        advance_track(tracks[i], g_fine_host, g_eph_host, 0, g_fine_host.n_steps, true, true, rem);
        out_d29_km[i]  = AU * sqrt(tracks[i].encounter[0].squared);
        out_d36_km[i]  = AU * sqrt(tracks[i].encounter[1].squared);
        out_t36_ref[i] = tracks[i].encounter[1].t.ref_jd;
        out_t36_off[i] = tracks[i].encounter[1].t.offset_d;
    }
    free(tracks);
    return 0;
}

API int w2d5_run_s1_gpu(const double* init_states6, int n,
                        double* out_d29_km, double* out_d36_km,
                        double* out_t36_ref, double* out_t36_off,
                        double* out_kernel_ms) {
    TrackSplit* h_tracks = (TrackSplit*)malloc((size_t)n * sizeof(TrackSplit));
    if (!h_tracks) return 1;
    init_tracks_from_states(h_tracks, init_states6, n);

    TrackSplit* d_tracks = nullptr;
    Point* d_rem = nullptr;
    if (check_cuda(cudaMalloc(&d_tracks, (size_t)n * sizeof(TrackSplit))) ||
        check_cuda(cudaMalloc(&d_rem, (size_t)n * sizeof(Point)))) {
        cudaFree(d_tracks); cudaFree(d_rem); free(h_tracks); return 1;
    }
    int err = check_cuda(cudaMemcpy(d_tracks, h_tracks, (size_t)n * sizeof(TrackSplit), cudaMemcpyHostToDevice));
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    const int chunk = 64;
    for (int i = 0; !err && i < g_fine_dev.n_steps; i += chunk) {
        int end = (i + chunk < g_fine_dev.n_steps) ? (i + chunk) : g_fine_dev.n_steps;
        advance_all_gpu<<<(n + 63) / 64, 64>>>(d_tracks, d_rem, n, g_fine_dev, g_eph_dev, i, end, true, true);
        err = check_cuda(cudaGetLastError());
    }
    cudaEventRecord(ev1);
    if (!err) err = check_cuda(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    *out_kernel_ms = (double)ms;

    if (!err) err = check_cuda(cudaMemcpy(h_tracks, d_tracks, (size_t)n * sizeof(TrackSplit), cudaMemcpyDeviceToHost));
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_tracks); cudaFree(d_rem);

    if (!err) {
        for (int i = 0; i < n; ++i) {
            out_d29_km[i]  = AU * sqrt(h_tracks[i].encounter[0].squared);
            out_d36_km[i]  = AU * sqrt(h_tracks[i].encounter[1].squared);
            out_t36_ref[i] = h_tracks[i].encounter[1].t.ref_jd;
            out_t36_off[i] = h_tracks[i].encounter[1].t.offset_d;
        }
    }
    free(h_tracks);
    return err;
}

API int w2d5_run_s5_cpu(const double* init_states6, int n,
                        double d_screen_km, double pi_tail, const double* coins,
                        double* out_d36_cheap_km, double* out_d36_high_km,
                        int* out_xi, double* out_pi,
                        int* out_n_core, int* out_n_active,
                        double* out_phase_a_ms, double* out_phase_b_ms) {
    using clk = std::chrono::steady_clock;
    TrackSplit* tracks_a = (TrackSplit*)malloc((size_t)n * sizeof(TrackSplit));
    int* active_idx = (int*)malloc((size_t)n * sizeof(int));
    if (!tracks_a || !active_idx) { free(tracks_a); free(active_idx); return 1; }
    init_tracks_from_states(tracks_a, init_states6, n);

    auto t0 = clk::now();
    // Phase A: Coarse solar screen (no J2, no adaptive <= 4 R_E sub-stepping)
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        Point rem{};
        advance_track(tracks_a[i], g_coarse_host, g_eph_host, 0, g_coarse_host.n_steps, false, false, rem);
        out_d36_cheap_km[i] = AU * sqrt(tracks_a[i].encounter[1].squared);
    }
    auto t1 = clk::now();
    *out_phase_a_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int n_core = 0, n_active = 0;
    for (int i = 0; i < n; ++i) {
        double g_val = out_d36_cheap_km[i] - d_screen_km;
        bool is_core = (g_val <= 0.0);
        if (is_core) ++n_core;
        int xi = (is_core || coins[i] < pi_tail) ? 1 : 0;
        out_xi[i] = xi;
        out_pi[i] = is_core ? 1.0 : pi_tail;
        out_d36_high_km[i] = 1e40;
        if (xi) active_idx[n_active++] = i;
    }
    *out_n_core = n_core;
    *out_n_active = n_active;

    // Phase B: Compacted active clone adaptive high-fidelity refinement
    TrackSplit* active_tracks = (TrackSplit*)malloc((size_t)n_active * sizeof(TrackSplit));
    if (!active_tracks) { free(tracks_a); free(active_idx); return 1; }
    for (int j = 0; j < n_active; ++j) {
        int i = active_idx[j];
        for (int k = 0; k < 6; ++k) active_tracks[j].state.x[k] = init_states6[(size_t)i * 6 + k];
        active_tracks[j].encounter[0].squared = 1e80;
        active_tracks[j].encounter[1].squared = 1e80;
    }

    auto t2 = clk::now();
    #pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < n_active; ++j) {
        Point rem{};
        advance_track(active_tracks[j], g_fine_host, g_eph_host, 0, g_fine_host.n_steps, true, true, rem);
        out_d36_high_km[active_idx[j]] = AU * sqrt(active_tracks[j].encounter[1].squared);
    }
    auto t3 = clk::now();
    *out_phase_b_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    free(active_tracks);
    free(active_idx);
    free(tracks_a);
    return 0;
}

API int w2d5_run_s5_gpu(const double* init_states6, int n,
                        double d_screen_km, double pi_tail, const double* coins,
                        double* out_d36_cheap_km, double* out_d36_high_km,
                        int* out_xi, double* out_pi,
                        int* out_n_core, int* out_n_active,
                        double* out_phase_a_ms, double* out_compact_ms, double* out_phase_b_ms) {
    TrackSplit* h_tracks_a = (TrackSplit*)malloc((size_t)n * sizeof(TrackSplit));
    if (!h_tracks_a) return 1;
    init_tracks_from_states(h_tracks_a, init_states6, n);

    TrackSplit *d_tracks_a = nullptr, *d_active_tracks = nullptr;
    Point *d_rem_a = nullptr, *d_rem_b = nullptr;
    double *d_init = nullptr, *d_coins = nullptr, *d_cheap = nullptr, *d_high = nullptr, *d_pi = nullptr;
    int *d_xi = nullptr, *d_active_idx = nullptr, *d_counts = nullptr;

    int err = check_cuda(cudaMalloc(&d_tracks_a, (size_t)n * sizeof(TrackSplit))) ||
              check_cuda(cudaMalloc(&d_active_tracks, (size_t)n * sizeof(TrackSplit))) ||
              check_cuda(cudaMalloc(&d_rem_a, (size_t)n * sizeof(Point))) ||
              check_cuda(cudaMalloc(&d_rem_b, (size_t)n * sizeof(Point))) ||
              check_cuda(cudaMalloc(&d_init, (size_t)n * 6 * sizeof(double))) ||
              check_cuda(cudaMalloc(&d_coins, (size_t)n * sizeof(double))) ||
              check_cuda(cudaMalloc(&d_cheap, (size_t)n * sizeof(double))) ||
              check_cuda(cudaMalloc(&d_high, (size_t)n * sizeof(double))) ||
              check_cuda(cudaMalloc(&d_pi, (size_t)n * sizeof(double))) ||
              check_cuda(cudaMalloc(&d_xi, (size_t)n * sizeof(int))) ||
              check_cuda(cudaMalloc(&d_active_idx, (size_t)n * sizeof(int))) ||
              check_cuda(cudaMalloc(&d_counts, 2 * sizeof(int)));

    if (!err) {
        err = check_cuda(cudaMemcpy(d_tracks_a, h_tracks_a, (size_t)n * sizeof(TrackSplit), cudaMemcpyHostToDevice)) ||
              check_cuda(cudaMemcpy(d_init, init_states6, (size_t)n * 6 * sizeof(double), cudaMemcpyHostToDevice)) ||
              check_cuda(cudaMemcpy(d_coins, coins, (size_t)n * sizeof(double), cudaMemcpyHostToDevice)) ||
              check_cuda(cudaMemset(d_counts, 0, 2 * sizeof(int)));
    }
    for (int i = 0; i < n; ++i) out_d36_high_km[i] = 1e40;
    if (!err) err = check_cuda(cudaMemcpy(d_high, out_d36_high_km, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1, ev2, ev3;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventCreate(&ev2); cudaEventCreate(&ev3);

    // Phase A: Coarse screen on all N clones
    cudaEventRecord(ev0);
    const int chunk_a = 128;
    for (int i = 0; !err && i < g_coarse_dev.n_steps; i += chunk_a) {
        int end = (i + chunk_a < g_coarse_dev.n_steps) ? (i + chunk_a) : g_coarse_dev.n_steps;
        advance_all_gpu<<<(n + 63) / 64, 64>>>(d_tracks_a, d_rem_a, n, g_coarse_dev, g_eph_dev, i, end, false, false);
        err = check_cuda(cudaGetLastError());
    }
    cudaEventRecord(ev1);

    // Stream compaction on device (core + audited_tail packed densely)
    if (!err) {
        screen_and_compact_gpu<<<(n + 63) / 64, 64>>>(
            d_tracks_a, d_coins, n, d_screen_km, pi_tail,
            d_cheap, d_xi, d_pi, d_active_idx, d_active_tracks,
            d_init, d_counts, d_counts + 1);
        err = check_cuda(cudaGetLastError());
    }
    cudaEventRecord(ev2);

    int h_counts[2] = {0, 0};
    if (!err) err = check_cuda(cudaEventSynchronize(ev2));
    if (!err) err = check_cuda(cudaMemcpy(h_counts, d_counts, 2 * sizeof(int), cudaMemcpyDeviceToHost));
    int n_core = h_counts[0];
    int m = h_counts[1];
    *out_n_core = n_core;
    *out_n_active = m;

    // Phase B: Warp-compacted adaptive high-fidelity propagation on M active clones
    // Use 32 threads/block (1 warp/block) so even small M saturates all 30 SMs cleanly.
    if (!err && m > 0) {
        const int chunk_b = 64;
        for (int i = 0; !err && i < g_fine_dev.n_steps; i += chunk_b) {
            int end = (i + chunk_b < g_fine_dev.n_steps) ? (i + chunk_b) : g_fine_dev.n_steps;
            advance_all_gpu<<<(m + 31) / 32, 32>>>(d_active_tracks, d_rem_b, m, g_fine_dev, g_eph_dev, i, end, true, true);
            err = check_cuda(cudaGetLastError());
        }
        if (!err) {
            scatter_active_d36_gpu<<<(m + 31) / 32, 32>>>(d_active_tracks, d_active_idx, m, d_high);
            err = check_cuda(cudaGetLastError());
        }
    }
    cudaEventRecord(ev3);
    if (!err) err = check_cuda(cudaEventSynchronize(ev3));

    float ms_a = 0.0f, ms_c = 0.0f, ms_b = 0.0f;
    cudaEventElapsedTime(&ms_a, ev0, ev1);
    cudaEventElapsedTime(&ms_c, ev1, ev2);
    cudaEventElapsedTime(&ms_b, ev2, ev3);
    *out_phase_a_ms = (double)ms_a;
    *out_compact_ms = (double)ms_c;
    *out_phase_b_ms = (double)ms_b;

    if (!err) {
        err = check_cuda(cudaMemcpy(out_d36_cheap_km, d_cheap, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost)) ||
              check_cuda(cudaMemcpy(out_d36_high_km, d_high, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost)) ||
              check_cuda(cudaMemcpy(out_xi, d_xi, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost)) ||
              check_cuda(cudaMemcpy(out_pi, d_pi, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaEventDestroy(ev2); cudaEventDestroy(ev3);
    cudaFree(d_tracks_a); cudaFree(d_active_tracks);
    cudaFree(d_rem_a); cudaFree(d_rem_b);
    cudaFree(d_init); cudaFree(d_coins); cudaFree(d_cheap);
    cudaFree(d_high); cudaFree(d_pi); cudaFree(d_xi);
    cudaFree(d_active_idx); cudaFree(d_counts);
    free(h_tracks_a);
    return err;
}
