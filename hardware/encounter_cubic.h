// Closest point of the relative cubic Hermite track on one forward step.
struct RelativeCubic {
    double r[3], v[3], a[3], b[3];
    HD void record(double u, double day, double h, Closest& best) const {
        double p[3];
        for (int k=0;k<3;++k) p[k]=r[k]+u*(v[k]+u*(a[k]+u*b[k]));
        double d2=dot(p,p);
        if (d2 < best.squared) {
            best.squared=d2; best.day=day+u*h;
            for (int k=0;k<3;++k) best.offset[k]=p[k];
        }
    }
};

struct RadialInterval { double lo, hi, c[6]; };

HD inline int variations(const double* c) {
    int last=0, changes=0;
    for (int i=0;i<6;++i) {
        int sign=(c[i]>0)-(c[i]<0);
        if (sign) {
            changes+=(last!=0 && sign!=last);
            last=sign;
        }
    }
    return changes;
}

HD inline void halve(const RadialInterval& node, RadialInterval& left, RadialInterval& right) {
    double row[6];
    for (int i=0;i<6;++i) row[i]=node.c[i];
    left.lo=node.lo; right.hi=node.hi;
    left.hi=right.lo=(node.lo+node.hi)*0.5;
    for (int j=0;j<6;++j) {
        left.c[j]=row[0]; right.c[5-j]=row[5-j];
        for (int i=0;i<5-j;++i) row[i]=0.5*(row[i]+row[i+1]);
    }
}

HD void encounter(const Point& start, const Point& end, const double* earth,
                  double day, double h, Closest& best) {
    RelativeCubic curve;
    double p[4][3], d[3][3], lower2=0;
    for (int k=0;k<3;++k) {
        p[0][k]=curve.r[k]=start.x[k]-earth[k];
        p[3][k]=end.x[k]-earth[k+6];
        d[0][k]=curve.v[k]=(start.x[k+3]-earth[k+3])*h;
        d[2][k]=(end.x[k+3]-earth[k+9])*h;
        p[1][k]=p[0][k]+d[0][k]/3;
        p[2][k]=p[3][k]-d[2][k]/3;
        double delta=p[3][k]-p[0][k];
        d[1][k]=3*delta-d[0][k]-d[2][k];
        curve.a[k]=d[1][k]-d[0][k];
        curve.b[k]=d[0][k]+d[2][k]-2*delta;
        // The entire Bezier curve stays inside its control-point bounding box.
        double low=fmin(fmin(p[0][k],p[1][k]),fmin(p[2][k],p[3][k]));
        double high=fmax(fmax(p[0][k],p[1][k]),fmax(p[2][k],p[3][k]));
        double gap=fmax(0.,fmax(low,-high));
        lower2+=gap*gap;
    }
    if (lower2>best.squared*(1.+3e-14)) return;
    // Use the supplied endpoint positions directly to preserve their precision.
    for (int i=0;i<=3;i+=3) {
        double d2=dot(p[i],p[i]);
        if (d2<best.squared) {
            best.squared=d2; best.day=i==0 ? day : day+h;
            for (int k=0;k<3;++k) best.offset[k]=p[i][k];
        }
    }
    // Bernstein coefficients of r dot r', the degree-five derivative of |r|²/2.
    RadialInterval root{0.,1.,{}};
    root.c[0]=dot(p[0],d[0]);
    root.c[1]=(2*dot(p[0],d[1])+3*dot(p[1],d[0]))/5;
    root.c[2]=(dot(p[0],d[2])+6*dot(p[1],d[1])+3*dot(p[2],d[0]))/10;
    root.c[3]=(3*dot(p[1],d[2])+6*dot(p[2],d[1])+dot(p[3],d[0]))/10;
    root.c[4]=(3*dot(p[2],d[2])+2*dot(p[3],d[1]))/5;
    root.c[5]=dot(p[3],d[2]);
    if (!variations(root.c)) return;
    // A degree-five polynomial has at most five variations. The sum of
    // variations never increases under subdivision; zero-variation children
    // are not stacked, and a root exactly on a split is sampled explicitly.
    RadialInterval pending[6];
    int n=1;
    pending[0]=root;
    while (n) {
        RadialInterval node=pending[--n];
        int changes=variations(node.c);
        if (changes==1 && node.c[0]!=0 && node.c[5]!=0) {
            if (node.c[0]>0) continue;  // A single interior maximum.
            double lo=node.lo, hi=node.hi;
            for (int j=0;j<46;++j) {
                double u=(lo+hi)*0.5, radial=0;
                for (int k=0;k<3;++k) {
                    double x=curve.r[k]+u*(curve.v[k]+u*(curve.a[k]+u*curve.b[k]));
                    radial+=x*(curve.v[k]+u*(2*curve.a[k]+3*u*curve.b[k]));
                }
                if (radial<0) lo=u; else hi=u;
            }
            curve.record((lo+hi)*0.5,day,h,best);
        } else if (node.hi-node.lo<1.5e-14) {
            curve.record((node.lo+node.hi)*0.5,day,h,best);
        } else {
            RadialInterval left,right;
            halve(node,left,right);
            if (left.c[5]==0) curve.record(left.hi,day,h,best);
            if (variations(right.c)) pending[n++]=right;
            if (variations(left.c)) pending[n++]=left;
        }
    }
}
