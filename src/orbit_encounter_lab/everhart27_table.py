"""Decimal construction of a left Gauss-Radau Nyström collocation rule and order tests."""
from decimal import Decimal as D, localcontext
import json
from pathlib import Path

S=14
BASE=Path(__file__).resolve().parent


def legendre(n,x):
    prev,cur=D(1),x
    for k in range(2,n+1):
        prev,cur=cur,((2*k-1)*x*cur-(k-1)*prev)/k
    return cur,prev


def nodes():
    roots=[D(0)]
    lo=D(-1)+D("1e-12")
    def value(x):
        p,q=legendre(S,x)
        return p+q
    a=value(lo)
    for k in range(1,513):
        hi=D(k)/256-1
        b=value(hi)
        if a*b<0:
            x=(lo+hi)/2
            for _ in range(12):
                p,q=legendre(S,x)
                r=legendre(S-2,x)[0]
                dx=(p+q)*(1-x*x)/(S*(q-x*p)+(S-1)*(r-x*q))
                x-=dx
                if abs(dx)<D("1e-98"): break
            roots.append((x+1)/2)
        lo,a=hi,b
    assert len(roots)==S
    return roots


def basis(c):
    out=[]
    for i,ci in enumerate(c):
        coef=[D(1)]
        denom=D(1)
        for j,cj in enumerate(c):
            if i==j: continue
            coef=[a-b*cj for a,b in zip([D(0)]+coef,coef+[D(0)])]
            denom*=ci-cj
        out.append([v/denom for v in coef])
    return out


def weights(poly,u):
    first=[];second=[]
    for coeff in poly:
        a=b=D(0)
        for k in reversed(range(len(coeff))):
            a=a*u+coeff[k]/(k+1)
            b=b*u+coeff[k]/((k+1)*(k+2))
        first.append(u*a)
        second.append(u*u*b)
    return first,second


def table():
    with localcontext() as ctx:
        ctx.prec=108
        c=nodes(); poly=basis(c)
        both=[weights(poly,t) for t in c+[D(1)]]
        return c,poly,[a for a,b in both],[b for a,b in both]


def test_order():
    with localcontext() as ctx:
        ctx.prec=100
        c,_,A,B=table()
        bw=A[-1]
        moments=[abs(sum(w*(x**k if k else D(1)) for w,x in zip(bw,c))-D(1)/(k+1)) for k in range(28)]
        pos_moments=[abs(sum(w*(x**k if k else D(1)) for w,x in zip(B[-1],c))-D(1)/((k+1)*(k+2))) for k in range(27)]
        assert max(moments[:27])<D("1e-92") and moments[27]>D("1e-20")
        assert max(pos_moments[:26])<D("1e-92") and abs(pos_moments[26]-moments[27])<D("1e-92")
        results={}
        for name,T,force,exact in [
                ("linear_velocity",D(1),lambda q,v:(q+2*v)/3,lambda t:(t.exp(),t.exp())),
                ("nonlinear_velocity",D("0.25"),lambda q,v:q*v+q**3,lambda t:(1/(1-t),1/(1-t)**2))]:
            seq=[]
            for n in (1,2,4,8,16):
                q=v=D(1);h=T/n
                for _ in range(n):
                    old=[force(q,v)]*S
                    for iteration in range(180):
                        acc=[force(q+c[i]*h*v+h*h*sum(x*y for x,y in zip(B[i],old)),
                                   v+h*sum(x*y for x,y in zip(A[i],old))) for i in range(S)]
                        residual=max(abs(x-y) for x,y in zip(acc,old))
                        old=acc
                        if residual<D("1e-88"): break
                    else: raise ArithmeticError("Decimal stages did not converge")
                    q+=h*v+h*h*sum(x*y for x,y in zip(B[-1],old))
                    v+=h*sum(x*y for x,y in zip(A[-1],old))
                qe,ve=exact(T)
                err=max(abs(q-qe),abs(v-ve))
                seq.append(dict(steps=n,max_abs_err=str(err),position_error=str(q-qe),velocity_error=str(v-ve),
                                observed_order=float((D(seq[-1]["max_abs_err"])/err).ln()/D(2).ln()) if seq else None))
            results[name]=seq
            assert 25.5<seq[-1]["observed_order"]<28.5
        return dict(stages=S,digits=ctx.prec,max_moment_error_through_degree26=str(max(moments[:27])),
                    moment_residual_degree27=str(moments[27]),position_weight_max_residual_through_degree25=str(max(pos_moments[:26])),
                    position_weight_residual_degree26=str(pos_moments[26]),nodes=list(map(str,c)),cases=results)


if __name__=="__main__":
    data=test_order()
    (BASE/"everhart27_order.json").write_text(json.dumps(data,indent=2)+"\n")
    for k,rows in data["cases"].items(): print(k,[r["observed_order"] for r in rows])
