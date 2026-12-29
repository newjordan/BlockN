"""Rauma Köli — imaginary Finnish maritime parliament, three overturned hulls.
Each hull has a straight keel but narrowing stations and rising gunwales.
"""
import numpy as np
from .woolhall import block, cut_stock


def splice(draft=.06):
    """Reciprocal hook shoulders and a tapered vertical oak lock through both beds."""
    xs = [-6,-2,-1.4,-.21,.21,1.4,2,6]
    ys = [0,.35,.6,.85,1.2]
    zs = [-.5,-.2,.2,.5]
    def taper(m):
        x,y,z = m.vertices.T
        for a in (x,z):
            q = abs(a)<.25
            a[q] *= 1+draft*(y[q]-.6)
        return m
    for n,role in enumerate(('stern','stem')):
        def keep(i,j,k):
            return (j<[4,1,2,2,2,3,0][i])==(n==0) and not (i==3 and k==1)
        yield role,taper(cut_stock(xs,ys,zs,keep))
    yield 'lock',taper(cut_stock(xs[3:5],[-.28,*ys,1.48],zs[1:3],lambda *p: True))


def station(x,t,h):
    u = np.floor(abs(x))
    end = ((u/42)**4)*(1-abs(x)+u)+((u+1)/42)**4*(abs(x)-u)
    return 8+17*np.cos(t)+6*end*np.sin(t)+h, .5+(12-6*end+h*.65)*np.sin(t)


def shell(a,b,j,n,h,d,s):
    m = block(a,b,h,h+d,j/n,(j+1)/n)
    x,y,z = m.vertices.T
    y[:],z[:] = station(x,z*np.pi*.5,y)
    z *= s
    if s<0:
        m.invert()
    return m


def hull():
    for x in range(-36,37,12):
        for role,m in splice():
            yield role,m.apply_translation((x,25,0))
    for x in range(-42,43,3):
        if x%12==0:
            yield 'saddle',cut_stock([x-.34,x-.24,x+.24,x+.34],[24,24.68,25],
                                     [-.5,-.24,.24,.5],lambda i,j,k: (i,j,k)!=(1,1,1))
        else:
            yield 'saddle',block(x-.34,x+.34,24,25,-.5,.5)
        for s in (-1,1):
            # Rake the mast head to the full end face of its rising rib.
            mast = block(x-.34,x+.34,0,1,-1,0)
            u,y,v = mast.vertices.T
            h,w = station(u,np.pi/2,v)
            y *= h
            v[:] = s*w
            if s<0:
                mast.invert()
            yield 'mast',mast
            for j in range(36):
                yield 'rib',shell(x-.34,x+.34,j,36,-1,1,s)
        if abs(x)<=33:
            for side in (-1,1):
                for j in range(7):
                    z = side*(4+j*.84)
                    yield 'bench',block(x-1.45,x+1.45,0,.42+j*.38,z-.4,z+.4)
                    yield 'seat',block(x-1.47,x+1.47,.42+j*.38,.51+j*.38,z-.41,z+.41)
    for x in range(-42,42):
        for s in (-1,1):
            for j in range(36):
                band = (x+abs(j-16))%16
                role = ('white' if j in (1,33) or band==0 else 'ochre' if band==1
                        else 'red' if j%2 else 'tar')
                yield role,shell(x,x+1,j,36,0,.19,s)
    for s in (-1,1):
        for i in range(13):
            x = s*(42.45+i*.25)
            h = 24+i*.67
            yield 'beak',block(x-.45,x+.45,h,h+.67,-.5,.5)
            for t in (-1,1):
                yield 'ochre',block(x-.31,x+.31,h+.08,h+.59,*sorted((t*.5,t*.61)))


def members():
    yield 'sea',block(-57,57,-2.5,-2,-51,51)
    for i in range(-96,96):
        for j in range(-10,10):
            yield 'board',block(i*.5,i*.5+.496,-.24,0,j*4,j*4+4)
    for x in range(-48,49,3):
        yield 'joist',block(x-.31,x+.31,-.68,-.24,-40,40)
        for z in range(-39,40,3):
            yield 'pile',block(x-.24,x+.24,-2,-.68,z-.24,z+.24)
    for z in (-26,0,26):
        scale = .72 if z else 1
        for role,m in hull():
            yield role,m.apply_scale([scale,scale,1]).apply_translation((0,0,z))
