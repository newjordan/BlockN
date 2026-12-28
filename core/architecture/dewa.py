"""Dewa Sanzan study: a one-sided snow shed climbing to a ridge haiden."""
import numpy as np
from .garan import slope, place
from .kigumi import block
from .woolhall import cut_stock
from .yoshino import shrine


def soffit(x,z):
    return 5.4+.32*x


def keyed():
    """Twin housed toes and one tapered drift through all three webs, centred at x=-5."""
    xs = [-.68,-.22,-.08,.08,.22,.68]
    ys = [-.8,-.48,-.32,0]
    zs = [-.46,-.28,-.1,.1,.28,.46]
    def toe(i,k):
        return 1<=i<=3 and k in (1,3)
    base = cut_stock(xs,ys,zs,lambda i,j,k: not toe(i,k) and (i,j)!=(2,1))
    leg = cut_stock([-.35,*xs[1:-1],.35],[-.8,*ys[1:],1],[-.34,*zs[1:-1],.34],
                    lambda i,j,k: j==3 or toe(i,k) and (i,j)!=(2,1))
    v = leg.vertices
    head = v[:,1]>0
    v[head,0] += 2
    v[head,1] = soffit(v[head,0]-5,0)
    key = block(-.08,.08,-.48,-.32,-.76,.76)
    for role,m in [("shoe",base),("raker",leg),("kusabi",key)]:
        x,y,z = m.vertices.T
        # Only the top of the bore slopes; the underside is a level datum.
        mask = np.isclose(y,-.32)
        m.vertices[mask,1] += .06*z[mask]
        yield role,m


def flight():
    for z in (.5,3.2,5.9,8.5):
        yield 'ishi',block(-5.85,-4.15,-2,-.92,z-.65,z+.65)
        yield 'pad',block(-5.78,-4.22,-.92,-.8,z-.56,z+.56)
        yield from place(keyed(),-5,z)
        yield slope('tie',-5.8,5.8,z-.36,z+.36,soffit,.35)
        post = block(2.8,3.4,-2,1,z-.32,z+.32)
        v = post.vertices
        v[v[:,1]>0,1] = soffit(v[v[:,1]>0,0],z)
        yield 'hashira',post
    for x in np.arange(-5.6,5.7,.8):
        yield slope('keta',x-.14,x+.14,0,9,lambda a,b:soffit(a,b)+.35,.25)
    for j in range(36):
        z = j/4
        for i in range(48):
            x = -6+i/4
            yield slope('bark' if (i+j)%5 else 'cedar',x,x+.25,z,z+.25,
                        lambda a,b:soffit(a,b)+.6,.14)
        for s in (-1,1):
            yield 'renji',block(s*2.35-.04,s*2.35+.04,-.6,min(2.4,z*.4)+1,z,z+.08)
    for s in (-1,1):
        x = s*2.35
        for a,b in ((0,6),(6,9)):
            yield slope('rail',x-.09,x+.09,a,b,lambda u,v:1+np.minimum(2.4,v*.4),.16)
    for j in range(15):
        yield 'step',block(-2.25,2.25,-.6,.16*(j+1),.4*j,.4*(j+1))
    yield 'landing',block(-2.25,2.25,-.6,2.4,6,9)
    yield 'foundation',block(-2.55,2.55,-2,-.6,0,9)
    for j in range(19):
        yield 'windwall',block(3.4,3.62,-2+j*.44,-1.56+j*.44,0,9)


def members():
    stock = list(flight())
    for i in range(10):
        for role,m in stock:
            yield role,m.copy().apply_translation([0,2.4*i,9*i])
        for j in range(4):
            yield 'crag',block(-7-.3*((i+j)%3),4,-10,2.4*i-2,9*i+2.25*j,9*i+2.25*(j+1))
        yield 'snow',block(4,10,-10,2.4*i+4,9*i,9*i+9)
    yield 'crag',block(-20,20,-10,22.7,90,107)
    for role,m in place(shrine(),0,90):
        yield role,m.apply_translation([0,24,0])
