"""Gion Hashigo — speculative Kyoto karakuri stair procession. Metres, Y up."""
import numpy as np
from .garan import place, gallery
from .hikone_kaidan import journal
from .kigumi import block
from .yamahoko import float_frame

SITES = [(12*i,4.2,-8+2*abs(i)) for i in range(-4,5)]
N = 17
PITCH = .48


def eye(x,w,r,size,tail=0):
    # Map the outer square alone: a long rear cheek integral with the bearing.
    m = journal(x-w,x+w,r,.4)
    v = m.vertices
    outer = np.max(abs(v[:,1:]),axis=1)>.39
    back = outer & (v[:,2]>.399)
    v[outer,1:] *= size/.4
    v[back,2] += tail
    return m


def fork(r=.11):
    yield 'pivot',journal(-1.8,1.8,r)
    for s in (-1,1):
        for j in (-1,1):
            yield 'cheek',eye(s*(1.35+j*.235),.095,r,.28,2.92)
        yield 'button',journal(s*1.86-.06,s*1.86+.06,.19)


def stringers(r=.11):
    for s in (-1,1):
        for k in range(N+1):
            m = eye(s*1.35,.135,r+.004 if not k else .054,.24)
            # Flatten the last foot to keep its lower corner above grade.
            if k==N:
                v = m.vertices
                outer = np.max(abs(v[:,1:]),axis=1)>.23
                v[outer,1] *= .30
                v[outer & (v[:,2]<0),2] *= .30
            yield 'root' if not k else 'link',m.apply_translation([0,0,-k*PITCH])


def tread():
    yield 'pin',journal(-1.53,1.53,.05)
    yield 'step',block(-1,1,.05,.16,-.165,.175)
    yield 'nose',block(-1,1,.05,.16,-.205,-.165)


def groups():
    for site in SITES:
        yield np.array(site),stringers()
        for k in range(1,N+1):
            yield np.array(site)-[0,0,k*PITCH],tread()


def moving():
    for pivot,parts in groups():
        for role,m in parts:
            yield role,m.apply_translation(pivot)


def members():
    yield 'yard',block(-58,58,-.4,0,-21,22)
    yield from place(gallery(-56,56),0,18)
    for i,(x,h,z) in enumerate(SITES):
        color = ('indigo','scarlet','jade')[i%3]
        for role,m in place(float_frame(color),x,z+8,scale=2):
            a,b = m.bounds
            # Open the front curtain and rail at the musicians' deck.
            if b[1]<=7.1 and a[1]>=4.35 and b[2]<z+4 and abs(m.centroid[0]-x)<2.4:
                continue
            yield role,m
        for role,m in fork():
            yield role,m.apply_translation([x,h,z])
        yield "threshold",block(x-1.02,x+1.02,4.31,4.36,z-.18,z+.4)
        for j in range(10):
            u = z+.4+.28*j
            yield 'landing',block(x-1.02,x+1.02,4.16,4.36,u,u+.28)
        for s in (-1,1):
            yield 'strap',block(x+1.35*s-.33,x+1.35*s+.33,4.48,4.58,z+.4,z+3.2)
    yield from moving()
