"""Ojiya Sarashi: conjectural winter textile gate and winding galleries.
Y up, metres. Equivalent thick plies; neglect stretch and changing free-span
inventory. Roll cross section conserved; speeds matched at the common tangent.
"""
import numpy as np
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .mino import sleeve
from .sanmon import members as gate
from .woolhall import cut_stock

WINGS = (-34,34)
LANES = tuple(x+i for x in WINGS for i in range(-14,15,4))
H, D = 1.7, 4.
SMALL, LARGE = .43,.92


def fork(w=.07):
    """Twin removable cheeks straddle the journal; one long peg along Z."""
    x = [-.25,-.12,-w,w,.12,.25]
    y = [0,.72,.94-w,.94+w,1.34,2.14]
    z = [-.8,-.725,-.435,-.36,.36,.435,.725,.8]
    def hole(i,j,k):
        return i==2 and j==2
    yield 'root',cut_stock(x,y[:5],z,lambda i,j,k:not hole(i,j,k) and
                          not (j>0 and k in (1,5) and 1<=i<=3))
    for a in (0,4):
        yield 'horn',cut_stock(x,y,z[a:a+4],lambda i,j,k:not hole(i,j,k) and
                              (j==4 or (j>0 and k==1 and 1<=i<=3)))
    yield 'peg',block(-w,w,.94-w,.94+w,-1,1)
    yield 'socket',sleeve(.5,.205,.36,False,True).apply_translation([0,H,0])


def winding(t):
    """Return radii, integrated reel angles, tangent centre, slope and length."""
    u = .5-.5*np.cos(np.pi*t/6)
    area = LARGE**2-SMALL**2
    a,b = np.sqrt(LARGE**2-area*u),np.sqrt(SMALL**2+area*u)
    k = 2*np.pi/.025
    angle = np.arcsin((b-a)/(2*D))
    h = (a+b)/2
    return a,b,k*(LARGE-a),k*(b-SMALL),H+h*np.cos(angle),-h*np.sin(angle),angle,2*D*np.cos(angle)


def reel(radius):
    yield 'arbor',block(-1.85,1.85,-.11,.11,-.11,.11)
    for s in (-1,1):
        yield 'journal',sleeve(.56,.11,.2,True).apply_translation([1.5*s,0,0])
        yield 'rim',sleeve(.09,.11,.99,True).apply_translation([1.155*s,0,0])
        for j in range(8):
            m = block(1.2,1.22,.22,.97,-.05,.05)
            m.vertices[:,0] *= s
            if s<0:
                m.invert()
            c,d = np.cos(j*np.pi/4),np.sin(j*np.pi/4)
            m.vertices[:,1:] = m.vertices[:,1:]@[[c,d],[-d,c]]
            yield 'ray',m
    yield 'drum',sleeve(2.22,.11,.34,True)
    yield 'bolt',sleeve(2.2,.34,radius)


def moving():
    a,b,_,_,y,z,t,length = winding(0)
    for x in LANES:
        for d,r in ((-D,a),(D,b)):
            for role,m in reel(r):
                yield role,m.apply_translation([x,H,d])
        m = block(-1.1,1.1,0,.025,-length/2,length/2)
        m.vertices[:,1:] = m.vertices[:,1:]@[[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]
        yield 'web',m.apply_translation([x,y,z])


def gallery():
    for j in range(120):
        yield 'board',block(-18+.3*j,-17.7+.3*j,-.22,0,-9,9)
    for x in range(-16,17,4):
        yield from place(wedged_bent(7,0,0,10),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,10,7*s,s)
            yield 'queen',block(x-.2,x+.2,9.61,15,3*s-.2,3*s+.2)
        yield 'collar',block(x-.2,x+.2,15,15.4,-4,4)
    for s in (-1,1):
        for y,z in ((10.64,7),(15.4,3)):
            yield 'plate',block(-16.3,16.3,y,y+.36,z*s-.2,z*s+.2)
        for x in range(-14,15,4):
            for j in range(17):
                u = x+.18*(j-8)
                for k in range(16):
                    shade = 'indigo' if (abs(j-8)+k)%8 in (0,1,4) else 'linen'
                    yield shade,block(u-.09,u+.09,4+.32*k,4.32+.32*k,s*7-.025,s*7+.025)
        yield 'gilt',block(-16,16,9.12,9.17,7*s-.06,7*s+.06)
    yield from sori(18,9,6,4.2,10.38,10)
    yield from sori(15,5,4.95,5,15.2,10)
    yield 'ridge',block(-10.3,10.3,20.2,20.74,-.28,.28)


def members():
    yield 'snow',block(-55,55,-1,-.22,-32,12)
    yield from place(gate(),0,0,scale=1.14)
    yield 'approach',block(-15,15,-.22,0,-32,10)
    for x in WINGS:
        yield from place(gallery(),x,0)
    for x in LANES:
        for s in (-1,1):
            for d in (-D,D):
                yield from place(fork(),x+1.5*s,d)
            for j in range(90):
                u = x+s*.91+.13*np.sin(j/10)
                yield 'indigo' if j%18 in (0,2,3) else 'bleach',block(u-.76,u+.76,-.22,-.19,-30+.22*j,-29.78+.22*j)
    yield from moving()
