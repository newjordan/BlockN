"""Kanazawa Matsu: winter tea gallery and trained black pines. Y up, metres.
Interpretive castellated post heads; stays are straight, not a tension model.
"""
from math import pi, cos, sin
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def castle_head():
    """Drop the longitudinal rail first; pins cross the four ears at two levels."""
    a = [-.54,-.42,-.32,-.2,.2,.32,.42,.54]
    h = [0,.12,.24,.36,.48,.6,.72]
    def bore(i,j,k):
        return (i in (1,5) and j==4) or (k in (1,5) and j==1)
    yield 'hashira',cut_stock(a,[-5,*h],a,lambda i,j,k:
        not j or (i!=3 and k!=3 and not bore(i,j-1,k)))
    b = [-2,*a[1:-1],2]
    yield 'keta',cut_stock(b,h,[-.2,.2],lambda i,j,k:
        (i!=3 or j<3) and not bore(i,j,3))
    yield 'hari',cut_stock([-.2,.2],h,b,lambda i,j,k:
        (k!=3 or j>=3) and not bore(3,j,k))
    for s in (-.37,.37):
        yield 'highpin',block(s-.05,s+.05,.48,.6,-.7,.7)
        yield 'lowpin',block(-.7,.7,.12,.24,s-.05,s+.05)


def tea():
    head = list(castle_head())
    for x in range(-20,21,4):
        for z in range(-8,9,4):
            yield 'ishi',block(x-.8,x+.8,-1,.3,z-.8,z+.8)
            yield 'pile',block(x-.45,x+.45,.3,1.2,z-.45,z+.45)
            for role,m in head:
                yield role,m.copy().apply_translation([x,7,z])
            yield "girder",block(x-2,x+2,1.2,1.55,z-.26,z+.26)
            for off in (-1.5,-.5,.5,1.5):
                yield "joist",block(x+off-.09,x+off+.09,1.55,1.8,z-2,z+2)
            for j in range(16):
                t = z-2+j*.25
                yield 'board',block(x-2,x+2,1.8,2,t,t+.248)
            for offset in (-1,1):
                u = x+offset
                if abs(x)<20 and abs(z)<8:
                    for v in (-1.5,-.5,.5,1.5):
                        yield 'tatami',block(u-.98,u+.98,2,2.06,z+v-.49,z+v+.49)
                for v in (-1,1):
                    yield 'coffer',block(u-.82,u+.82,7.58,7.68,z+v-.82,z+v+.82)
                    for s in (-.88,.88):
                        yield 'gold',block(u+s-.06,u+s+.06,7.51,7.68,z+v-.94,z+v+.94)
                        yield 'gold',block(u-.82,u+.82,7.51,7.68,z+v+s-.06,z+v+s+.06)
            if abs(z)==8 and x<20 and not (z<0 and -4<=x<4):
                for j in range(10):
                    u = x+.54+j*.292
                    yield 'paper',block(u,u+.292,2,7,z-.06,z+.06)
                    yield 'renji',block(u,u+.04,2,7,z-.1,z-.06)
                for j in range(11):
                    yield 'sill',block(x+.54,x+3.46,2+j*.49,2.06+j*.49,z-.14,z-.1)
    # Curved lower eaves carry snow only on the shallow courses.
    for run,width,base in ((12,24,7.72),(6,21,11.1)):
        def profile(x,z):
            return base+.04*(run-abs(z))**2+.034*(abs(x)-width+5).clip(min=0)**2
        for s in (-1,1):
            if run==12:
                yield "purlin",block(-20,20,9.7,10.02,4*s-.12,4*s+.12)
                for x in range(-20,21,4):
                    yield "strut",block(x-.16,x+.16,7.72,9.7,4*s-.16,4*s+.16)
                yield 'purlin',block(-20,20,7.72,8.1,8*s-.16,8*s+.16)
            if run==6:
                for x in range(-20,21,2):
                    yield 'strut',block(x-.1,x+.1,10.49,11.0,4*s-.1,4*s+.1)
                    if x<20:
                        yield 'paper',block(x+.1,x+1.9,10.49,11,4*s-.05,4*s+.05)
            for j in range(12):
                z = (4+j*2/3 if run==12 else j*.5)
                lo,hi = sorted((s*z,s*(z+(.5 if run==6 else 2/3))))
                for i in range(-width*3,width*3):
                    yield slope('snow' if j>=7 else 'kawara',i/3,(i+1)/3,lo,hi,profile,.21)
                    if i%3==0:
                        yield slope('taruki',i/3,i/3+.16,lo,hi,lambda x,z:profile(x,z)-.26,.26)
    yield 'ridge',block(-16,16,12.75,13.12,-.18,.18)


def pine(h):
    yield 'bank',block(-5,5,-1,.48,-5,5)
    yield 'snow',block(-5,5,.48,.65,-5,5)
    yield 'mast',block(-.19,.19,.65,h,-.19,.19)
    yield 'gold',block(-.32,.32,h,h+.67,-.32,.32)
    yield 'trunk',timber([-.9,.65,0],[-.61,10,0],.38)
    for i in range(36):
        a = i*pi/18
        r = 7.3+cos(5*a)
        y = 4.8+1.9*sin(3*a)+.6*cos(7*a)
        tip = [r*sin(a),y,r*cos(a)]
        yield 'stay',timber([.2*sin(a),h,.2*cos(a)],tip,.052)
        yield 'branch',timber([-.72,7+2*sin(3*a),0],tip,.14)
        for j in range(9):
            t = .51+.06*j
            x,z = tip[0]*t,tip[2]*t
            b = y*t+(7+2*sin(3*a))*(1-t)+.2
            yield 'needles',block(x-.57,x+.57,b-.25,b,z-.57,z+.57)
            yield 'snow',block(x-.54,x+.54,b,b+.12,z-.54,z+.54)


def bridge():
    def arch(x,z):
        return 2+3*(1-((z+28)/18)**2)
    for j in range(144):
        z = -46+j*.25
        yield slope('tread',-3,3,z,z+.25,lambda x,z:arch(x,z)-.2,.2)
        for s in (-1,1):
            x = s*2.7
            yield slope('stringer',x-.21,x+.21,z,z+.25,lambda x,z:arch(x,z)-.68,.48)
            yield slope('red',x-.1,x+.1,z,z+.25,lambda x,z:arch(x,z)+1.1,.19)
            if not j%2:
                yield slope('baluster',x-.08,x+.08,z,z+.16,arch,1.1)
            if not j%12:
                m = block(x-.2,x+.2,-1,1,z,z+.4)
                top = m.vertices[:,1]>0
                m.vertices[top,1] = arch(x,m.vertices[top,2])-.68
                yield 'pile',m


def members():
    yield from tea()
    yield from bridge()
    yield 'landing',block(-4,4,-1,2,-50,-46)
    for s in (-1,1):
        for x,z,h in ((32,0,23),(32,-18,29),(32,-36,18),(12,-22,24),(12,-40,16)):
            yield from place(pine(h),s*x,z)
    yield 'lake',block(-42,42,-1.4,-1,-50,15)
