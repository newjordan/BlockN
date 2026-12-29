"""Hardanger Naust — speculative Norwegian fleet shed. Y up, metres."""
from core.architectural_geometry import extrude_profile
from .garan import place
from .hardanger import ship
from .kigumi import block


def knee(t=.18):
    """Through knee and downhill-driven wedge between continuous pine cheeks."""
    if not .1 <= t <= .24:
        raise ValueError('wedge heel')
    for z in (-.5,.3):
        yield 'post',block(-.6,.6,0,8,z,z+.2)
    yield 'foot',extrude_profile([(-.6,0),(.6,0),(.6,4.1),(-.6,2.9)],.6)
    yield 'head',extrude_profile([(-.6,3.98),(.6,5.1+t),(.6,8),(-.6,8)],.6)
    yield 'kusabi',extrude_profile([(-.6,3.9),(.6,5.1),(.6,5.1+t),(-.6,3.98)],.6)
    yield 'knee',extrude_profile([(-1,2.5),(4.5,8),(3.5,8),(-1,3.5)],.6)


def crown(x,z):
    u = abs(x)/16
    return 9+14*(1-u*u)+9*(z/40)**6*(1-u)


def course(i):
    """Rebated strake: upper lip rides .1 m over next lower land."""
    a = i*.4
    b = a+.4
    profile = [(a,0),(b,0)]
    if i<39:
        profile += [(b,.11),(b+.1,.11),(b+.1,.25),(b,.25)]
    else:
        profile += [(b,.25)]
    if i:
        profile += [(a+.1,.22),(a+.1,.11),(a,.11)]
    else:
        profile += [(a,.22)]
    return extrude_profile(profile,.4)


def bent():
    for side in (-1,1):
        yield from place(knee(),15*side,0,turn=2 if side>0 else 0)
    yield 'tie',block(-16,16,8,9,-.5,.5)
    for i in range(-40,40):
        a,b = .4*i,.4*(i+1)
        m = block(a,b,0,.8,-.35,.35)
        x,y,z = m.vertices.T
        y[:] = 9+(crown(x,0)-9)*(.94+y*.075)
        if i in (-40,39):
            edge,inner = (a,b) if i<0 else (b,a)
            h = crown(inner,0)
            m = extrude_profile([(edge,9),(inner,9+.94*(h-9)),(inner,h)],.7)
            yield 'heel',extrude_profile([(edge,9),(inner,9),(inner,9+.94*(h-9))],.7)
        yield 'arch',m


def members():
    yield 'sea',block(-39,39,-5,-2,-62,51)
    for i in range(240):
        z = -48+.4*i
        yield 'deck',block(-19,19,-.5,0,z,z+.4)
    for z in range(-36,37,3):
        for x in range(-15,16,5):
            yield 'pile',block(x-.55,x+.55,-4,-.5,z-.55,z+.55)
        for role,m in bent():
            if role in ('arch','heel'):
                x,y,w = m.vertices.T
                y[:] = 9+(y-9)*(1+9*((z+w)/40)**6/(14*(1+abs(x)/16)))
            yield role,m.apply_translation([0,0,z])
    for side in (-1,1):
        for i in range(40):
            stock = course(i)
            for j in range(200):
                m = stock.copy()
                x,y,z = m.vertices.T
                z += -39.8+j*.4
                # Keep the mating tenth on the same chord as its neighbour.
                a = .4*i
                y += crown(a,z)+(x-a)*(crown(a+.4,z)-crown(a,z))/.4
                lip = x>a+.40001
                y[lip] += .1*(crown(a+.8,z[lip])-2*crown(a+.4,z[lip])+crown(a,z[lip]))/.4
                if side<0:
                    m.apply_scale([-1,1,1])
                yield ('gold' if i%10==9 else 'kawara' if i%2 else 'tar'),m
        for i in range(240):
            z = -36+.3*i
            for j in range(16):
                role = 'glass' if j in (10,11,12) and i%10 else ('red','paint')[i%2]
                yield role,block(side*16.1-.09,side*16.1+.09,j*.5,j*.5+.5,z,z+.3)
        for z in (-18,18):
            yield from place(ship(),6*side,z+12.8,scale=.8)
        for end in (-1,1):
            z = end*37
            for i in range(80):
                a,b = sorted((side*i*.2,side*(i+1)*.2))
                h = min(crown(a,z),crown(b,z))
                yield ('cream' if i%8==0 else 'red'),extrude_profile(
                    [(a,9),(b,9),(b,crown(b,z)),(a,crown(a,z))] if h>9 else
                    [(a,9),(b,9),(a if side>0 else b,max(crown(a,z),crown(b,z)))],.2
                ).apply_translation([0,0,z])
                if h>10:
                    yield 'gold',block(a,b,h-.58,h-.24,z+end*.15-.05,z+end*.15+.05)
            yield 'tie',block(*sorted((0,16*side)),8,9,z-.1,z+.1)
