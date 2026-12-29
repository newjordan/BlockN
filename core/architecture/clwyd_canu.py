"""Clwyd Canu — imagined Welsh eisteddfod, answering choirs around an open dais."""
from math import pi, sin, cos, tan
from .woolhall import block, cut_stock

STEP = pi/30
FAN = tan(STEP/2)


def heel(rake=.16):
    """Two folding wedges fill a rectangular eye without tapering the oak bore."""
    if not .08 <= rake <= .23:
        raise ValueError('wedge slope')
    x = [37,37.7,38.3,39]
    y = [12,12.35,13.05,13.4]
    z = [-.9,-.32,.32,.9]
    yield 'fork',cut_stock(x,[11,*y],z,lambda i,j,k:
                            not j or (k!=1 and not (i==1 and j==2)))
    yield 'chord',cut_stock([10,*x,40],y,z[1:3],lambda i,j,k:not(i==2 and j==1))
    for j,role in enumerate(('ash','yew')):
        m = block(37.7,38.3,12.35+.35*j,12.7+.35*j,-1.25,1.25)
        for v in m.vertices:
            if abs(v[1]-12.7)<1e-6:
                v[1] += rake*v[2]
        yield role,m


def neck(x):
    # Interpolate along the sawn facets, including at hanger shoulders.
    a = int(x)
    return 15+17*((42-a)**2+(x-a)*(2*a-83))/34**2


def stave(a,b,y,d,u=-1,v=1,roof=False):
    m = block(a,b,y,y+d,u,v)
    for p in m.vertices:
        p[2] *= p[0]*FAN
        if roof:
            p[1] += neck(p[0])
    return m


def harp(i):
    yield from heel()
    for x,h,w in [(10.5,12,.39),(38,11,.86)]:
        if x==38:
            yield "ishi",block(x-w,x+w,0,1,-w,w)
        yield 'mast',block(x-w,x+w,1,h,-w,w)
    for x in range(10,40):
        width = .22 if x in (10,38) else .065
        m = block(x+.5-width,x+.5+width,13.4,14,-width,width)
        for p in m.vertices:
            if p[1]>13.5:
                p[1] = neck(p[0])-.7
        yield 'string' if width<.1 else 'king',m
    for x in range(8,42):
        m = block(x,x+1,-.7,0,-.31,.31)
        for p in m.vertices:
            p[1] += neck(p[0])
        yield 'neck',m
        for j in range(-4,4):
            role = 'copper' if j in (-4,3) else ('slate','kawara')[x%2]
            yield role,stave(x,x+1,0,.2,j/4,(j+1)/4,True)
    for j in range(-4,4):
        yield 'crest',stave(8,8.3,.2,.45,j/4,(j+1)/4,True)
    for j in range(24):
        x = 12+j
        h = 1+.36*j
        if i%5==0:
            for k in range(2):
                yield 'tread',stave(x+k*.5,x+k*.5+.5,0,h+.18*k)
        else:
            yield 'tier',stave(x,x+1,0,h)
            for k in range(-2,2):
                yield 'bench',stave(x+.48,x+.94,h,.42,k/2,(k+1)/2)
                yield 'back',stave(x+.85,x+.94,h+.42,.44,k/2,(k+1)/2)


def turn(m,i):
    c,s = cos(i*STEP),sin(i*STEP)
    return m.apply_transform([[c,0,-s,0],[0,1,0,0],[s,0,c,0],[0,0,0,1]])


def members():
    yield 'green',block(-46,46,-.5,0,-42,42)
    for i in range(-10,50):
        for j in range(20):
            yield 'board' if j%3 else 'nuki',turn(stave(max(.05,j/2),.5+j/2,0,1),i)
        if i<=10 or 20<=i<=40:
            yield 'board',turn(stave(10,12,0,1),i)
            for role,m in harp(i):
                yield role,turn(m,i)
        else:
            for j in range(5):
                yield 'tread',turn(stave(10+.4*j,10.4+.4*j,0,1-.2*j),i)
