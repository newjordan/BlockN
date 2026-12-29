"""Adarash — imagined Gondarine feast gallery under a juniper scissor vault. Y up, m."""
from math import pi,tan
from .woolhall import cut_stock,block
from .huanghe import turn


def scissors(draft=.06):
    """Cut both stocks in oblique coordinates u=y-.4z, v=y+.4z.
    The lap occupies the shared rhombus. Drift tapers on all four faces.
    Trim tails plumb and upper ends flush against principal rafters.
    """
    if not .02 <= draft <= .1:
        raise ValueError('drift slope')
    x = [-.48,0,.48]
    a = [-.52,-.18,.18,.52]
    b = [-9.6,*a,6]
    stocks = [('rise',cut_stock(x,a,b,lambda i,j,k:k in (0,4) or i==0 and (j,k)!=(1,2))),
              ('fall',cut_stock(x,b,a,lambda i,j,k:j in (0,4) or i==1 and (j,k)!=(2,1))),
              ('drift',cut_stock([-.94,*x,.94],a[1:3],a[1:3],lambda *_:True))]
    for role,m in stocks:
        x,u,v = m.vertices.copy().T
        for p,q in ((u,v),(v,u)):
            bore = (abs(p)<.4)&(abs(q)<.4)
            p[bore] *= 1+draft*x[bore]/.18
            tail,tip = p==-9.6,p==6
            p[tail] += q[tail]
            p[tip] += q[tip]/3
        m.vertices[:,1] = 17+(u+v)/2
        m.vertices[:,2] = (v-u)/.8
        yield role,m


def bent():
    yield from scissors()
    for s in (-1,1):
        def span(a,b):
            return sorted((s*a,s*b))
        yield 'pad',block(-.76,.76,0,.72,*span(10.8,12.32))
        m = block(-.48,.48,.72,1,*span(11.04,12))
        x,y,z = m.vertices.T
        y[y==1] = 16.48-.4*abs(z[y==1])
        yield 'juniper',m
        for role,a,b,lo,hi,pitch in [('principal',0,14,26,26.6,.8),('shoe',11.04,12,17.52,18,.4)]:
            m = block(-.48,.48,lo,hi,*span(a,b))
            m.vertices[:,1] -= pitch*abs(m.vertices[:,2])
            yield role,m
        m = block(-.48,.48,0,1,*span(11.04,12))
        x,y,z = m.vertices.T
        y[:] = 18+8*y-(.4+.4*y)*abs(z)
        yield 'strut',m
        for j in range(3):
            d,h = 2+4*j,13-1.6*j
            m = block(-.22,.22,h+.22,h+1,*span(d-.22,d+.22))
            _,y,z = m.vertices.T
            y[y>h+.5] = 16.48-.4*abs(z[y>h+.5])
            yield 'drop',m
            yield 'cross',block(-.2,.2,h-.13,h+.22,*span(d-2,d+2))


def ceiling():
    for j in range(-3,3):
        d = 4*j+2
        h = 13.8-.4*abs(d)
        for z in (d-1.84,d+1.84):
            yield 'rail',block(-40,40,h-.5,h-.13,z-.16,z+.16)
        if abs(d)>2:
            z = d-(2 if d>0 else -2)
            yield 'red',block(-40,40,h+.22,h+1.1,z-.12,z+.12)
        for i in range(-20,20):
            x = i*2+1
            yield 'panel',block(x-1,x+1,h-.3,h-.13,d-1.68,d+1.68)
            for k,w in enumerate((.94,.79,.62)):
                for s in (-1,1):
                    a,b = x+s*w,d+s*w*1.65
                    role = ('red','gold','ink')[k]
                    yield role,block(a-.05,a+.05,h-.51,h-.3,d-w*1.65,d+w*1.65)
                    yield role,block(x-w+.05,x+w-.05,h-.51,h-.3,b-.05,b+.05)
            yield 'gold',block(x-.24,x+.24,h-.64,h-.3,d-.24,d+.24)


def turret(h):
    for k in range(24):
        def sector():
            def piece(a,b,r,R):
                m = block(-1,1,a,b,.91,1)
                x,y,z = m.vertices.T
                z *= r+(R-r)*(y-a)/(b-a)
                x *= z*tan(pi/24)
                return m
            for j in range(h//5):
                y = j*5
                yield 'lime',piece(y,y+2,6,6)
                yield 'amber' if k%3==1 else 'lime',piece(y+2,y+4.6,6,6)
                yield 'band',piece(y+4.6,y+5,6.24,6.24)
                yield 'juniper',block(-.19,.19,y+4.6,y+5,6.24,6.65)
            for j in range(20):
                yield ('reed','straw','rush')[j%3],piece(h+j*.6,h+(j+1)*.6,7-.34*j,6.66-.34*j)
        yield from turn(sector(),k*pi/12)
    yield 'gold',block(-.21,.21,h+12,h+14,-.21,.21)


def members():
    yield 'grass',block(-60,60,-3,-2,-38,38)
    yield 'floor',block(-47,47,-2,0,-20,20)
    yield from ceiling()
    for x in range(-40,41,4):
        for role,m in bent():
            yield role,m.apply_translation((x,0,0))
    for s in (-1,1):
        for t in (-1,1):
            for role,m in turret(30+5*s):
                yield role,m.apply_translation((44*s,0,16*t))
        for i in range(12):
            yield 'tread',block(-7,7,-2,-2+(i+1)/6,*sorted((s*(26-i*.5),s*(25.5-i*.5))))
        for i in range(-84,84):
            x = i*.5
            for j in range(29):
                m = block(x,x+.5,26.6,26.92,*sorted((s*j*.5,s*(j+1)*.5)))
                m.vertices[:,1] -= .8*abs(m.vertices[:,2])
                yield ('rush','reed','straw','reed')[(i*7+j)%4],m
            if abs(x+.25)<38:
                for j in range(10):
                    if abs(x+.25)<4 and j<7: continue
                    role = 'amber' if i%8 in (3,4) and j in (4,5,6,7) else 'lime'
                    yield role,block(x,x+.5,j,j+1,s*12.25-.25,s*12.25+.25)
        for y in (2,7,10):
            for a,b in ([(-39,-4),(4,39)] if y==2 else [(-39,39)]):
                yield 'band',block(a,b,y,y+.38,s*12.68-.18,s*12.68+.18)
            for x in range(-37,38):
                if y>2 or abs(x)>4:
                    yield 'juniper',block(x-.17,x+.17,y,y+.38,s*13-.14,s*13+.14)
        for i in range(-24,24):
            z = i*.5
            for j in range(13):
                if j*2+2<=26-.8*max(abs(z),abs(z+.5)):
                    yield 'amber' if i%6==2 and j%3==1 else 'lime',block(s*40.8-.32,s*40.8+.32,j*2,j*2+2,z,z+.5)
        for i in range(-9,10):
            for j in (3,8):
                x,z = i*4,s*j
                yield 'juniper',block(x-.35,x+.35,0,.94,z-.35,z+.35)
                yield 'red',block(x-1.5,x+1.5,.94,1.1,z-.8,z+.8)
                for t in (-1,1):
                    yield 'board',block(x-1.5,x+1.5,0,.45,z+1.4*t-.24,z+1.4*t+.24)
                    for n in range(-3,4):
                        a,b = x+n*.4,z+t*.54
                        yield 'gold',block(a-.15,a+.15,1.1,1.16,b-.15,b+.15)
    yield 'ridge',block(-42,42,26.92,27.42,-.42,.42)
