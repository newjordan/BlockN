"""Sakai incense clock hall. Speculative civic scale kōdokei; Y up, metres."""
from math import pi, sin, cos, hypot, atan2
from .kigumi import block
from .woolhall import cut_stock
from .chachapoyas import turn
from .stave import _round_stock


def comb(index=0):
    """Twin through suspensions. Sloping key soffits, level bearing faces."""
    yield 'comb',cut_stock([-.18,-.09,.09,.18],[4.5,5],
        [1,1.28,1.52,10.48,10.72,11],lambda i,j,k: i!=1 or k not in (1,3))
    for r in (1.4,10.6):
        rod = cut_stock([-.09,.09],[4.12,4.32,4.5,10],
            [r-.12,r-.08,r+.08,r+.12],lambda i,j,k: j!=1 or k!=1)
        key = block(-.4,.4,4.32,4.5,r-.08,r+.08)
        for role,m in [('hanger',rod),('kusabi',key)]:
            x,y,_ = m.vertices.T
            mask = y==4.32
            y[mask] += .16*x[mask]
            yield role,m
    for j in range(8 if index else 9):
        z = 1.5+j+index/12
        yield 'tooth',block(-.16,.16,5,5.24,z-.06,z+.06)


def intervals():
    """Split the actual polygonal centreline at twelve equal travel distances."""
    points = [(i*pi/48,2+i/96) for i in range(769)]
    def xy(a,r): return r*sin(a),r*cos(a)
    lengths = [hypot(*(u-v for u,v in zip(xy(*p),xy(*q)))) for p,q in zip(points,points[1:])]
    hour = sum(lengths)/12
    elapsed = n = 0
    for p,q,d in zip(points,points[1:],lengths):
        if n<11 and elapsed+d>hour*(n+1):
            t = (hour*(n+1)-elapsed)/d
            x,z = (a+t*(b-a) for a,b in zip(xy(*p),xy(*q)))
            mid = atan2(x,z),hypot(x,z)
            yield n,p,mid
            n += 1
            p = mid
        yield n,p,q
        elapsed += d


def track():
    for n,p,q in intervals():
        for role,l,h,y,t in [('bronze',-.24,.24,5,.09),('lip',-.24,-.18,5.09,.17),
                             ('lip',.18,.24,5.09,.17),('ash',-.18,.18,5.09,.08),
                             ('amber' if n%2 else 'cinnabar',-.06,.06,5.17,.07)]:
            m = block(0,1,y,y+t,l,h)
            x,_,z = m.vertices.T
            for end,(a,r) in enumerate((p,q)):
                sel = x==end
                x[sel],z[sel] = (r+z[sel])*sin(a),(r+z[sel])*cos(a)
            yield role,m


def roof(a,b,height,rows):
    def sheet(u,v,r,s,y,t):
        m = block(u,v,y,y+t,r,s)
        x,h,z = m.vertices.T
        x *= z
        h += height-.51*(z-a)+.004*x*x+.022*(z-a)**2
        return m
    for j in range(80):
        u = j/40-1
        for k in range(6):
            yield 'taruki',sheet(u,u+.009,a+k*(b-a)/6,a+(k+1)*(b-a)/6,-.27,.27)
        for k in range(rows):
            r = a+(b-a)*k/rows
            yield 'kawara',sheet(u,u+.02495,r,r+(b-a)/rows,0,.14)
    for s in (-1,1):
        for k in range(rows):
            r = a+(b-a)*k/rows
            yield 'ridge',sheet(*sorted((s*.98,s)),r,r+(b-a)/rows,.14,.3)
    for j in range(80):
        yield 'fascia',sheet(j/40-1,(j+1)/40-1,b-.14,b,-.45,.18)


def facade():
    yield from roof(.3,16,18,46)
    yield from roof(13,22,10.65,28)
    for j in range(-4,5):
        x = j*4
        yield 'hashira',block(x-.32,x+.32,0,7.6,17.68,18.32)
        yield 'nuki',block(x-2,x+2,6.2,6.65,17.8,18.2)
        cap = block(x-.66,x+.66,8.38,9,17.55,18.45)
        u,h,v = cap.vertices.T
        top = h==9
        h[top] = 10.38-.51*(v[top]-13)+.004*u[top]**2+.022*(v[top]-13)**2
        yield 'masu',cap
        for k in range(3):
            w = .5+.27*k
            yield 'hijiki',block(x-w,x+w,7.6+.26*k,7.86+.26*k,17.4,18.6)
    for j in range(-4,4):
        if j in (-1,0): continue
        x = j*4+.32
        yield 'plaster',block(x,x+3.36,0,2,17.9,18.1)
        for k in range(16):
            u = x+.21*k
            yield 'renji',block(u,u+.09,2,6.2,17.94,18.06)
        for k in range(5):
            yield 'sill',block(x,x+3.36,2+k*.84,2.1+k*.84,18.06,18.16)
    for j in range(-3,4):
        x = j*4
        yield 'pillar',block(x-.33,x+.33,0,14.7,13.67,14.33)
        yield 'plaster',block(x-1.67,x+1.67,9,11,13.76,13.92)
        for k in range(12):
            u = x-1.68+.28*k
            yield 'renji',block(u,u+.1,11,14.4,13.9,14.1)
        yield 'nuki',block(x-2,x+2,14.4,14.88,13.6,14.4)
        yield 'masu',block(x-.62,x+.62,14.88,14.97+.004*x*x,13.6,14.4)
    for j in range(7):
        yield 'tread',block(-3.6,3.6,-1.4,-j*.2,20+j*.4,20.4+j*.4)


def members():
    yield 'ishi',block(-20,20,-1.4,-.18,-20,20)
    for j in range(100):
        for k in range(8):
            yield 'board',block(-20+5*k,-15+5*k,-.18,0,-20+.4*j,-19.601+.4*j)
    for i in range(4):
        for role,m in facade():
            yield role,turn(m,i*pi/2)
    yield 'shinbashira',_round_stock((0,0,0),(0,20,0),.76)
    for i in range(12):
        a = i*pi/6
        yield 'spoke',turn(block(-.19,.19,10,10.84,.73,12.5),a)
        yield 'column',turn(block(-.3,.3,0,10,11.7,12.3),a)
        for role,m in comb(i):
            yield role,turn(m,a)
    yield from track()
