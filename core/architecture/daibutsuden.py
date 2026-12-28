"""Great Buddha hall study, Y up. Laminated jambs form the arm sockets in situ."""
from math import cos, sin, pi
import trimesh
from .garan import place
from .kigumi import block, sori, solid


def mast(head):
    """Local +Z faces out. Three through-arms with progressively longer tails."""
    yield 'ishi', block(-1,1,0,.55,-1,1)
    for a in (-.75,-.49,.23,.49):
        yield 'cheek', block(a,a+.26,.55,head,-.75,.75)
    foot = .55
    for i in range(3):
        y = head-2.4+.96*i
        yield 'heart', block(-.23,.23,foot,y,-.75,.75)
        yield 'sashihijiki', block(-.23,.23,y,y+.48,-1.4,1.55+i)
        if i<2:
            yield 'masu', block(-.36,.36,y+.48,y+.96,.9+i,1.5+i)
        foot = y+.48
    for y in (1,4,head-3):
        for s in (-1,1):
            yield 'hoop', block(-.8,.8,y,y+.16,s*.775-.025,s*.775+.025)
            yield 'hoop', block(s*.775-.025,s*.775+.025,y,y+.16,-.75,.75)


def tier(a,b,eave,run,rise):
    head = eave+rise*(.48/run+.52/run**2)-.18-.6
    for turn in range(4):
        half,depth = (a,b) if turn%2==0 else (b,a)
        xs = range(-half,half+1,6) if turn%2==0 else range(4-b,b,6)
        for x in xs:
            yield from place(
                place(mast(head),x,depth),0,0,turn)
        def stock():
            yield 'keta', block(-half-1,half+1,head,head+.6,depth+2.8,depth+3.2)
            end = half-.3 if turn%2 else half+.3
            yield 'tie', block(-end,end,head,head+.6,depth-.3,depth+.3)
            if b==10:
                stations = list(xs) if not turn%2 else [-10,*xs,10]
                for l,r in zip(stations,stations[1:]):
                    yield 'sill', block(l+.75,r-.75,16.6,17,depth-.25,depth+.25)
                    yield 'plaster', block(l+.75,r-.75,17,18.5,depth-.1,depth+.1)
                    for j in range(18):
                        u = l+.75+(r-l-1.5)*j/18
                        yield 'renji', block(u,u+.09,18.5,head-3,depth-.08,depth+.08)
            # Lower wall: leave the central southern bay open.
            if b==16:
                stations = list(xs) if not turn%2 else [-16,*xs,16]
                for l,r in zip(stations,stations[1:]):
                    if turn==2 and (l==0 or r==0):
                        continue
                    yield 'panel', block(l+.8,r-.8,0,6,depth-.1,depth+.1)
                    for j in range(25):
                        u = l+.8+(r-l-1.6)*j/25
                        yield 'renji', block(u,u+.073,6,head-3,depth-.08,depth+.08)
                    yield 'lintel', block(l+.8,r-.8,head-3,head-2.5,depth-.2,depth+.2)
        yield from place(stock(),0,0,turn)
    if b==10:
        for x in (-6,0,6):
            yield 'beam', block(x-.36,x+.36,head+.6,head+1.6,-10.3,10.3)
            yield 'king', block(x-.3,x+.3,head+1.6,32,-.3,.3)
        yield 'spine', block(-9,9,32,33,-.35,.35)
    for role,m in sori(a+4,b+4,run,rise,eave,run):
        yield role,m
        if role=='taruki':
            v = m.vertices
            for axis,depth,half in ((2,b,a),(0,a,b)):
                if (abs(abs(v[0,axis])-depth-3)<1e-6 and abs(abs(v[1,axis])-depth-2)<1e-6
                        and abs(v[0,2-axis])<half+.6):
                    w = v.copy()
                    w[1::2] = .84*v[::2]+.16*v[1::2]
                    w[[2,3,6,7]] = w[[0,1,4,5]]
                    w[[0,1,4,5],1] = head+.6
                    yield 'packing', solid(w)


def buddha():
    def oval(x,y,z,w,h,d):
        return trimesh.creation.icosphere(subdivisions=2).apply_scale([w,h,d]).apply_translation([x,y,z])
    yield 'dais', block(-7,7,0,2,-4,7)
    for i in range(36):
        t = i*pi/18
        yield 'lotus', oval(6*cos(t),2.45,1+4*sin(t),.75,.85,.65)
    yield 'robe', oval(0,4,1,6.4,2,4)
    yield 'robe', oval(0,8,1,4.3,5.6,2.7)
    yield 'bronze', oval(0,14,1,2.45,3,2.4)
    yield 'bronze', oval(0,13.7,-1.33,.36,.7,.45)
    yield 'bronze', oval(0,12.82,-1.22,.67,.14,.19)
    yield 'gold', oval(0,15,-1.28,.15,.15,.15)
    for s in (-1,1):
        yield 'hair', oval(s*.94,14.4,-1.16,.62,.1,.19)
        yield 'bronze', oval(s*2.33,13.6,1,.42,1.2,.42)
        yield 'robe', oval(s*3.48,8.6,0,1.36,3.29,1.7)
    yield 'bronze', oval(3,6,-2,2,.53,1.1)
    yield 'bronze', oval(-4,9,-2,1,1.36,.53)
    for j in range(5):
        yield 'bronze', oval(-4.8+.39*j,10.2,-2,.21,1.18-.14*abs(j-2),.26)
    for j in range(6):
        n = 32-5*j
        for i in range(n):
            t = i*2*pi/n
            r = 2.28*cos(.28*j)
            yield 'hair', oval(r*cos(t),15.35+.46*j,1+r*sin(t),.35,.35,.35)
    for s in (-1,1):
        yield 'bronze', block(s*5-.13,s*5+.13,2,3.85,4.86,5.14)
    for i in range(80):
        t = i*pi/40
        yield 'gold', oval(8*cos(t),10+8*sin(t),5,.36,.36,.23)


def members():
    for x in range(-26,26):
        for z in range(-18,18,2):
            yield 'ishi', block(x,x+1,-.38,0,z,z+2)
    yield from tier(24,16,12,9,5)
    yield from tier(18,10,23,13,10)
    yield 'cap', block(-9,9,33,33.18,-1,1)
    yield 'ridge', block(-10,10,33.18,34,-.48,.48)
    for s in (-1,1):
        for i in range(7):
            x = s*(9+.13*i)
            yield 'gold', block(x-.58,x+.58,34+i*.32,34.32+i*.32,-.48,.48)
    yield from buddha()
