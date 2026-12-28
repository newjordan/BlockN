"""Venus grotto and winter garden on a three-storey ravine viaduct."""
import math

from .grammar import Bounds, paved_below
from .historic import Voids, hull, oriented_profile


def winter_garden(c, X, Y, Z):
    c.PALETTE.update(stream=(67,186,198,255), pane=(139,189,199,255),
                     tuf=(103,89,85,255), leaf=(42,124,74,255))

    def block(role, a,b, l,r, low,high, **tags):
        if role == 'stream':
            c.add(role,(X((a+b)/2),Y((low+high)/2),Z(-(l+r)/2)),
                  (X(b-a),Y(high)-Y(low),Z(r-l)),**tags)
            return
        n = math.ceil((Y(high)-Y(low))/.65)
        for i in range(n):
            c.slab(role,X(a),X(b),Z(-r),Z(-l),Y(low+(high-low)*i/n),
                   Y(low+(high-low)*(i+1)/n),module=1.25,**tags)

    # Four parallel walls: the second bears the heavy cistern lip directly.
    for i,x in enumerate((-39.6,-36,-32.5,-29)):
        c.run('tower','z',Z(-12.9),X(x),Z(15),Y(-10),Y(2),X(1),grade='concept')
        for j,(lo,hi) in enumerate(((2,9),(9,15.5),(15.5,21.55))):
            v = Voids(Y(lo))
            for k in range(3):
                v.arch(Z(4.8*(k-1)), min(Z(1.78),Y(2.1)-Y(0)),Y(lo),Y(lo+3.3),.3,
                       f'bridge:{i}:{j}:{k}','dress')
            c.run('tower','z',Z(-12.9),X(x),Z(15),Y(lo),Y(hi),X(.9),v,venus=True)
    for level in (9,15.5,21.55):
        c.slab('cornice',X(-40.2),X(-28.4),Z(-20.55),Z(-5.4),Y(level-.38),Y(level))
    c.slab('pavement',X(-40),X(-28.6),Z(-20.4),Z(-5.4),Y(21.55),Y(22.05))

    # South-facing conservatory, three tall lights and an axial garden door.
    for z,n in ((13,2),(20,3)):
        v = Voids(Y(22.05))
        for k in range(n):
            at = X((k-(n-1)/2)*10.6/n)
            radius = min(X(1.35),Y(1.55)-Y(0))
            v.arch(at,radius,Y(22.05),Y(24.7),.23,f'garden:{z}:{k}','gold')
            if z==20 and k!=1:
                for m in (-1,0,1):
                    c.add('tracery',(X(-34.3)+at+m*radius*.5,Y(23.375),Z(-20)),
                          (X(.09),Y(2.65)-Y(0),Z(.13)))
                for side in (-1,1):
                    c.add('pane',(X(-34.3)+at+side*radius/2,Y(23.375),Z(-20.12)),
                          (radius,Y(2.65)-Y(0),Z(.07)))
        c.run('hall','x',X(-34.3),Z(-z),X(11.4),Y(22.05),Y(26.6),Z(.7),v,venus=True)
    for x in (-39.7,-28.9):
        c.run('tower','z',Z(-9.2),X(x),Z(7.6),Y(22.05),Y(26.6),X(.6))
        c.run('dress','z',Z(-16.5),X(x),Z(7),Y(22.05),Y(23),X(.6))
        for i in range(12):
            d = (i-5.5)*.55
            h = 26.6+2.3*math.sqrt(1-((abs(d)+.275)/3.5)**2)
            block('pane',x-.07,x+.07,16.5+d-.275,16.5+d+.275,23,h)
            block('gold',x-.1,x+.1,16.5+d-.275,16.5+d-.2,23,h)
    # Two transverse barrels share a spring line but not their fabric.
    for bay,mid,half in ((0,9.2,3.8),(1,16.5,3.5)):
        for row in range(25):
            rib = row%4==0
            for k in range(17):
                poly = []
                for j,o in ((k,0),(k,1),(k+1,1),(k+1,0)):
                    a = math.pi*j/17
                    t = o*(.39 if not bay else .23 if rib else .07)
                    poly.append((Z((half-.14+t)*math.cos(a)),Y(26.6+(2.3+t)*math.sin(a))))
                mesh = oriented_profile(poly,X(.456),'z',Z(-mid),X(-40+(row+.5)*.456))
                c.mesh(('gold' if bay else 'rib') if rib else ('pane' if bay else 'tuf'),
                       mesh, winter_ring=(bay,row,k))

    # Tank full to a notched weir. The rock face is broken into inclined beds.
    block('tuf',-39.4,-35.7,5.4,12.65,22.05,24.6)
    for z in (5.6,12.45):
        block('tuf',-39.4,-35.7,z-.2,z+.2,24.6,25.8)
    for i in range(4):
        for j in range(7):
            a,b = -39.4+.825*i,5.8+6.45*j/7
            c.add('stream',(X(a+.4125),Y(25.025),Z(-b-6.45/14)),
                  (X(.825),Y(.85)-Y(0),Z(6.45/7)),headwater=(i,j))
    for a,b in ((5.8,8.4),(10,12.25)):
        block('dress',-36.1,-35.7,a,b,24.6,25.8)
    block('tuf',-36.1,-35.7,8.4,10,24.6,25.32)
    for i in range(8):
        y = 25.32-i*.39
        x = -35.7+i*.18
        for j in range(10):
            d = 5.7+j*.69
            reach = .18 if j in (3,4,5,6) else .32+.25*math.sin(3*i+j)
            c.mesh('tuf',hull([(X(u),Y(h),Z(-s)) for s in (d,d+.69)
                               for u,h in ((-35.7,y-.39),(x+reach,y-.39),(x+reach*.8,y),(-35.7,y))]))
        block('stream',-36.1 if not i else x,x+.26,8.4,10,y,y+.13,spill=(i,0))
        block('stream',x+.18,x+.26,8.4,10,y-.39,y,spill=(i,1))
    for i in range(5):
        block('stream',-34.26,-33.6,7.2+i*.8,8+i*.8,22.05,22.2,pool=i)
    for z in (7.1,11.3):
        block('dress',-35,-33.4,z-.1,z+.1,22.05,22.38)
    block('dress',-33.6,-33.4,7,11.4,22.05,22.38)
    # Stone jardinières with radial sprays.
    for x in (-38,-35.5,-33,-30.5):
        for z in (14.4,18.65):
            if (z==14.4 and x==-30.5) or (z==18.65 and x in (-35.5,-33)):
                continue
            for a,b,r,s in ((0,.24,.53,.53),(.24,.87,.32,.61),(.87,1,.65,.65)):
                c.drum('rib',X(x),Z(-z),Y(22.05+a),Y(22.05+b),X(r),X(s))
            for j in range(13):
                t = j*2.4
                c.mesh('leaf',hull([(X(x+r*math.cos(t+dt)),Y(y),Z(-z+r*math.sin(t+dt)))
                                    for r,dt,y in ((0,0,22.97),(.56,-.32,23.7),(.56,.32,23.7),
                                                   (.55,0,23.9),(1,0,23.6+.38*(j%4)))]))


def intact(parts):
    keys, rings, spill, pool = set(), set(), set(), set()
    head = 0
    for p in parts:
        q = p.parameters
        if q.get('venus') and q.get('keystone'):
            keys.add(q['opening_id'])
        if 'winter_ring' in q:
            rings.add(tuple(q['winter_ring']))
        if 'spill' in q:
            spill.add(tuple(q['spill']))
        if 'pool' in q:
            pool.add(q['pool'])
        head += 'headwater' in q
    return head == 28 and len(keys)==41 and len(rings)==850 and len(spill)==16 and len(pool)==5


def route():
    for x,z,u,v in [(-33.21,3, .42,4),(-32,6.6,1.6,.4),(-31.65,10,.42,3.8),
                    (-31,14.65,.95,.42),(-30.3,15.6,.42,1.35),(-34.3,16.55,4.65,.42)]:
        yield Bounds((x-u,34.05,z-v),(x+u,36.15,z+v))


def clear(boxes):
    local = [b for b in boxes if b.low[0]<-28 and b.high[0]>-40 and b.high[1]>=34 and b.low[1]<37]
    return all(paved_below(f,local) and not any(f.intersects(b) for b in local) for f in route())
