"""Hesperides: heated citrus house beyond the Venus cascade. North-positive until reflection."""
from math import ceil, cos, sin, pi
from .grammar import Bounds, paved_below
from .historic import oriented_profile, Voids, hull


CENTER = -34.3
FLUES = (26, 30, 34, 38)


def citrus(c, X, Y, Z):
    def x(a):
        return X(CENTER+a)

    def bed(role, a,b,l,r,h,t, **tags):
        n = ceil((Y(t)-Y(h))/.6)
        for j in range(n):
            c.slab(role,x(a),x(b),Z(-r),Z(-l),Y(h+(t-h)*j/n),Y(h+(t-h)*(j+1)/n),**tags)

    def wall(role, a,b,z,d,h,t, **tags):
        c.run(role,'x',x((a+b)/2),Z(-z),X(b-a),Y(h),Y(t),Z(d),grade='concept',**tags)

    # Keep the cascade bridge's centre light open to the new terrace.
    bed('pavement',-1.8,1.8,20.4,23.6,21.55,22.05)
    for s in (-1,1):
        c.run('dress','z',Z(-22),x(s*1.65),Z(3.2),Y(22.05),Y(23),X(.3))
        c.run('tower','z',Z(-22),x(s*1.5),Z(3.2),Y(-11),Y(21.55),X(.6),grade='concept')

    # Three orders of retaining arches. Intermediate sleepers carry the flue inverts.
    for z in range(24,41,4):
        for level, (lo, spring, top) in enumerate([(-11,-5,0),(0,5,10),(10,15,19.85)]):
            v = Voids(Y(lo))
            for i in range(5):
                v.arch(X((i-2)*7.2),min(X(2.62),Y(3.4)-Y(0)),Y(lo),Y(spring),.44,
                       f'root:{z}:{level}:{i}','rib')
            c.run('tower','x',x(0),Z(-z),X(36),Y(lo),Y(top),Z(1.32),v,grade='concept',hesper=True)
    bed('terrace',-18,18,23.6,40.4,19.85,20.25)
    for z in range(24,41,4):
        wall('tower',-18,18,z,.8,20.25,21.65)
    for z in FLUES:
        # Open stoke mouth to the east, paired refractory cheeks and a separate west chimney.
        bed('rib',-20,18,z-.8,z+.8,20.25,20.45,hearth=z)
        bed('rib',18,21,z-1.2,z+1.2,20.25,20.45)
        for s in (-1,1):
            wall('rib',-18,18,z+s*.64,.32,20.45,21.65,duct=f'{z}:{s}')
            wall('rib',18,21,z+s*1,.4,20.45,21.65)
            wall('hall',-20,-18,z+s*.65,.5,20.45,36)
        for a,h in ((-19.8,20.45),(-18.2,21.65)):
            c.run('rib','z',Z(-z),x(a),Z(.8),Y(h),Y(36),X(.4),grade='concept')
        for h in (33,35.6):
            for s in (-1,1):
                bed('gold',-20.2,-17.8,z+s*.8-.34,z+s*.8+.34,h,h+.3)
        bed('dress',18,21,z-1.2,z+1.2,21.65,22.05)
        for a in (-19,19.5):
            width = 2 if a<0 else 3
            bed('tower',a-width/2,a+width/2,z-1,z+1,-11,20.25)
    bed('pavement',-18,18,23.6,40.4,21.65,22.05)

    for z in (24,32,40):
        for tier,lo in enumerate((22.05,27.45)):
            v = Voids(Y(lo))
            for i in range(9):
                v.arch(X(4*i-16),min(X(1.47),Y(1.98)-Y(0)),Y(lo),Y(lo+2.95),.28,
                       f'orange:{z}:{tier}:{i}','gold' if tier else 'rib')
            c.run('hall','x',x(0),Z(-z),X(36),Y(lo),Y(lo+5),Z(.8),v,hesper=True)
            wall('dress',-18,18,z,1,lo+5,lo+5.4)
            if z!=32:
                if tier and z==40:
                    for a,b in ((-18,-1.47),(1.47,18)):
                        wall('dress',a,b,z,.32,lo,lo+.95)
                elif tier or z==40:
                    wall('dress',-18,18,z,.32,lo,lo+.95)
                for i in range(9):
                    if i==4 and ((z==24 and not tier) or (z==40 and tier)):
                        continue
                    if not tier and z==24:
                        bed('dress',4*i-17.47,4*i-14.53,z-.18,z+.18,lo,lo+.95)
                    for j in (-1,0,1):
                        c.add('pane',(x(i*4-16+j*.94),Y(lo+1.95),Z(-z)),
                              (X(.91),Y(2)-Y(0),Z(.08)))
        for i in range(10):
            a = -18+4*i
            for h in (22.05,27.45):
                for offset,height,width in ((0,.35,.98),(.35,2.28,.54),(2.63,.32,1)):
                    bed('dress',a-width/2,a+width/2,z-.58,z+.58,h+offset,h+offset+height)
    # Two open wells: stepped approaches to transverse bridges at the end bays.
    for l in (24.4,36):
        bed('pavement',-18,18,l,l+3.6,27.05,27.45)
        edge = 27.85 if l<30 else 36.15
        wall('gold',-14,14,edge,.24,27.45,28.4)
        for a in range(-14,15,4):
            bed('hall',a-.33,a+.33,edge-.33,edge+.33,22.05,27.05)
    for s in (-1,1):
        a,b = sorted((s*14,s*18))
        for l in (28,32.4):
            bed('pavement',a,b,l,l+3.6,27.05,27.45)
        for l in (24.4,32.4):
            c.run('hall','z',Z(-l-3.6),x(18*s),Z(7.2),Y(22.05),Y(32.85),X(.6),grade='concept')
        for j in range(30):
            a,b = sorted((s*(5+j*.3),s*(5.3+j*.3)))
            bed('stair',a,b,29,31,22.05,22.23+j*.18,citrus_step=f'{s}:{j}')
    for bay,z in enumerate((28,36)):
        for i in range(81):
            rib = i%9==0
            for k in range(19):
                section=[]
                for j,r in ((k,3.6),(k,4 if rib else 3.72),(k+1,4 if rib else 3.72),(k+1,3.6)):
                    t=pi*j/19
                    section.append((Z(r*cos(t)),Y(32.85+r*sin(t))))
                c.mesh('gold' if rib else 'pane',oriented_profile(section,X(36/81),'z',Z(-z),x((i-40)*36/81)),
                       citrus_roof=(bay,i,k))
    for a in range(-16,17,4):
        for z in (25.5,34,38.6):
            if not a and z==25.5:
                continue
            for h,r,t in ((22.05,.54,.78),(22.85,.85,.85)):
                delta = .4 if r<.6 else .09
                for j in range(2):
                    c.drum('rib',x(a),Z(-z),Y(h+j*delta),Y(h+(j+1)*delta),
                           X(r+j*(t-r)/2),X(r+(j+1)*(t-r)/2))
            bed('tuf',a-.12,a+.12,z-.12,z+.12,23.03,24.55)
            for j in range(12):
                angle=j*pi/6
                c.mesh('leaf',hull([(x(a+r*cos(angle+d)),Y(h),Z(-z+r*sin(angle+d)))
                    for r,d,h in ((0,0,24),(.9,-.32,24.6),(.9,.32,24.6),(1.14,0,24.3),(0,0,25.6))]))
                if not j%2:
                    c.drum('gold',x(a+cos(angle)),Z(-z+sin(angle)),Y(24.2),Y(24.43),X(.13),X(.1))


def intact(parts):
    q = [p.parameters for p in parts]
    return (len({p['opening_id'] for p in q if p.get('hesper') and p.get('keystone')})==129
            and len({tuple(p['citrus_roof']) for p in q if 'citrus_roof' in p})==3078
            and {p['hearth'] for p in q if 'hearth' in p}==set(FLUES)
            and all({p[tag] for p in q if tag in p}=={f'{s}:{i}' for s in sides for i in indices}
                    for tag,sides,indices in [('duct',FLUES,(-1,1)),('citrus_step',(-1,1),range(30))]))


def route():
    def lane(a,b,l,r,y):
        return Bounds((CENTER+a,y,l),(CENTER+b,y+2.1,r))
    yield lane(-.45,.45,16.3,30.5,34.05)
    yield lane(-5,5,29.5,30.5,34.05)
    for s in (-1,1):
        for j in range(30):
            yield lane(*sorted((s*(5+j*.3),s*(5.3+j*.3))),29.5,30.5,34.23+j*.18)
        yield lane(*sorted((s*14,s*16.5)),29.5,30.5,39.45)
        yield lane(s*16-.5,s*16+.5,26,38,39.45)
    for z in (26,38):
        yield lane(-16,16,z-.5,z+.5,39.45)
    for z in FLUES:
        yield Bounds((CENTER-19.3,32.45,z-.3),(CENTER+21,33.45,z+.3))
        yield Bounds((CENTER-19.3,32.45,z-.3),(CENTER-18.7,49,z+.3))


def clear(boxes):
    local=[b for b in boxes if b.low[0]<-13 and b.high[0]>-54 and b.high[1]>=32 and b.high[2]>16]
    return all(paved_below(f,local) and not any(f.intersects(b) for b in local) for f in route())
