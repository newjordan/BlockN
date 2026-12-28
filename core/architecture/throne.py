"""Western Palas in ridge coordinates, before the bend towards the lake."""
import math

from .historic import Voids, hull, oriented_profile
from .grammar import Bounds, paved_below


def throne_hall(c, X, Y, Z):
    c.PALETTE.update(rib=(160,66,47,255), web=(240,194,101,255), pavement=(115,93,86,255))
    c.PALETTE.update(lapis=(34,65,108,255), serpent=(38,115,103,255), gold=(226,157,48,255))
    # A single party wall replaces both overlapping glazed gables.
    door = Voids(Y(0))
    door.arch(0, min(Z(1.45), Y(1.6)-Y(0)), Y(22.05), Y(24.45), .26, 'procession', 'rib')
    c.run('hall','z',Z(3),X(-45),Z(23),Y(0),Y(33.8),X(.76),door,grade='concept',royal=True)
    for z in (-6,-2,3,8,12):
        c.run('hall','x',X(-57),Z(z),X(24),Y(0),Y(21.6),Z(.86),grade='concept')
    c.slab('pavement',X(-69),X(-45),Z(-8.5),Z(14.5),Y(21.6),Y(22.05))
    for side in (-1,1):
        z = 3+side*5
        for tier,(floor,spring,top,n) in enumerate(((22.05,24.45,26.35,5),(26.75,29.1,31,10))):
            v = Voids(Y(floor))
            pitch = X(18)/n
            for i in range(n):
                v.arch((i+.5-n/2)*pitch,min(.37*pitch,Y(1.5)-Y(0),1.12),Y(floor),Y(spring),.2,
                       f'royal:{side}:{tier}:{i}','rib')
            c.run('dress','x',X(-54),Z(z),X(18),Y(floor),Y(top),Z(.8),v,royal=True)
            # Engaged porphyry shafts carry the projecting imposts on the nave face.
            for pier in range(n+1):
                x = X(-63)+pier*pitch
                r = min(X(.31 if not tier else .19), Z(.31 if not tier else .19))
                profile = [(floor,1.32),(floor+.16,1.32),(floor+.31,.92),
                           (spring-.37,.78),(spring-.29,1),(spring-.1,1.42),(spring,1.42)]
                for j, ((lo,u),(hi,vv)) in enumerate(zip(profile,profile[1:])):
                    c.drum(('gold','dress','serpent' if tier else 'rib','gold','dress','gold')[j],
                           x,Z(z-side*.4),Y(lo),Y(hi),r*u,r*vv,
                           imperial_order=(side,tier,pier,j))
        # Turn inboard before reaching the great round tower.
        for a,b,width in [(-63,-59.85,6.5),(-59.85,-52.05,2.45),(-52.05,-45,6.5)]:
            c.slab('web',X(a),X(b),*sorted((Z(z),Z(z+side*width))),Y(26.35),Y(26.75))
        c.run('rib','x',X(-55.25),Z(z),X(15.5),Y(26.75),Y(27.65),Z(.26))
    c.slab('web',X(-47.5),X(-45),Z(-2),Z(8),Y(26.35),Y(26.75))
    c.run('rib','z',Z(3),X(-47.4),Z(10),Y(26.75),Y(27.65),X(.2))
    for side in (-1,1):
        for i in range(26):
            h = 4.7*(i+1)/26
            c.ashlar('stair',(X(-59.70+.30*i),Y(22.05+h/2),Z(3+side*8.55)),
                     (X(.30),Y(h)-Y(0),Z(2.2)),royal_rise=(side,i))
        for offset in (7.45,9.65):
            c.run('rib','x',X(-55.95),Z(3+side*offset),X(7.8),Y(22.05),Y(27.65),Z(.2))
    # Three parallel segmental vaults share the arcade heads.
    for band in (-1,0,1):
        half = 3.25 if band else 5
        for row in range(20):
            for k in range(17):
                poly = []
                for j,o in ((k,0),(k,1),(k+1,1),(k+1,0)):
                    t = math.pi*j/17
                    poly.append((Z((half-.32+.64*o)*math.cos(t)),Y(31+(1.45+1.95*(not band)+.55*o)*math.sin(t))))
                mesh = oriented_profile(poly,X(.9),'z',Z(3+8.25*band),X(-62.55+.9*row))
                c.mesh('rib' if row%4==0 else 'web',mesh,royal_vault=(band,row,k))
    # Radial apse beds continue up into the gold half dome.
    for j in range(21):
        angles = [math.pi*(.5+k/21) for k in (j,j+1)]
        def wedge(profile,role,ring):
            c.mesh(role,hull([(X(-63+r*math.cos(t)),Y(y),Z(3+r*math.sin(t)))
                              for t in angles for r,y in profile]),conch=(j,ring))
        for i in range(15):
            wedge([(r,22.05+8.95*k/15) for k in (i,i+1) for r in (4.6,5.4)],'dress',i)
        for i in range(8):
            wedge([(r*math.cos(k*math.pi/16),31+(3.4+.55*o)*math.sin(k*math.pi/16))
                   for k in (i,i+1) for o,r in enumerate((4.6,5.4))], 'rib' if j%5==0 else 'web',15+i)
    for i in range(6):
        c.slab('dress' if i%2 else 'rib',X(-66),X(-61.8-.32*i),Z(.25),Z(5.75),
               Y(22.05+.16*i),Y(22.21+.16*i-(.07 if i==5 else 0)),dais=i)
    # Flush opus sectile: eight-pointed star and a double fretted border.
    for i in range(13):
        for j in range(27):
            u,v = abs(i-6),abs(j-13)
            if u==6 or v==13:
                role = 'gold' if (i+j)%2 else 'rib'
            elif max(u,v)<=2 or u+v<=4:
                role = 'gold' if max(u,v)>1 else 'rib'
            elif v>=7 and abs(v-9)+u<=3:
                role = 'serpent' if abs(v-9)+u<3 else 'dress'
            else:
                role = 'lapis'
            c.add(role,(X(-66+(i+.5)*2.6/13),Y(22.975),Z(.25+(j+.5)*5.5/27)),
                  (X(.2),Y(.07)-Y(0),Z(5.5/27)),tessera=(i,j))
    # High-backed seat with stepped shoulders and a pair of gilded arm rests.
    def seat(role,x,y,z,w,h,d,index):
        c.add(role,(X(x),Y(y+h/2),Z(z)),(X(w),Y(h)-Y(0),Z(d)),cathedra=index)
    seat('rib',-65.3,23.01,3,1,.42,1.6,0)
    seat('gold',-65.3,23.43,3,1.04,.1,1.64,1)
    for i in range(-3,4):
        seat('lapis',-65.68,23.53,3+.22*i,.24,1.75-.2*abs(i),.22,5+i)
        seat('gold',-65.68,25.28-.2*abs(i),3+.22*i,.26,.14,.22,12+i)
    for side in (-1,1):
        seat('gold',-65.17,23.53,3+.67*side,.78,.34,.22,16+(side+1)//2)


def intact(parts):
    keys, vault, apse, steps, dais = set(),set(),set(),set(),set()
    finishes = {tag:set() for tag in ('imperial_order','tessera','cathedra')}
    for p in parts:
        q = p.parameters
        for tag in finishes.keys() & q.keys():
            finishes[tag].add(tuple(q[tag]) if tag!='cathedra' else q[tag])
        if q.get('royal') and q.get('keystone'):
            keys.add(q['opening_id'])
        for tag, group in [('royal_vault',vault),('conch',apse)]:
            if tag in q:
                group.add(tuple(q[tag]))
        if 'royal_rise' in q:
            steps.add(tuple(q['royal_rise']))
        if 'dais' in q:
            dais.add(q['dais'])
    return (len(keys)==31 and len(vault)==1020 and len(apse)==483 and len(dais)==6
            and steps=={(s,i) for s in (-1,1) for i in range(26)}
            and len(finishes['imperial_order'])==204 and len(finishes['tessera'])==351
            and finishes['cathedra']==set(range(18)))


def route():
    # Canonical coordinates after the same ridge bend as the outer shell.
    def foot(x,z,y=22.05,w=.42):
        a = x+(.8-.165*(z-3))*max(0,(-45-x)/24)
        b = -z-(x+45)*.155
        return Bounds((a-w,y+12,b-.42),(a+w,y+14.05,b+.42))
    for i in range(43):
        yield foot(-40-.5*i,3)
    for side in (-1,1):
        z = 3+8.55*side
        for i in range(19):
            yield foot(-61,3+side*8.55*i/18)
        for i in range(2):
            yield foot(-61+.5*i,z)
        for i in range(26):
            yield foot(-59.70+.30*i,z,22.05+4.7*(i+1)/26,.025)
        for i in range(6):
            yield foot(-51.55,z-.40*i*side,26.75)
        for i in range(12):
            yield foot(-51.55+.5*i,3+6.55*side,26.75)
    for i in range(29):
        yield foot(-46.05,-3.55+13.1*i/28,26.75)
    for i in range(6):
        yield foot(-61.96-.32*i,3,22.21+.16*i,.045)
    yield foot(-64.1,3,23.01,.25)


def clear(boxes):
    nearby = [b for b in boxes if b.low[0]<-39 and b.high[1]>33 and b.low[1]<41]
    return all(paved_below(f,nearby) and not any(f.intersects(b) for b in nearby) for f in route())
