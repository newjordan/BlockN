"""Panzerhof: the gun-store lane dives beneath the trophy road's upper landing."""
import numpy as np

from .grammar import Bounds, TOL, paved_below
from .historic import Voids, oriented_profile


def armoury(c, X, Y, N, roof):
    def deck(a,b,z,d,h):
        c.slab('pavement',X(a),X(b),N(-d),N(-z),Y(h-.4),Y(h))

    def bed(a,b,z,d,h):
        c.core(X(a),X(b),0,Y(h-.4),N(-d),N(-z),role='curtain')
        deck(a,b,z,d,h)

    bed(60,76,108,113,8)
    bed(70,76,113,118,8)
    bed(71,100,118,134,8)
    bed(100,106,108,118,12)
    for f,z in enumerate((108,113)):
        for i in range(24):
            x = 76+i
            a,b = (8+i/6,8+(i+1)/6) if not f else (16-i/6,16-(i+1)/6)
            h = min(a,b)-.4
            c.core(X(x),X(x+1),0,Y(h),N(-z-5),N(-z),role='curtain')
            for j in range(5):
                profile = [(0,Y(h)),(X(1),Y(h)),(X(1),Y(b)),(0,Y(a))]
                c.mesh('stair',oriented_profile(profile,N(1),'x',X(x),N(-z-j-.5)),
                       panzer=('road',f,i,j))
            for edge in (z,z+4.72):
                c.run('dress','x',X(x+.5),N(-edge-.14),X(1),Y(min(a,b)),Y(max(a,b)+.82),N(.28))
    for x,z,length,h in ((68,108,16,8),(73,113,6,16),(103,108,6,12),(103,118,6,12)):
        c.run('dress','x',X(x),N(-z),X(length),Y(h),Y(h+1),N(.32))
    for x,z,length,h in ((106,109,2,12),(106,117,2,12),(70,115.5,5,16),(71,126,16,8)):
        c.run('dress','z',N(-z),X(x),N(length),Y(h),Y(h+1),X(.32))
    for i in range(5):
        v = Voids(Y(8))
        v.arch(0,X(2.15),Y(8),Y(12),X(.4),f'pass:{i}','rib')
        c.run('gate','x',X(73),N(-113.5-i),X(6),Y(8),Y(15.6),N(1),v,panzer_key=True)
    deck(70,76,113,118,16)
    deck(70,76,118,123,16)
    for i in range(5):
        v = Voids(Y(11))
        v.arch(0,X(2.15),Y(11),Y(12.65),X(.36),f'landing:{i}','web')
        c.run('gate','x',X(73),N(-118.5-i),X(6),Y(11),Y(15.6),N(1),v)
    for x in (70.5,75.5):
        if x == 70.5:
            c.core(X(70),X(71),0,Y(8),N(-123),N(-118),role='curtain')
            c.run('dress','z',N(-120.5),X(x),N(5),Y(16),Y(17),X(.32))
        c.run('gate','z',N(-119 if x>71 else -120.5),X(x),N(2 if x>71 else 5),Y(8),Y(11),X(1))
    c.run('dress','x',X(73),N(-122.85),X(6),Y(16),Y(17),N(.3))
    # Barrel stores with paired carriage beds and bronze tubes on trunnions.
    for z in (122,130):
        for i in range(24):
            v = Voids(Y(8))
            if i < 23:
                v.arch(0,min(N(3 if i else 1.65),Y(3.05)),Y(8),Y(11.5),N(.38),
                       f'gun:{z}:{i}','rib' if not i%4 else 'web')
            c.run('gate','z',N(-z),X(76.5+i),N(8),Y(8),Y(15.6),X(1),v,panzer_key=True)
        for i in range(6):
            x = 79+3.5*i
            for s in (-1,1):
                n = z+1.9*s
                for dx in (-.65,.65):
                    c.run('dress','z',N(-n),X(x+dx),N(.95),Y(8),Y(8.9),X(.41))
                poly = [(N(u),Y(9.2+v)) for u,v in [(-.34,-.15),(-.15,-.34),(.15,-.34),(.34,-.15),
                                                      (.34,.15),(.15,.34),(-.15,.34),(-.34,.15)]]
                for dx in (-.7,.7):
                    c.mesh('cannon',oriented_profile(poly,X(1.4),'z',N(-n),X(x+dx)),panzer=('gun',z,i,s,dx))
    deck(76,100,118,134,16)
    # Superposed open arcades either side of a double-height court.
    for s in (-1,1):
        z = 126+4*s
        deck(76,100,min(z,z+4*s),max(z,z+4*s),23)
        c.run('dress','x',X(86),N(-z-.26*s),X(20),Y(23),Y(24),N(.32))
        for h in (16,23):
            for outer in (False,True):
                v = Voids(Y(h))
                for i in range(6):
                    v.arch(X(4*i-10),X(1.14 if outer else 1.55),Y(h+outer),Y(h+4.3),X(.31),
                           f'court:{s}:{h}:{outer}:{i}','rib')
                c.run('hall' if outer else 'dress','x',X(88),N(-z-3.65*s if outer else -z),
                      X(24),Y(h),Y(h+6.6 if h==16 and not outer else h+7),N(.7),v,panzer_key=True)
            for i in range(1,6):
                x = 76+4*i
                poly = [(X(u),Y(h+3+t)) for u,t in [(-.62,.9),(.62,.9),(.53,-.35),(0,-1),(-.53,-.35)]]
                c.mesh('roof',oriented_profile(poly,N(.22),'x',X(x),N(-z+.45*s)),panzer=('shield',s,h,i))
                for w,d in ((.18,1.32),(.87,.18)):
                    c.run('rib','x',X(x),N(-z+.62*s),X(w),Y(h+3.12-d/2),Y(h+3.12+d/2),N(.12))
        for x in range(76,101,4):
            c.lathe('dress',X(x),N(-126-7.65*s),[(Y(30),X(.44)),(Y(33),X(.05))],sides=8)
    for x in (76.35,99.65):
        v = Voids(Y(16))
        for h in (16,23):
            for z in (-5,0,5):
                door = z==-5 and (x>90 or h==16)
                v.arch(N(-z),N(1.42),Y(h if door else h+1),Y(h+4),N(.35),f'end:{x}:{h}:{z}','rib')
        c.run('hall','z',N(-126),X(x),N(16),Y(16),Y(30),X(.7),v,panzer_key=True)
    deck(96,99.3,122,130,23)
    for x in (96.35,98.95):
        v = Voids(Y(16))
        v.arch(0,min(N(3),Y(3)),Y(16),Y(19),N(.36),f'cross:{x}','rib')
        c.run('dress','z',N(-126),X(x),N(8),Y(16),Y(22.6),X(.7),v)
    c.run('dress','z',N(-126),X(96.2),N(8),Y(23),Y(24),X(.4))
    roof(76,100,-134,-118,30,42)
    # East stair tower, two opposing flights and a full-width half landing.
    bed(100,106,118,134,16)
    for x in (100.2,103,105.8):
        c.run('hall','z',N(-127),X(x),N(8),Y(16),Y(23),X(.36))
    for f in range(2):
        for i in range(20):
            z = 130.6-.4*i if f else 123+.4*i
            h = 16+3.5*f+.175*(i+1)
            c.member('stair',X(100+3*f),X(103+3*f),Y(h-.44),Y(h),N(-z-.4),N(-z),panzer=('step',f,i))
    for z,h in ((131.5,19.1),(133.2,19.1),(119,22.6)):
        c.run('tower','x',X(103),N(-z),X(6),Y(16),Y(h),N(.4))
    deck(100,106,131,134,19.5)
    deck(100,106,118,123,23)
    for z in (118.3,133.7):
        c.run('tower','x',X(103),N(-z),X(6),Y(16),Y(35),N(.6))
    v = Voids(Y(16))
    for i in range(4):
        for j in range(3):
            v.arch(N(4*i-6),N(.84),Y(18+j*6),Y(21+j*6),N(.27),f'watch:{i}:{j}','rib')
    c.run('tower','z',N(-126),X(105.7),N(16),Y(16),Y(35),X(.6),v)
    c.run('tower','z',N(-126),X(100.3),N(16),Y(30),Y(35),X(.6))
    roof(100,106,-134,-118,35,45,axis='z',hip=.4)


def intact(parts):
    keys, pieces = set(),set()
    for p in parts:
        q = p.parameters
        if q.get('panzer_key') and q.get('keystone'):
            keys.add(q['opening_id'])
        if 'panzer' in q:
            pieces.add(q['panzer'])
    return (keys == {f'pass:{i}' for i in range(5)} |
            {f'gun:{z}:{i}' for z in (122,130) for i in range(23)} |
            {f'court:{s}:{h}:{o}:{i}' for s in (-1,1) for h in (16,23) for o in (False,True) for i in range(6)} |
            {f'end:{x}:{h}:{z}' for x in (76.35,99.65) for h in (16,23) for z in (-5,0,5)}
            and pieces == {('road',f,i,j) for f in range(2) for i in range(24) for j in range(5)} |
            {('step',f,i) for f in range(2) for i in range(20)} |
            {('gun',z,i,s,d) for z in (122,130) for i in range(6) for s in (-1,1) for d in (-.7,.7)} |
            {('shield',s,h,i) for s in (-1,1) for h in (16,23) for i in range(1,6)})


def routes():
    def lane(a,b,h,z,d):
        return Bounds((a,h,z),(b,h+2.4,d))
    yield lane(57,76,8,110.6,112.4)
    yield lane(72.2,73.8,8,111,131)
    for z in (122,130):
        yield lane(73,98,8,z-.85,z+.85)
    yield lane(100,104,12,109.5,116.5)
    yield lane(72,76,16,114.5,116.5)
    yield lane(72,74,16,115,121.53)
    yield lane(72,105,16,120.15,121.53)
    yield lane(77,105,23,120.15,121.53)
    for h in (16,23):
        yield lane(97,98.4,h,121,132)
        yield lane(77,98,h,131,132.6)
    yield lane(101,105,19.5,131,133)
    yield lane(101,102.5,16,121,123)
    yield lane(103.4,105,23,121,123)
    for f in range(2):
        for i in range(20):
            z = 130.6-.4*i if f else 123+.4*i
            yield lane(100.6+3*f,102.4+3*f,16+3.5*f+.175*(i+1),z,z+.4)
        for i in range(24):
            z = 109.5+5*f
            yield lane(76+i,77+i,16-i/6 if f else 8+(i+1)/6,z,z+2)


def faults(boxes):
    local = [b for b in boxes if b.high[0]>57 and b.high[2]>108]
    yield from check_routes(local, routes)


def check_routes(local, routes):
    if not local:
        yield from routes()
        return
    low,high = np.array([(b.low,b.high) for b in local]).transpose(1,0,2)
    for lane in routes():
        mask = ((high[:,0]>lane.low[0]+TOL) & (low[:,0]<lane.high[0]-TOL) &
                (high[:,2]>lane.low[2]+TOL) & (low[:,2]<lane.high[2]-TOL))
        beds = np.flatnonzero(mask & (abs(high[:,1]-lane.low[1])<=TOL))
        if (np.any(mask & (high[:,1]>lane.low[1]+TOL) & (low[:,1]<lane.high[1]-TOL))
                or not paved_below(lane,(local[i] for i in beds))):
            yield lane
