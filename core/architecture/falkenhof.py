"""Falkenhof: a stepped mews, open flight drum and release spur."""
from math import pi, sin, cos

from .grammar import Bounds
from .historic import Voids, oriented_profile
from .panzerhof import check_routes


TIERS = ((416,19.4), (440,23.4), (464,27.4))
H = TIERS[-1][1]
SIDES = (-1,1)


def mews(c,X,Y,N,roof):
    def spur(a,b,r,h):
        c.core(X(a),X(b),0,Y(h-.4),N(-138-r),N(-138+r),role='crag')
        c.slab('pavement',X(a),X(b),N(-138-r),N(-138+r),Y(h-.4),Y(h),module=1)

    for a,h in TIERS:
        for i in range(20):
            x,y = a-8+i*.4,h-(19-i)*.2
            c.core(X(x),X(x+.4),0,Y(y-.4),N(-140),N(-136),role='crag')
            for s in SIDES:
                z = 138+s
                c.member('stair',X(x),X(x+.4),Y(y-.4),Y(y),N(-z-1),N(-z+1),falcon=('step',a,i,s))
                c.run('tower','x',X(x+.2),N(-138-1.8*s),X(.4),Y(y),Y(y+1),N(.4))
        spur(a,a+16,8,h)
        for s in SIDES:
            # Open four-bay arcade; the outer wall is the back of two banks
            # of nests. Individual pitched stone hoods shelter landing rods.
            v = Voids(Y(h))
            for j in range(4):
                v.arch(X(4*j-6),min(X(1.4),Y(2)),Y(h),Y(h+3.8),X(.36),f'mews.{a}.{s}.{j}','rib')
            c.run('hall','x',X(a+8),N(-138-2.4*s),X(16),Y(h),Y(h+6),N(.8),v)
            c.run('tower','x',X(a+8),N(-138-7.6*s),X(16),Y(h),Y(h+6),N(.8))
            for x in (a+.3,a+15.7):
                v = Voids(Y(h))
                v.arch(0,min(N(1),Y(2)),Y(h+1),Y(h+4),N(.28),f'mews.end.{x}.{s}','rib')
                c.run('gate','z',N(-138-5*s),X(x),N(4.4),Y(h),Y(h+6),X(.6),v)
            roof(a,a+16,-141-5*s,-135-5*s,h+6,h+11,hip=.18)
            z = 138+6.65*s
            for j in range(6):
                x = a+2+2.4*j
                for k in range(2):
                    y = h+.75+2.5*k
                    key = (a,s,j,k)
                    c.member('dress',X(x-.8),X(x+.8),Y(y),Y(y+.2),N(-z-.55),N(-z+.55),falcon=('bed',*key))
                    for t in SIDES:
                        u = x+.86*t
                        c.run('gate','x',X(u),N(-z),X(.24),Y(y+.2),Y(y+1.47),N(1))
                        profile = [(X(x+dx*t),Y(y+dy)) for dx,dy in ((0,1.9),(1.1,1.4),(1.1,1.6),(0,2.1))]
                        c.mesh('spire',oriented_profile(profile,N(1.35),'x',0,N(-z+.1*s)),falcon=('hood',*key,t))
                        u = x+.48*t
                        c.member('press_iron',X(u-.06),X(u+.06),Y(y+.05),Y(y+.17),N(-z+.72*s-.32),N(-z+.72*s+.32))
                    c.member('casement',X(x-.8),X(x+.8),Y(y+.17),Y(y+.31),N(-z+s-.08),N(-z+s+.08),falcon=('rod',*key))

    spur(480,504,12,H)
    r = min(X(12),N(12))
    gaps = [(i*pi,.17,Y(H),Y(H+5)) for i in (0,1)]
    gaps += [(i*pi/12,.081,Y(H+6),Y(H+10)) for i in range(24)]
    c.ring('tower',X(492),N(-138),r,X(1),Y(H),Y(H+11),gaps=gaps)
    c.ring('dress',X(492),N(-138),r+X(.15),X(1),Y(H+11),Y(H+11.6))
    for i in range(24):
        angle = (i+.5)*pi/12
        x,z = X(492)+(r-X(.5))*cos(angle),N(-138)+(r-X(.5))*sin(angle)
        c.lathe('pinnacle',x,z,[(Y(H+11.6),X(.57)),(Y(H+12.2),X(.57)),(Y(H+14),X(.06))])
        x -= X(.55)*cos(angle)
        z -= X(.55)*sin(angle)
        c.member('gate',x-X(.3),x+X(.3),Y(H+5.45),Y(H+5.9),z-N(.3),z+N(.3),falcon=('boss',i))

    # Two parallel arch chains carry the release walk to the lookout.
    for s in SIDES:
        z = 138+1.25*s
        v = Voids(0)
        for j in range(3):
            v.arch(X(8*j-8),min(X(3.2),Y(4)),0,Y(22),X(.62),f'mews.bridge.{s}.{j}','rib')
        c.run('tower','x',X(516),N(-z),X(24),0,Y(H-.4),N(1.5),v)
        c.run('dress','x',X(516),N(-138-1.7*s),X(24),Y(H),Y(H+1),N(.6))
        for x in range(505,528,2):
            c.run('tower','x',X(x),N(-138-1.7*s),X(1),Y(H+1),Y(H+1.8),N(.6))
    c.slab('pavement',X(504),X(528),N(-140),N(-136),Y(H-.4),Y(H),module=1)
    spur(528,540,7,H)
    for s in SIDES:
        z = N(-138-4*s)
        c.ring('tower',X(531),z,X(2.8),X(1),Y(H),Y(36))
        c.ring('spire',X(531),z,X(3),X(.36),Y(36),Y(45),top_radius=X(.44))
        c.lathe('pinnacle',X(531),z,[(Y(45),X(.44)),(Y(47),X(.05))])
        c.run('tower','x',X(534),N(-138-6.75*s),X(12),Y(H),Y(H+1),N(.5))
    for s in SIDES:
        c.run('dress','z',N(-138-4.5*s),X(539.7),N(4),Y(H),Y(H+1),X(.6))


def intact(parts):
    keys,tags = set(),set()
    for p in parts:
        q = p.parameters
        if 'falcon' in q:
            tags.add(q['falcon'])
        if q.get('keystone') and str(q['opening_id']).startswith('mews.'):
            keys.add(q['opening_id'])
    nests = [(a,s,j,k) for a,h in TIERS for s in SIDES for j in range(6) for k in range(2)]
    return len(keys)==42 and tags == ({('step',a,i,s) for a,h in TIERS for i in range(20) for s in SIDES} |
            {('boss',i) for i in range(24)} | {(role,*n) for n in nests for role in ('bed','rod')} |
            {('hood',*n,t) for n in nests for t in SIDES})


def routes():
    def lane(a,b,z,d,h):
        return Bounds((a,h,z),(b,h+2.2,d))
    for a,h in TIERS:
        for i in range(20):
            x = a-8+.4*i
            yield lane(x+.01,x+.39,137,139,h-.2*(19-i))
        yield lane(a,a+16,137,139,h)
        for j in range(4):
            x = a+2+j*4
            yield lane(x-.8,x+.8,133,143,h)
        for z in (134,142):
            yield lane(a+1,a+15,z-.65,z+.65,h)
    yield lane(480,539,137.3,138.7,H)
    yield lane(491,493,128,148,H)
    yield lane(536,538,132,144,H)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>408],routes)
