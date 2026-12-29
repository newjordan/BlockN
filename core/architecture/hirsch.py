"""Hirschsprung: a drawspan to the hunt hall and three packs of hounds."""
from .grammar import Bounds
from .historic import Voids, oriented_profile
from .panzerhof import check_routes


BAYS = range(316,354,4)
PACKS = ((360,21.4),(378,18.4),(396,15.4))
H = 24.4


def lodge(c,X,Y,N,roof):
    def deck(a,b,z,d,h):
        c.slab('pavement',X(a),X(b),N(-d),N(-z),Y(h-.4),Y(h),module=1)

    def spur(a,b,z,d,h):
        c.core(X(a),X(b),0,Y(h-.4),N(-d),N(-z),role='crag')
        deck(a,b,z,d,h)

    def strip(role,x,y,u,v,z,depth,tag=None):
        # Sloped pin-to-pin ironwork and branching antler mounts.
        poly = [(X(a),Y(b+t)) for a,b,t in ((x,y,0),(u,v,0),(u,v,.16),(x,y,.16))]
        c.mesh(role,oriented_profile(poly,N(depth),'x',0,N(-z)),**({'hunt':tag} if tag else {}))

    spur(298,302,136,148,H)
    c.run('tower','z',N(-142),X(298.3),N(12),Y(H),Y(H+1),X(.6))
    c.run('tower','z',N(-144),X(301.7),N(8),Y(H),Y(H+1),X(.6))
    for i in range(24):
        x = 302+i/2
        c.member('casement',X(x),X(x+.5),Y(24.1),Y(H),N(-140),N(-136),hunt=('leaf',i))
    for s in (-1,1):
        z = 138+1.75*s
        c.member('framing',X(302),X(314),Y(23.5),Y(24.1),N(-z-.2),N(-z+.2))
        for i in range(12):
            x = 302+i
            c.member('press_iron',X(x),X(x+.1),Y(H),Y(H+1),N(-z-.06),N(-z+.06))
            strip('press_iron',x,H+1,x+1,H+1,z,.12)
            strip('press_iron',x,H+i*.5,x+1,H+(i+1)*.5,z,.15,('chain',s,i))

    # Rock spine carries the hall. Six advancing courses per bracket leave
    # the arena wall independent of the weight of the viewing aisle.
    spur(314,354,132,144,H)
    deck(314,354,144,148,H)
    for x in range(315,354,2):
        for k in range(6):
            reach = .65*(k+1)
            c.run('dress','z',N(-144-reach/2),X(x),N(reach),Y(21+k*.5),Y(21.5+k*.5),X(.9))
            c.member('gate',X(x-.45),X(x+.45),Y(21+k*.5),Y(21.5+k*.5),N(-144-reach-.1),N(-144-reach),hunt=('nose',x,k))
    c.run('tower','x',X(334),N(-147.65),X(40),Y(H),Y(H+1.1),N(.7))
    for x in (314.5,353.5):
        v = Voids(Y(H))
        v.arch(0,min(N(1.5),Y(3)),Y(H),Y(28),N(.46),f'hirsch.end.{x}','rib')
        c.run('tower','z',N(-138),X(x),N(10),Y(H),Y(33),X(1),v)
        c.run('tower','z',N(-146),X(x),N(4),Y(H),Y(H+1.1),X(1))
    for z in (132.5,143.5):
        v = Voids(Y(H))
        for x in BAYS:
            v.arch(X(x-334),min(X(1.36),Y(2)),Y(H+(1 if z<138 else 0)),Y(30),X(.33),f'hirsch.{z}.{x}','rib')
        c.run('hall','x',X(334),N(-z),X(40),Y(H),Y(33),N(1),v)
    roof(314,354,-144,-132,33,45,hip=.13)
    for x in range(318,354,4):
        c.run('gate','x',X(x),N(-133.15),X(1.16),Y(27),Y(29),N(.3))
        for s in (-1,1):
            strip('pinnacle',x,28,x+s*1.55,30,133.45,.32,('rack',x,s))
            for i in range(1,5):
                a,b = x+s*i*.3,28+i*.387
                strip('pinnacle',a,b,a+s*.09,b+.84,133.45,.2)
    c.slab('terrace',X(324),X(344),N(-165),N(-145),0,Y(.5))
    for role,r,a,b in [('tower',10,0,15),('dress',10.4,15,16),('tower',10,16,18)]:
        c.ring(role,X(334),N(-155),min(X(r),N(r)),X(1),Y(a),Y(b))
    for x in (318,350):
        c.ring('tower',X(x),N(-149.5),X(2.3),X(.9),0,Y(29))
        c.ring('spire',X(x),N(-149.5),X(2.6),X(.38),Y(29),Y(40),top_radius=X(.45))
        c.lathe('pinnacle',X(x),N(-149.5),[(Y(40),X(.45)),(Y(42),X(.06))])

    for a,h in PACKS:
        for i in range(15):
            x,t = a-6+.4*i,h+.2*(14-i)
            c.core(X(x),X(x+.4),0,Y(t-.4),N(-140),N(-136),role='crag')
            for side in (136,138):
                c.member('stair',X(x),X(x+.4),Y(t-.4),Y(t),N(-side-2),N(-side),hunt=('rise',a,i,side))
            for z in (136,139.5):
                c.run('tower','x',X(x+.2),N(-z-.25),X(.4),Y(t),Y(t+1),N(.5))
        spur(a,a+12,132,144,h)
        for s in (-1,1):
            for z in (138+s*2,138+s*5.7):
                v = Voids(Y(h))
                for x in range(a+2,a+12,4):
                    v.arch(X(x-a-6),min(X(1),Y(1.3)),Y(h+(1 if abs(z-138)>3 else 0)),Y(h+2.5),X(.32),f'hirsch.dog.{x}.{z}','rib')
                c.run('tower','x',X(a+6),N(-z),X(12),Y(h),Y(h+4.4),N(.6),v)
            for x in (a+.3,a+4,a+8,a+11.7):
                c.run('dress','z',N(-138-s*3.85),X(x),N(3.1),Y(h),Y(h+4.4),X(.6))
        roof(a,a+12,-144,-132,h+4.4,h+9,hip=.24)


def intact(parts):
    tags, keys = set(), set()
    for p in parts:
        q = p.parameters
        if 'hunt' in q:
            tags.add(q['hunt'])
        if q.get('keystone') and str(q['opening_id']).startswith('hirsch.'):
            keys.add(q['opening_id'])
    return (len(keys)==58 and tags == {('leaf',i) for i in range(24)} |
            {('chain',s,i) for s in (-1,1) for i in range(12)} |
            {('nose',x,k) for x in range(315,354,2) for k in range(6)} |
            {('rack',x,s) for x in range(318,354,4) for s in (-1,1)} |
            {('rise',a,i,side) for a,h in PACKS for i in range(15) for side in (136,138)})


def routes():
    def lane(a,b,z,d,h=H):
        return Bounds((a,h,z),(b,h+2.2,d))
    yield lane(299,301,137,151)
    yield lane(299,354,137.2,138.8)
    yield lane(315,353,145,147)
    for x in BAYS:
        yield lane(x-.7,x+.7,134,146)
    for a,h in PACKS:
        for i in range(15):
            x = a-6+i*.4
            yield lane(x+.02,x+.38,137,139,h+.2*(14-i))
        yield lane(a,a+12,137,139,h)
        for x in range(a+2,a+12,4):
            yield lane(x-.65,x+.65,133,143,h)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>298],routes)
