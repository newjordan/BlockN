"""Lazarett: isolate the fever wards on a second spur beyond Schildrad."""
from .grammar import Bounds
from .historic import Voids, oriented_profile
from .panzerhof import check_routes


BAYS = range(253, 298, 6)
LEVELS = (18.4, 24.4)


def infirmary(c, X, Y, N, roof):
    def deck(a, b, z, d, h):
        c.slab('pavement', X(a), X(b), N(-d), N(-z), Y(h-.4), Y(h))

    def arcade(role, a, b, z, depth, h, top, spring, radius, centers, sill=0):
        mid = (a+b)/2
        v = Voids(Y(h))
        for x in centers:
            v.arch(X(x-mid), min(X(radius), Y(top-spring-.46)), Y(h if z == 158.36 and x == 248 else h+sill), Y(spring),
                   X(.36), f'ward:{z}:{h}:{x}', 'rib')
        c.run(role, 'x', X(mid), N(-z), X(b-a), Y(h), Y(top), N(depth), v, ward_key=True)

    # Four deep parallel leaves under the covered quarantine crossing.
    for j in range(4):
        arcade('tower',226,250,158.5+j,1,0,18,12,3.25,(230,238,246))
    deck(226,250,158,162,18.4)
    for z in (158.36,161.64):
        arcade('dress',226,250,z,.72,18.4,24,21.3,1.5,range(228,250,4),1)
    roof(226,250,-162,-158,24,27,hip=.08)

    # A flooded chamber cut between two rock shoulders. Transverse arches
    # align directly beneath the division between each pair of bed bays.
    c.core(X(250),X(298),0,Y(3),N(-168),N(-152),role='crag')
    c.slab('cannon',X(251),X(297),N(-167),N(-153),Y(3),Y(3.2))
    for z in (152.5,167.5):
        arcade('crag',250,298,z,1,3,18,13,1.2,BAYS,6)
    for x in range(250,299,6):
        v = Voids(Y(3.2))
        for z in (156.5,163.5):
            v.arch(N(160-z),min(N(2.85),Y(4)),Y(3.2),Y(13),N(.45),f'tank:{x}:{z}','rib')
        c.run('crag','z',N(-160),X(max(250.5,min(297.5,x))),N(14),Y(3.2),Y(18),X(1),v,ward_key=True)
    for x in range(250,299,6):
        for j in range(3):
            d = 5-j*1.5
            width = 1-j*.2
            for k in (-1,0,1):
                c.run('crag','z',N(-168-d/2),X(x+k*width),N(d),Y(j*6),Y(j*6+6),X(width))
        c.lathe('pinnacle',X(x),N(-168.7),[(Y(18),X(.75)),(Y(20),X(.08))])

    for h in LEVELS:
        deck(250,298,152,168,h)
        for z in (152.5,156,164,167.5):
            outside = z in (152.5,167.5)
            arcade('hall' if outside else 'dress',250,298,z,1 if outside else .7,h,h+5.6,
                   h+2.9,2.13,BAYS,1 if outside else 0)
        for x in (250.5,297.5):
            v = Voids(Y(h))
            v.arch(0,min(N(1.6),Y(2)),Y(h if (x==250.5)==(h==18.4) else h+1),
                   Y(h+3),N(.36),f'end:{x}:{h}','rib')
            c.run('tower','z',N(-160),X(x),N(14),Y(h),Y(h+5.6),X(1),v,ward_key=True)
        for x in BAYS:
            for z in (157,161):
                for sign in (-1,1):
                    u = x+1.35*sign
                    for k in range(2):
                        c.member('gate',X(u-.55),X(u+.55),Y(h),Y(h+.54),N(-z-k-1),N(-z-k),
                                 cot=(h,x,z,sign,k))
                    p = z if z==157 else z+1.5
                    c.member('gable',X(u-.48),X(u+.48),Y(h+.54),Y(h+.76),N(-p-.5),N(-p))
    deck(250,298,152,168,30.4)
    roof(250,298,-168,-152,30.4,42,hip=.15)
    for x in (256,268,280,292):
        c.ring('tower',X(x),N(-160),X(1.5),X(.7),Y(37),Y(43))
        c.ring('dress',X(x),N(-160),X(1.8),X(.8),Y(43),Y(43.5))
        c.ring('spire',X(x),N(-160),X(1.9),X(.32),Y(43.5),Y(46),top_radius=X(.55))
        c.lathe('pinnacle',X(x),N(-160),[(Y(46),X(.55)),(Y(47.5),X(.05))])

    # Level turnaround courts; the two stretcher tracks share a 1:8 grade.
    for a,h in zip((246,298),LEVELS):
        end = 158 if a==246 else 162
        c.core(X(a),X(a+4),0,Y(h-.4),N(-end),N(-148),role='tower')
        deck(a,a+4,148,end,h)
        c.run('tower','z',N(-(148+end)/2),X(a+.4 if a==246 else a+3.6),N(end-148),Y(h),Y(h+1),X(.8))
    for i in range(48):
        x,h = 250+i,18.4+i/8
        c.core(X(x),X(x+1),0,Y(h-.5),N(-152),N(-148),role='tower')
        for j in range(4):
            top = h+(1 if j in (0,3) else 0)
            poly = [(0,Y(h-.5)),(X(1),Y(h-.5)),(X(1),Y(top+.125)),(0,Y(top))]
            c.mesh('stair',oriented_profile(poly,N(1),'x',X(x),N(-148.5-j)),track=(i,j))


def intact(parts):
    keys, beds, tracks = set(), set(), set()
    for part in parts:
        p = part.parameters
        if p.get('ward_key') and p.get('keystone'):
            keys.add(p['opening_id'])
        if 'cot' in p:
            beds.add(p['cot'])
        if 'track' in p:
            tracks.add(p['track'])
    return (keys == {f'ward:{158.5+j}:0:{x}' for j in range(4) for x in (230,238,246)} |
            {f'ward:{z}:18.4:{x}' for z in (158.36,161.64) for x in range(228,250,4)} |
            {f'ward:{z}:3:{x}' for z in (152.5,167.5) for x in BAYS} |
            {f'tank:{x}:{z}' for x in range(250,299,6) for z in (156.5,163.5)} |
            {f'ward:{z}:{h}:{x}' for z in (152.5,156,164,167.5) for h in LEVELS for x in BAYS} |
            {f'end:{x}:{h}' for x in (250.5,297.5) for h in LEVELS} and
            beds == {(h,x,z,s,k) for k in range(2) for h in LEVELS for x in BAYS for z in (157,161) for s in (-1,1)} and
            tracks == {(i,j) for i in range(48) for j in range(4)})


def routes():
    def lane(a,b,z,d,h):
        return Bounds((a,h,z),(b,h+2.2,d))
    yield lane(223,251,159.1,160.9,18.4)
    for h in LEVELS:
        yield lane(251,297,159.1,160.9,h)
        for z in (153.5,165):
            yield lane(251,297,z,z+1.5,h)
        for x in BAYS:
            yield lane(x-.72,x+.72,154,166,h)
    yield lane(247,249,149,160,18.4)
    yield lane(248,250,149,151,18.4)
    for i in range(48):
        yield lane(250+i,251+i,149,151,18.4+(i+1)/8)
    yield lane(298,301,149,151,24.4)
    yield lane(299,301,149,161,24.4)
    yield lane(297,301,159.1,160.9,24.4)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>223],routes)
