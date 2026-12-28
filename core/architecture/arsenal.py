"""The Zeughaus: a switchback gun road, paired barrel magazines and loading bailey."""
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile


def arsenal(c, X, Y, N, segment):
    def bed(a, b, near, far, y):
        for x in range(a, b):
            c.run('curtain', 'z', N(-(near+far)/2), X(x+.5), N(far-near),
                  0, Y(y-.4), X(1), grade='concept')
        c.slab('pavement', X(a), X(b), N(-far), N(-near), Y(y-.4), Y(y))

    bed(42, 46, 53, 57, 8)
    bed(18, 22, 53, 61, 5)
    bed(42, 46, 57, 61, 2)
    for flight, z in enumerate((53, 57)):
        for i in range(20):
            x = 22+i
            y = 5 + (.15 if not flight else -.15)*i
            end = y + (.15 if not flight else -.15)
            base = min(y, end)-.45
            c.run('curtain', 'z', N(-z-2), X(x+.5), N(4), 0, Y(base), X(1), grade='concept')
            for j in range(4):
                profile = [(0,Y(base)), (X(1),Y(base)), (X(1),Y(end)), (0,Y(y))]
                c.mesh('stair', oriented_profile(profile,N(1),'x',X(x),N(-z-j-.5)),
                       gun_flag=(flight,i,j))
            for edge in (z, z+3.65):
                c.member('dress',X(x),X(x+1),Y(min(y,end)),Y(max(y,end)+.8),N(-edge-.35),N(-edge))
    for a,b,y in [((18,-53),(18,-61),5), ((18,-61),(22,-61),5),
                  ((18,-53),(22,-53),5), ((46,-53),(46,-57),8),
                  ((46,-57),(46,-61),2), ((42,-57),(46,-57),8)]:
        segment('curtain', a, b, y, y+1, coping=True)
    segment('curtain',(42,-57),(46,-57),2,8)

    bed(32,48,61,81,2)
    bed(27,53,81,98,2)
    for x in (36,44):
        for i in range(20):
            holes = Voids(Y(2))
            radius = 1.75 if i in (0,19) else 3
            holes.arch(0, min(X(radius),Y(3.2)), Y(2), Y(5.4), X(.44),
                       f'store:{x}:{i}', 'rib' if i%4 == 0 or i == 19 else 'web')
            c.run('gate','x',X(x),N(-61.5-i),X(8),Y(2),Y(9.6),N(1),holes, arsenal=True)
        c.slab('pavement',X(x-4),X(x+4),N(-81),N(-61),Y(9.6),Y(10))
    for z in (61,81):
        segment('curtain',(32,-z),(48,-z),10,11,crenel=True)
    for x in (32,48):
        segment('curtain',(x,-61),(x,-81),10,11,crenel=True)
    for x in (29,51):
        segment('curtain',(x,-85),(x,-94),2,7,crenel=True)
        for z in (83,96):
            corners = [(x-1.75,-z+1.75),(x+1.75,-z+1.75),
                       (x+1.75,-z-1.75),(x-1.75,-z-1.75)]
            for a,b in zip(corners,corners[1:]+corners[:1]):
                segment('gate',a,b,2,10,crenel=True, coping=True)
            c.slab('pavement', X(x-1.52), X(x+1.52), N(-z-1.52), N(-z+1.52), Y(8.8), Y(9.2))
    for a,b in ((31,32),(48,49)):
        segment('curtain',(a,-81.5),(b,-81.5),2,7,crenel=True)
    portal = Voids(Y(2))
    portal.arch(0,X(2),Y(2),Y(6),X(.5),'zeughaus','rib')
    c.run('gate','x',X(40),N(-97),X(10),Y(2),Y(10),N(1),portal, arsenal=True)
    segment('curtain',(35,-97),(45,-97),10,11,crenel=True)
    for a,b in ((31,35),(45,49)):
        segment('curtain',(a,-97),(b,-97),2,7,crenel=True)


def intact(parts):
    keys = {p.parameters['opening_id'] for p in parts
            if p.parameters.get('arsenal') and p.parameters.get('keystone')}
    flags = {p.parameters['gun_flag'] for p in parts if 'gun_flag' in p.parameters}
    return (keys == {'zeughaus'} | {f'store:{x}:{i}' for x in (36,44) for i in range(20)}
            and flags == {(f,i,j) for f in range(2) for i in range(20) for j in range(4)})


def route():
    yield Bounds((42.6,8,51),(43.8,10.6,56))
    yield Bounds((42,8,54),(45,10.6,56))
    yield Bounds((19,5,54),(22,7.6,60))
    yield Bounds((42,2,58),(45,4.6,60))
    for x,z in ((44,58),(36,62)):
        yield Bounds((x-1,2,z),(x+1,4.6,90))
    yield Bounds((35,2,86),(45,4.6,90))
    yield Bounds((39,2,88),(41,4.6,98))
    for i in range(20):
        for z,y in ((54,5+.15*(i+1)),(58,5-.15*i)):
            yield Bounds((22+i,y,z),(23+i,y+2.6,z+2))


def clear(boxes):
    local = [b for b in boxes if b.high[2] >= 51 and b.high[0] >= 19]
    return all(paved_below(lane,local) and not any(lane.intersects(b) for b in local)
               for lane in route())
