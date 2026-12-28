"""Swabian east outwork: two superposed galleries and a sloping powder way."""
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile


def battery(c, X, Y, N, segment):
    def floor(a, b, near, far, y):
        c.slab('pavement', X(a), X(b), N(-far), N(-near), Y(y-.4), Y(y))

    def bed(a, b, near, far, y):
        for i in range(a, b):
            c.run('curtain', 'z', N(-(near+far)/2), X(i+.5), N(far-near),
                  0, Y(y-.4), X(1), grade='concept')
        floor(a, b, near, far, y)

    bed(19, 22, 43, 53, 14)
    bed(22, 45, 43, 50, 8)
    bed(42, 45, 50, 53, 8)
    for level in (8, 14):
        for i in range(23):
            # Opposite entrances: unload below at the east, enter above at the west.
            port = i == (0 if level == 8 else 22)
            door = i == (19 if level == 8 else 0)
            r = .65 if port else 1.32 if door else 2.45
            holes = Voids(Y(level))
            holes.arch(0, min(N(r), Y(2.65)), Y(level+int(port)), Y(level+2.35),
                       N(.39), f'powder:{level}:{i}', 'rib' if i%4 == 0 or port else 'web')
            if level == 8 and i >= 20:
                # Cut back the south springer to admit the ramp landing.
                c.run('gate', 'z', N(-43.5), X(22.5+i), N(1), Y(8), Y(13.6), X(1))
                c.run('gate', 'z', N(-47), X(22.5+i), N(6), Y(11), Y(13.6), X(1))
                continue
            c.run('gate', 'z', N(-46.5), X(22.5+i), N(7), Y(level), Y(level+5.6),
                  X(1), holes, battery=True)
        floor(22, 45, 43, 50, level+6)
    # A corner pier and pierced return support the landing ceiling.
    c.run("gate","x",X(42.5),N(-49.6),X(1),Y(8),Y(11),N(.8))
    return_wall = Voids(Y(8))
    return_wall.arch(N(1.5), min(N(.58),Y(.64)), Y(9), Y(9.9), N(.25), 'powder:exit', 'rib')
    c.run('gate','z',N(-48),X(44.6),N(10),Y(8),Y(11),X(.8),return_wall,battery=True)
    # Sloping voussoir-like flags on individually graded retaining courses.
    for i in range(20):
        x = 22+i
        y = 14-.3*i
        c.run('curtain','z',N(-51.5),X(x+.5),N(3),0,Y(y-.7),X(1),grade='concept')
        for j in range(3):
            profile = [(0,Y(y-.7)), (X(1),Y(y-.7)), (X(1),Y(y-.3)), (0,Y(y))]
            c.mesh('stair', oriented_profile(profile,N(1),'x',X(x),N(-50.5-j)),
                   powder_flag=(i,j))
        c.member('dress',X(x),X(x+1),Y(y-.3),Y(y+.8),N(-53),N(-52.6))
    for z in (43,50):
        segment('curtain',(22,-z),(45,-z),20,20.7,crenel=True)
    for x in (22,45):
        segment('curtain',(x,-43),(x,-50),20,20.7,crenel=True)
    segment('curtain',(19,-53),(22,-53),14,15, coping=True)
    from .arsenal import arsenal
    arsenal(c, X, Y, N, segment)
    # Two oblique cheeks with paired breaks through the masonry at port height.
    for z in (43,53):
        for lo,hi in ((0,9),(10.2,15),(16.2,19)):
            segment('curtain',(45,-z),(52,-46.5),lo,hi,crenel=hi==19)
        for y in (9,15):
            for a,b in ((0,.29),(.46,1)):
                segment('dress',(45+7*a,-z+(z-46.5)*a),(45+7*b,-z+(z-46.5)*b),y,y+1.2)


def intact(parts):
    keys = {p.parameters['opening_id'] for p in parts
            if p.parameters.get('battery') and p.parameters.get('keystone')}
    flags = {p.parameters['powder_flag'] for p in parts if 'powder_flag' in p.parameters}
    return (keys == {'powder:exit'} | {f'powder:{y}:{i}' for y,n in ((8,20),(14,23)) for i in range(n)}
            and flags == {(i,j) for i in range(20) for j in range(3)})


def route():
    yield Bounds((17,14,46),(43.8,16.1,47))
    yield Bounds((20,14,46),(21,16.1,52))
    yield Bounds((20,14,51),(22,16.1,52))
    yield Bounds((42,8,51),(43.7,10.1,52))
    yield Bounds((43.1,8,46),(43.8,10.1,52))
    yield Bounds((23.1,8,46),(43.8,10.1,47))


def clear(boxes):
    local = [b for b in boxes if b.high[0] >= 17 and b.high[2] >= 46]
    for lane in route():
        if not paved_below(lane, local) or any(lane.intersects(b) for b in local):
            return False
    for i in range(20):
        y = 14-.3*i
        lane = Bounds((22+i,y,51),(23+i,y+2.1,52))
        if not paved_below(lane,local) or any(lane.intersects(b) for b in local):
            return False
    return True
