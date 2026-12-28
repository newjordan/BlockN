"""Adlerbibliothek: the east traverse opens onto a two-storey book hall."""
from math import cos, sin, pi

from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile, sector_mesh


def library(c, X, Y, N, roof):
    # Set the range beyond the bounding box of the hill.
    start = len(c.placements)
    def floor(a,b,z,w,y):
        c.slab('pavement', X(a), X(b), N(-w), N(-z), Y(y-.4), Y(y))

    for i in range(4):
        holes = Voids(0)
        for j in range(2):
            holes.arch(X(9*j-4.5),min(X(3),Y(3.5)),0,Y(9),X(.6),f'folio:{i+4*j}','rib')
        c.run('curtain','x',X(27),N(-32.5-i),X(18),0,Y(13.6),N(1),holes,folio=True)
    floor(18,36,32,36,14)
    for z in (32.2,35.8):
        c.run('dress','x',X(27),N(-z),X(18),Y(14),Y(15),N(.4))
    for i in range(18):
        c.run('curtain','z',N(-24),X(36.5+i),N(30),0,Y(13.6),X(1),grade='concept')
    floor(36,54,9,39,14)
    for z in (10,34):
        floor(37,53,z,z+4,20)
    for side in (-1,1):
        x = 45+8.5*side
        lights = Voids(Y(14))
        for y in (14,20):
            for z in range(12,37,4):
                door = (side,y,z) == (-1,14,36)
                lights.arch(N(24-z+door),min(X(1.22),N(1.25),Y(1.45)),Y(y+int(not door)),
                            Y(y+3.55),N(.3),f'folio:{side}:{y}:{z}','rib')
        c.run('hall','z',N(-24),X(x),N(30),Y(14),Y(26),X(1),lights,folio=True)
        for z in range(10,39,4):
            if side < 0 and z == 34:
                continue
            for k in range(3):
                c.run('dress','x',X(45+side*(10-.3*k)),N(-z),X(2-.6*k),
                      Y((0,16,21)[k]),Y(16+5*k),N(.8),grade='concept')
            c.lathe('spire',X(45+9.4*side),N(-z),[(Y(26),X(.31)),(Y(29),X(.04))],sides=8)
        a,b = sorted((45+4*side,45+8*side))
        floor(a,b,14,34,20)
        for y in (14,20):
            bays = Voids(Y(y))
            for z in range(16,33,4):
                bays.arch(N(24-z),min(N(1.55),Y(1.8)),Y(y),Y(y+3.3),N(.32),
                          f'stack:{side}:{y}:{z}','rib')
                # Book presses flank each light; paired sloped reading desks face the nave.
                for s in (-1,1):
                    xx,zz = 45+7.65*side,z+1.58*s
                    for k in range(7):
                        c.member('framing',X(xx-.35),X(xx+.35),Y(y+.45*k),Y(y+.45*k+.09),N(-zz-.38),N(-zz+.38))
                    for edge in (-.35,.35):
                        c.member('casement',X(xx-.35),X(xx+.35),Y(y),Y(y+2.8),N(-zz+edge-.03),N(-zz+edge+.03))
                c.lathe('dress',X(45+5*side),N(-z),[(Y(y),X(.4)),(Y(y+.8),X(.2))],sides=8)
                poly = [(X(t),Y(y+.9+h+.24*t*side)) for t,h in ((-.42,0),(.42,0),(.42,.12),(-.42,.12))]
                c.mesh('casement',oriented_profile(poly,N(1.6),'x',X(45+5*side),N(-z)),desk=(side,y,z))
            c.run('dress','z',N(-24),X(45+4*side),N(20),Y(y),Y(y+5.6 if y==14 else 26),X(.78),bays,folio=True)
        c.run('dress','z',N(-24),X(45+4*side),N(20),Y(20),Y(21),X(.35))
        c.run('dress','x',X(45),N(-24-10*side),X(8),Y(20),Y(21),N(.35))
        end = Voids(Y(14))
        for y in (14,20):
            for x in (39,45,51):
                door = side < 0 and x != 45
                end.arch(X(x-45),min(X(1.25),Y(1.5)),Y(y+int(not door)),Y(y+3.6),X(.34),
                         f'end:{side}:{y}:{x}','rib')
        c.run('hall','x',X(45),N(-24-14.5*side),X(18),Y(14),Y(26),N(1),end,folio=True)
        spiral(c,X,Y,N,45+6*side)
    # Segmental elliptical barrel nested inside the slate gables.
    for j in range(28):
        for i in range(25):
            poly = []
            for k,h in ((i,0),(i,1),(i+1,1),(i+1,0)):
                a = pi*k/25
                poly.append((X((8+.42*h)*cos(a)),Y(26+(4+.42*h-.28*(j%4==0))*sin(a))))
            c.mesh('rib' if j%4==0 else 'web',oriented_profile(poly,N(1),'x',X(45),N(-10.5-j)),folio_vault=(j,i))
    c.shift(start,X(10),0)
    roof(46,64,-39,-9,26,38,axis='z')


def spiral(c,X,Y,N,x):
    c.lathe('dress',X(x),N(-6),[(0,X(.46)),(Y(27),X(.46))],sides=16)
    def wedge(role,i,a,b,low,high,**tags):
        mesh = sector_mesh(x,-6,a,b,(i-11)*pi/18,(i-10)*pi/18,low,high)
        mesh.apply_scale([X(1),Y(1),N(1)])
        c.mesh(role,mesh,**tags)
    for i in range(36):
        landing = i < 4
        for k in range(14):
            wedge('tower',i,1.9,3,k,k+1)
        if not landing:
            wedge('stair',i,.45,2.48,13.6,14)
        for k in range(23):
            if landing and (k < 5 or 10 <= k < 15):
                continue
            if i in (10,19,28) and k%10 in (4,5,6):
                continue
            wedge('tower',i,2.48,3,14+.6*k,14+.6*(k+1))
        top = 14 if landing else 14+(i-3)*6/32
        wedge('stair',i,.45,3.18 if landing else 2.5,top-.4,top,folio_step=(x,i))
        if landing:
            wedge('stair',i,.45,3.18,19.6,20,folio_step=(x,36+i))
    for k in range(12):
        r = 3.25-.26*k
        for i in range(18):
            mesh = sector_mesh(x,-6,r-.08,r,i*pi/9,(i+1)*pi/9,
                               27.8+1.1*k,28.9+1.1*k,r-.34,r-.26)
            mesh.apply_scale([X(1),Y(1),N(1)])
            c.mesh('spire',mesh)
    c.lathe('pinnacle',X(x),N(-6),[(Y(41),X(.18)),(Y(42),X(.02))],sides=8)


def intact(parts):
    keys = {f'folio:{i}' for i in range(8)}
    desks = set()
    for s in (-1,1):
        for y in (14,20):
            keys.update(f'folio:{s}:{y}:{z}' for z in range(12,37,4))
            keys.update(f'end:{s}:{y}:{x}' for x in (39,45,51))
            keys.update(f'stack:{s}:{y}:{z}' for z in range(16,33,4))
            desks.update((s,y,z) for z in range(16,33,4))
    def tags(tag):
        return {p.parameters[tag] for p in parts if tag in p.parameters}
    return (keys == {p.parameters['opening_id'] for p in parts if p.parameters.get('folio') and p.parameters.get('keystone')}
            and tags('folio_step') == {(x,i) for x in (39,51) for i in range(40)}
            and tags('folio_vault') == {(j,i) for j in range(28) for i in range(25)}
            and tags('desk') == desks)


def route():
    yield Bounds((26,14,33.6),(45,16.1,34.4))
    yield Bounds((44,14,33.6),(45,16.1,35.5))
    yield Bounds((44,14,34.6),(55,16.1,35.4))
    yield Bounds((54,14,11),(56,16.1,36))
    for y in (14,20):
        for z in (12,36):
            yield Bounds((48.5,y,z-.5),(61.5,y+2.1,z+.5))
        for x in (49,61):
            yield Bounds((x-.45,y,9),(x+.45,y+2.1,36))


def clear(boxes):
    local = [b for b in boxes if b.high[0]>=26 and b.low[2]<38 and b.high[1]>=13.99]
    return all(paved_below(lane,local) and not any(lane.intersects(b) for b in local) for lane in route())
