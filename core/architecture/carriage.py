"""Red gate: twin return stairs joining the royal walk above the carriage road."""
from math import pi, cos, sin
from .historic import Voids, oriented_profile
from .grammar import Bounds, paved_below


def gate(c, X, Y, Z):
    # The high bridge bears on two longitudinal arcades; the low road runs between.
    door = Voids(Y(0))
    door.arch(Z(-3.1), min(Z(1.32), Y(1.6)-Y(0)), Y(22.05), Y(24.7), .28, 'arrival', 'rib')
    c.run('hall','z',Z(3.1),X(-12),Z(17),Y(0),Y(33.8),X(.55),door,grade='concept')
    for side in (-1,1):
        z = Z(side*2.25)
        for tier,(lo,spring,hi,n) in enumerate(((0,16.6,21.6,7),(22.05,24.5,26.9,14))):
            v = Voids(Y(lo))
            pitch = X(62.6)/n
            for j in range(n):
                v.arch((j+.5-n/2)*pitch,min(.38*pitch,(Y(hi)-Y(spring))*.79),
                       Y(lo),Y(spring),.34 if not tier else .21,f'procession:{side}:{tier}:{j}','rib')
            c.run('tower','x',X(19.3),z,X(62.6),Y(lo),Y(hi),Z(.7),v,grade='concept',processional=True)
        c.run('dress','x',X(19.3),z,X(62.6),Y(22.05),Y(23),Z(.24))
        # Stair houses: paired runs bed into the spine and exterior cheeks.
        def floor(x0,x1,a,b,h,**tags):
            c.slab('stair',X(x0),X(x1),*sorted((Z(side*a),Z(side*b))),Y(h-.38),Y(h),**tags)

        for inner in (True,False):
            v = Voids(Y(0))
            if inner:
                for y in (.1,22.05):
                    v.arch(X(-3.5),X(.82),Y(y),Y(y+2.23),.2,f'stair:{side}:{y}','dress')
            else:
                for j in range(6):
                    y = .1+21.95*j/6
                    for k in (-2,0,2):
                        v.arch(X(k),X(.38),Y(y+1),Y(y+2.35),.16,f'light:{side}:{j}:{k}','dress')
            c.run('gate','x',X(55.5),Z(side*(2.6 if inner else 8.2)),X(9.8),Y(0),Y(27),Z(.52),v,grade='concept')
        for x in (50.6,60.4):
            c.run('gate','z',Z(side*5.4),X(x),Z(5.6),Y(0),Y(27),X(.52),grade='concept')
        c.run('tower','x',X(55.5),Z(side*5.4),X(5),Y(0),Y(23),Z(.42),grade='concept')
        for j in range(7):
            y = .1+21.95*j/6
            a,b = (58,60.2) if j%2 else (50.8,53)
            if j:
                floor(a,b,2.75,8,y,turn=f'{side}:{j}')
            if j==6:
                break
            for k in range(20):
                x = 57.75-.25*k if j%2 else 53+.25*k
                h = .1+21.95*(20*j+k+1)/120
                floor(x,x+.25,5.5 if j%2 else 2.75,8 if j%2 else 5.3,h,red_step=f'{side}:{20*j+k}')
        floor(50.35,60.65,2.3,8.5,27.38)
        corners = [(50.2,2.1),(60.8,2.1),(60.8,8.7),(50.2,8.7)]
        for a,b in zip(corners,corners[1:]+corners[:1]):
            c.roof_plane('spire',[(X(x),Y(27.38),Z(side*z)) for x,z in (a,b)]+[(X(55.5),Y(37),Z(side*5.4))],course=.62,piece=1.3)
        c.run('gate','x',X(63.25),Z(side*2.6),X(5.5),Y(0),Y(6.55),Z(.7))
    c.slab('pavement',X(-12),X(53.5),Z(-2.8),Z(2.8),Y(21.6),Y(22.05),procession_deck=True)
    c.run('dress','z',0,X(53.4),Z(5),Y(22.05),Y(23.15),X(.2))
    c.slab('cornice',X(-12),X(53.5),Z(-2.8),Z(2.8),Y(26.9),Y(27.32))
    # Alternating red and ivory barrel courses, continuous through the gate.
    for row in range(14):
        for k in range(19):
            poly=[]
            for i,r in ((k,2.34),(k,2.83),(k+1,2.83),(k+1,2.34)):
                t=pi*i/19
                poly.append((Z(r*cos(t)),Y(3.5+r*sin(t))))
            c.mesh('dress' if row%3==0 else 'gate',oriented_profile(poly,X(.5),'z',0,X(59.25+.5*row)),
                   carriage=row, wedge=k, keystone=k==9)


def intact(parts):
    tags=[p.parameters for p in parts]
    keys={p['opening_id'] for p in tags if p.get('processional') and p.get('keystone')}
    return (keys=={f'procession:{s}:{t}:{j}' for s in (-1,1) for t in range(2) for j in range(7*(t+1))}
            and {(p['carriage'],p['wedge']) for p in tags if 'carriage' in p}=={(i,j) for i in range(14) for j in range(19)}
            and all({p[key] for p in tags if key in p}=={f'{s}:{j}' for s in (-1,1) for j in indices}
                    for key,indices in [('red_step',range(120)),('turn',range(1,7))]))


def route():
    yield Bounds((36,12.1,-1.4),(67,15.4,1.4))
    yield Bounds((-18,34.05,-.62),(52.6,36.3,.62))
    for s in (-1,1):
        for j in range(7):
            x=59 if j%2 else 52
            y=12.1+21.95*j/6
            z=s*5.4
            yield Bounds((x-.5,y,z-1.9),(x+.5,y+2.1,z+1.9))
            if j in (0,6):
                yield Bounds((x-.5,y,min(0,z)),(x+.5,y+2.1,max(0,z)))
            if j==6:
                break
            for k in range(20):
                x=57.75-.25*k if j%2 else 53+.25*k
                z=s*(6.7 if j%2 else 4)
                h=y+21.95*(k+1)/120
                yield Bounds((x,h,z-.55),(x+.25,h+2.1,z+.55))


def clear(boxes):
    nearby=[b for b in boxes if b.high[0]>-18 and b.low[2]<8 and b.high[2]>-8 and b.low[1]<36.4 and b.high[1]>12]
    for lane in route():
        local=[b for b in nearby if b.overlap(lane,0)>1e-5 and b.overlap(lane,2)>1e-5]
        if not paved_below(lane,local) or any(lane.intersects(b) for b in local):
            return False
    return True
