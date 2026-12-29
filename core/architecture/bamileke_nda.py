"""Bamileke-inspired Grassfields royal court. Conjectural joinery, metres Y up."""
from math import pi, sin, cos, tan
import trimesh
from .kigumi import block
from .woolhall import cut_stock
from .garan import place

T = tan(pi/12)
JAMBS = (-1.65, 1.65)


def portal():
    """Four through sockets per mitred head, each tongue separately draw-locked."""
    X = [-.5,-.34,-.27,-.13,-.06,.06,.13,.27,.34,.5]
    Y = [8,8.4,8.6,9]
    Z = [-.5,-.24,.24,.5]
    xs = [-10*T,*(c+x for c in JAMBS for x in X),10*T]
    def head(i,j,k):
        u = (i-1)%10
        return not (k==1 and u in (1,2,3,5,6,7) or j==1 and u in (2,6))
    beam = cut_stock(xs,Y,Z,head)
    x,_,z = beam.vertices.T
    end = abs(x)>2.5
    x[end] *= 1-z[end]/10
    yield 'head',beam
    for c in JAMBS:
        def post(i,j,k):
            if j==0:
                return True
            return k==1 and i in (1,2,3,5,6,7) and not (j==2 and i in (2,6))
        yield 'jamb',cut_stock([c+x for x in X],[1,*Y],Z,post)
        for s in (-.2,.2):
            yield 'lock',block(c+s-.07,c+s+.07,8.4,8.6,-.78,.68)


def sector(a,b,u,v,y,h,pitch=0):
    m = block(u,v,y,y+h,-b,-a)
    x,y,z = m.vertices.T
    x[:] *= -z*T
    y[:] += pitch*(z+10.5)
    return m


def bay(index):
    yield 'clay',sector(.5,11,-1,1,0,1)
    yield from place(portal(),0,-10)
    for c in JAMBS:
        # Faceted relief, alternating projecting diamond bosses and waist bands.
        for j in range(7):
            m = block(-.34,.34,-.34,.34,-10.67,-10.5)
            x,y,z = m.vertices.T
            x[:],y[:] = c+.7*(x-y),1.5+j+.7*(x+y)
            yield ('red','ivory','ink')[j%3],m
            yield 'brass',block(c-.1,c+.1,1.4+j,1.6+j,-10.78,-10.67)
    if index%3:
        for i in range(23):
            a = -.05*23+.1*i
            yield 'cane',block(a,a+.09,1,8,-10.1,-9.9)
        for j in range(7):
            yield 'red',block(-1.15,1.15,1.25+j,1.43+j,-10.22,-10.1)
        yield 'bench',block(-1.8,1.8,1.55,1.72,-8.8,-8)
        for c in (-1.5,1.5):
            yield 'foot',block(c-.12,c+.12,1,1.55,-8.8,-8)
    else:
        for j in range(5):
            yield 'tread',block(-1.1,1.1,0,1-.2*j,-11.4-.4*j,-11-.4*j)
    # Pitch-cut bearing shoe across the head; stop short of the lock tails.
    shoe = sector(9.5,10.45,-1,1,9,1)
    _,y,z = shoe.vertices.T
    y[y>9] = 9+1.5*(z[y>9]+10.5)
    yield 'shoe',shoe
    for j in range(12):
        u = j/6-1
        if not j%2:
            yield 'rib',sector(.5,13,u,u+.083,9,.28,1.5)
        for k in range(20):
            a = .5+.625*k
            role = ('straw','honey','reed')[(index+j+2*k)%3]
            if k in (3,15,18):
                role = 'umber'
            yield role,sector(a,a+.625,u,u+1/6,9.28,.36,1.5)
        for k in range(3):
            yield ('ink','red','ivory','brass')[(abs(j%6-3)+k)%4],sector(12.8,13,u,u+1/6,8.1+.3*k,.3,1.5)
    yield 'drum',sector(.5,.9,-1,1,1,1.3)


def hall():
    for i in range(12):
        a = i*pi/6
        for role,m in bay(i):
            x,_,z = m.vertices.T
            x[:],z[:] = x*cos(a)-z*sin(a),z*cos(a)+x*sin(a)
            yield role,m
    for role,r,y,h in [('mast',.5,0,25),('red',.85,25,.5),('ink',.62,25.5,.7),
                       ('brass',.4,26.2,1),('brass',.13,27.2,1.8)]:
        m = trimesh.creation.cylinder(r/cos(pi/12),h,sections=12)
        m.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
        m.apply_transform(trimesh.transformations.rotation_matrix(pi/12,[0,1,0]))
        yield role,m.apply_translation([0,y+h/2,0])


def members():
    yield 'earth',block(-60,60,-.5,0,-60,60)
    yield from place(hall(),0,0,scale=1.7)
    for i in range(-4,5):
        a = i*pi/5
        yield from place(hall(),44*sin(a),44*cos(a),scale=1 if i%2 else .83)
