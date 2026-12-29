"""Uppsala winter choir study. Five stepped organ lofts, Y up in metres."""
from .kigumi import block, wedged_bent
from .woolhall import cut_stock


def chest(travel, stop):
    """Two oak ramps drive one rising floor. A separate perforated stop gates three mouths."""
    if not (0 <= travel <= .8 and 0 <= stop <= .4):
        raise ValueError('outside slide bed')
    lift = .24*travel
    yield 'bed',cut_stock([-1.48,-1,-.6,.6,1,1.48],[0,.2,.34],[-2,2],
                         lambda i,j,k:not j or not i%2)
    for x in (-.8,.8):
        ramp = block(x-.2,x+.2,.2,.72,-2+travel,1.2+travel)
        v = ramp.vertices
        top = v[:,1]>.3
        v[top,1] -= .24*(v[top,2]-travel)
        yield 'wedge',ramp
        shoe = block(x-.2,x+.2,.72,1.24+lift,-1,1)
        v = shoe.vertices
        bottom = v[:,1]<1
        v[bottom,1] += lift-.24*v[bottom,2]
        yield 'shoe',shoe
    yield 'floor',block(-1.32,1.32,1.24+lift,1.38+lift,-1,1)
    for j in range(6):
        for side in range(4):
            m = block(-1,1,0,1,0,.055)
            for p in m.vertices:
                u,t,d = p
                flare = .14*((j+int(t))%2)
                a,b = 1.32+flare,1+flare
                p[1] = 1.38+lift+(.92-lift)*(j+t)/6
                if side<2:
                    p[0],p[2] = u*(a-d),(2*side-1)*(b-d)
                else:
                    p[0],p[2] = (2*side-5)*(a-d),-u*(b-d)
                if side in (1,3):
                    p[0] *= -1
            yield 'leather',m
    for role,b,t,d in [('table',2.3,2.5,0),('stop',2.5,2.6,stop),('rack',2.6,2.8,0)]:
        radius = 1.35 if role=="table" else 1
        yield role,cut_stock([-1.46,-1.14,-.86,-.14,.14,.86,1.14,1.46],
                            [b,t],[-radius+d,-.14+d,.14+d,radius+d],lambda i,j,k:k!=1 or not i%2)


    for x in (-1.23,1.23):
        for z in (-1.25,1.25):
            yield "leg",block(x-.09,x+.09,.34,2.3,z-.09,z+.09)


def pipe(h):
    # Hollow square flue, open mouth below a bevelled upper lip.
    for s in (-1,1):
        x = .315*s
        yield 'tin',block(x-.035,x+.035,2.8,h,-.35,.35)
    yield 'tin',block(-.28,.28,2.8,h,.28,.35)
    yield 'gold',block(-.28,.28,2.8,3.6,-.35,-.28)
    lip = block(-.28,.28,4,h,-.35,-.28)
    lip.vertices[lip.vertices[:,1]==4,2] += .05
    yield 'silver',lip
    for y in (4.1,h-.5,h-.18):
        yield 'gold',block(-.35,.35,y,y+.14,-.4,-.35)


def roof(h):
    def pitch(m):
        for p in m.vertices:
            p[1] += h+17-1.3*abs(p[0])+max(0,7-p[2])*.51*(1-abs(p[0])/13)
        return m
    for sign in (-1,1):
        for i in range(32):
            x = i*13/32 if sign>0 else -(i+1)*13/32
            for j in range(96):
                z = j*.4-3
                yield ('snow' if (i*3+j)%17<3 else 'slate'),pitch(block(x,x+13/32,0,.18,z,z+.402))
            for z in range(0,33,4):
                yield 'rafter',pitch(block(x,x+13/32,-.5,0,z-.18,z+.18))
    for j in range(96):
        z = j*.4-3
        y = h+17+max(0,7-z)*.51
        yield 'ridge',block(-.19,.19,y,y+.48,z,z+.4)
    for i in range(-24,24):
        x = i*.5
        yield 'red',pitch(block(x,x+.5,-2,0,-2.99,-2.8))
        yield 'gold',pitch(block(x,x+.5,-2.25,-2,-3,-2.75))


def tower(h):
    for z in range(0,33,4):
        yield from wedged_bent(11.5,z,0,h)
        for s in (-1,1):
            x = s*11.5
            yield 'cap',block(x-.33,x+.33,h,h+1.55,z-.19,z+.19)
            yield 'ishi',block(x-.6,x+.6,-.7,0,z-.6,z+.6)
        yield 'joist',block(-11.3,11.3,3.3,3.8,z-.2,z+.2)
    for i in range(-45,45):
        for z in range(0,32,4):
            yield 'board',block(i*.25,i*.25+.249,3.8,4,z,z+4)
    for row in range(4):
        for bay in range(-3,4):
            shift = [3*bay,4,3+row*6]
            for role,m in chest(.2*((bay+row)%5),.4*(row%2)):
                yield role,m.apply_translation(shift)
            for k in (-1,0,1):
                x = 3*bay+k
                height = h-6+row*1.65-abs(x)*.75-abs(k)*1.3
                for role,m in pipe(height):
                    yield role,m.apply_translation([x,4,shift[2]])
    for z in range(24,32):
        for x in range(-10,11):
            y = 4+(z-24)*.32
            yield 'riser',block(x-.49,x+.49,4,y+.32,z,z+1)
            yield 'red',block(x-.45,x+.45,y+.32,y+.41,z+.2,z+.82)
    for s in (-1,1):
        for i in range(128):
            z = i*.25
            x = s*11.91
            for j in range(5):
                y = j*h/5
                yield ('red' if j%2==0 else 'amber'),block(x-.08,x+.08,y,y+h/5,z,z+.23)
        for j in range(6):
            x = s*11.68
            yield 'rail',block(x-.15,x+.15,j*h/5,j*h/5+.23,0,32)
    yield from roof(h)


def members():
    for i in range(-2,3):
        for role,m in tower(40-8*abs(i)):
            yield role,m.apply_translation([26*i,0,4*abs(i)])
