"""Mountain irrigation works. Metres, Y up, flow toward +Z."""
from .kigumi import block, wedged_bent


def grade(z):
    return 16 - .02*z


def stock(x0,x1,y0,y1,z0,z1):
    m = block(x0,x1,y0,y1,z0,z1)
    m.vertices[:,1] += grade(m.vertices[:,2])
    return m


def viaduct():
    for i in range(21):
        z = 4*i
        foot = .6 + 11*((i-10)/10)**2
        head = grade(z)-1
        yield 'bank', block(-5,5,-1,foot-.6,z-2,z+2)
        for x in (-1.4,1.4):
            yield 'ishi', block(x-.55,x+.55,foot-.6,foot,z-.55,z+.55)
        yield from wedged_bent(1.4,z,foot,head)
        cap = stock(-2.3,2.3,-1,-.7,z-.25,z+.25)
        cap.vertices[cap.vertices[:,1]<head+.1,1] = head
        yield 'beam',cap
        if not i:
            continue
        for s in (-1,1):
            x = 1.4*s
            yield 'girder',stock(x-.18,x+.18,-.7,-.3,z-4,z)
            for j in range(3):
                a,b = sorted((s*(1.22+.3*j),s*(1.52+.3*j)))
                yield 'walk',stock(a,b,-.1,0,z-4,z)
            # Outboard X shores on separate faces of each post line.
            prev = .6 + 11*((i-11)/10)**2
            for k in (-1,1):
                a,b = (prev+.25,head-1) if k==1 else (head-.92,foot+.25)
                u = x+k*.28
                m = block(u-.08,u+.08,0,.24,z-4,z)
                m.vertices[:,1] += a+(b-a)*(m.vertices[:,2]-z+4)/4
                yield 'brace',m
        for j in range(8):
            u = z-4+.5*j
            yield 'bed',stock(-1,1,-.1,0,u,u+.5)
            yield 'joist',stock(-2.2,2.2,-.3,-.1,u+.16,u+.34)
            for s in (-1,1):
                x = 1.18*s
                yield 'cleat',stock(x-.06,x+.06,-.1,.94,u+.19,u+.31)
        for s in (-1,1):
            x = 1.06*s
            for j in range(5):
                yield 'lining',stock(x-.06,x+.06,-.1+.2*j,.1+.2*j,z-4,z)
            x = s*2.05
            yield 'railpost',stock(x-.06,x+.06,0,1,z-2.06,z-1.94)
            yield 'rail',stock(x-.08,x+.08,1,1.12,z-4,z)
        yield 'water',stock(-1,1,0,.55,z-4,z)


def cascade():
    # Paired silt chambers followed by six flooded paddies. Offset outlets
    # force flow across each terrace instead of straight down the fall line.
    inlet = 0
    level = 14.95
    for i in range(8):
        z = 80+8*i
        width = 4 if i<2 else 18
        outlet = (-1)**i*(width-2) if i<7 else None
        y = 13.6-1.65*i
        floor = y-(1.4 if i<2 else .24)
        yield 'earth',block(-width-.4,width+.4,-1,floor-.2,z if i else z+2,z+8)
        if not i:
            yield 'earth',block(-width-.4,width+.4,11,floor-.2,z,z+2)
        for j in range(width*4):
            x = j*.5-width
            yield 'board',block(x,x+.5,floor-.2,floor,z,z+8)
        for s in (-1,1):
            x = s*(width+.2)
            yield 'bank',block(x-.2,x+.2,floor-.2,y+.3,z,z+8)
        yield 'water',block(-width,width,floor,y,z+.2,z+7.8)
        yield 'fall',block(inlet-.57,inlet+.57,y,level,z+.25,z+.52)
        yield 'lip',block(inlet-.6,inlet+.6,level-.15,level,z-(.2 if i else 0),z+.25)
        yield 'board',block(-width,width,floor,y+.25,z,z+.2)
        for a,b,h in ([(-width,width,y+.25)] if outlet is None else
                      [(-width,outlet-.6,y+.25),(outlet-.6,outlet+.6,y-.15),(outlet+.6,width,y+.25)]):
            yield 'weir',block(a,b,floor,h,z+7.8,z+8)
        if i<2:
            for j in range(39):
                x = .2*j-3.8
                yield 'screen',block(x-.045,x+.045,floor,y+.16,z+4,z+4.1)
            yield 'beam',block(-4,4,y+.16,y+.32,z+4,z+4.1)
        else:
            for j in range(68):
                for k in range(10):
                    x,u = .5*j-16.75,z+1+.64*k
                    for lean in (-.17,.17):
                        shoot = block(x-.055,x+.055,y,y+.48,u-.06,u+.06)
                        shoot.vertices[:,0] += lean*(shoot.vertices[:,1]-y)/.48
                        yield 'rice',shoot
        inlet,level = outlet,y


def members():
    yield from viaduct()
    yield from cascade()
