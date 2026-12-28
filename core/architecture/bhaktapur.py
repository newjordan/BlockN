"""Newar palace court study: four mitred wings and eight peacock loggias. Y up."""
from math import sin, cos
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def hook():
    """Drop toe through mouth, slide 160 mm under rear lip, drive front filler."""
    z = [-.30,-.14,.14,.30]
    yield 'socket',cut_stock([-.4,-.14,.14,.4],[-.7,-.5,-.28,0],[-.46,*z,.46],
                             lambda i,j,k: not (i==1 and j and (k in (1,2) or j==1 and k==3)))
    yield 'keeper',block(-.14,.14,-.5,0,-.30,-.14)
    m = cut_stock([-.14,.14],[-.5,-.28,0,3],z[1:],lambda i,j,k: j==0 or k==0)
    m.vertices[:,2] -= m.vertices[:,1].clip(min=0)*.6
    yield 'tundal',m


def fan():
    for i in range(-8,9):
        a = i*.153
        for role,r,t,w in [('quill',.24,1.32,.025),('gold',1.32,1.56,.092),('eye',1.36,1.51,.055)]:
            z = 17.80 if role=='eye' else 17.84
            m = block(-w,w,r,t,z,z+.04)
            x,y,_ = m.vertices.copy().T
            m.vertices[:,0] = x*cos(a)+y*sin(a)
            m.vertices[:,1] = .16+y*cos(a)-x*sin(a)
            yield role,m
    yield 'bird',block(-.24,.24,.01,.58,17.74,17.84)
    yield 'gold',block(-.08,.35,.48,.57,17.68,17.74)


def balcony():
    for x in range(-6,7,3):
        yield from place(hook(),x,20)
        yield 'foot',block(x-.24,x+.24,-1,-.7,19.76,20.24)
    yield 'nose',block(-6.5,6.5,3,3.28,17.95,18.45)
    for i in range(52):
        x = -6.5+i*.25
        yield 'deck',block(x,x+.25,3.28,3.5,17.7,20)
        yield 'spindle',block(x+.08,x+.17,3.5,4.65,18,18.1)
    yield 'rail',block(-6.5,6.5,4.65,4.8,17.94,18.16)
    for x in (-4,0,4):
        for role,m in fan():
            yield role,m.apply_translation([x,3.5,0])


def window():
    for y,w in ((0,1.66),(.18,1.51),(2.5,1.51),(2.68,1.66)):
        yield 'carving',block(-w,w,y,y+.18,-.24,.24)
    for i in range(-8,9):
        x = i*.175
        w = .085 if i%4==0 else .028
        yield 'jamb' if i%4==0 else 'jali',block(x-w,x+w,.36,2.5,-.07,.07)
    for i in range(11):
        yield 'jali',block(-1.48,1.48,.41+i*.2,.46+i*.2,-.13,-.07)
    for i in range(-6,7):
        x = .23*i
        m = block(x-.09,x+.09,2.86,3.13,-.22,.22)
        m.vertices[:,0] += (m.vertices[:,0]-x)*(m.vertices[:,1]-3)*3
        yield 'rosette',m


def roof():
    # Each strip interpolates between two square contours, sharing diagonal hips.
    for s in (-1,1):
        for i in range(150):
            for j in range(-1,14):
                if j<0:
                    m = block(i+.3,i+.7,0,.22,0,14)
                else:
                    m = block(i,i+1,.22,.34,j,j+1)
                x,y,z = m.vertices.T
                t = z/14
                if s==1:
                    x[:] = 150-x
                z[:] = 25+s*(7.6-7.6*t)
                x[:] = (x/75-1)*z
                y += 14+3.8*(1-abs(z-25)/7.6)
                yield 'rafter' if j<0 else 'kawara',m
    yield 'ridge',block(-25,25,18.14,18.55,24.75,25.25)


def wing():
    for level in range(3):
        h = level*4.5
        for i in range(40):
            z = 20+i*.25
            m = block(-1,1,h-.25,h,z,z+.25)
            m.vertices[:,0] *= m.vertices[:,2]
            yield 'board',m
        for z,n in [(20.5,5),(29.5,7)]:
            for x in range(2-4*n,4*n,4):
                if level==0 and abs(x)==2:
                    continue
                yield 'brick',block(x-2,x+2,h,h+.85,z-.2,z+.2)
                yield 'brick',block(x-2,x+2,h+3.98,h+4.25,z-.2,z+.2)
                for r,m in window():
                    yield r,m.apply_translation([x,h+.85,z])
            for x in range(-4*n,4*n+1,4):
                if not level and not x: continue
                yield 'post',block(x-.22,x+.22,h,h+4.25,z-.22,z+.22)
        for x in range(-24,25,4):
            if not level and not x: continue
            yield 'column',block(x-.24,x+.24,h,h+4.25,24.76,25.24)
        if level<2:
            for r,m in balcony():
                yield r,m.apply_translation([0,h+1,0])
    for z in (20.5,29.5):
        m = block(-1,1,13.5,15.5,z-.28,z+.28)
        x,y,d = m.vertices.T
        x *= d
        y[y>14] = 14+3.8-.5*abs(d[y>14]-25)
        yield 'plate',m
    yield from roof()


def members():
    yield 'court',block(-35,35,-.6,-.25,-35,35)
    for k in range(4):
        yield from place(wing(),0,0,k)
