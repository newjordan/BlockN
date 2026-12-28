"""Mountain shukubō: eight stair flights slung from nine portals. Y up, metres."""
from .daibutsuden import tier
from .garan import place
from .kigumi import block


def link():
    for x in (-.32,.22):
        yield 'limb', block(x,x+.1,.1,.8,-.05,.05)
    for y in (0,.8):
        yield 'bow', block(-.32,.32,y,y+.1,-.05,.05)


def suspension():
    # The alternating links hook over one another with a full bar of overlap per end.
    for i in range(9):
        for role,m in place(link(),0,0,i%2):
            yield role,m.apply_translation([0,.7*i-1,0])
    yield 'kusabi', block(-.22,.22,5.1,5.4,-.87,.87)


def portal(height):
    for s in (-1,1):
        z = s*4
        yield 'ishi', block(-.67,.67,-height,1-height,z-.67,z+.67)
        yield 'pillar', block(-.45,.45,1-height,4.4,z-.45,z+.45)
        yield 'cap', block(-.6,.6,4.4,4.6,z-.6,z+.6)
        yield from place(suspension(),0,s*2.6)
    # Two outer laminations and interrupted heart leave two chain mortises.
    for x in (-.55,.32):
        yield 'lamella', block(x,x+.23,4.6,5.1,-5,5)
    for a,b in [(-5,-2.65),(-2.55,2.55),(2.65,5)]:
        yield 'heart', block(-.32,.32,4.6,5.1,a,b)
    yield 'bearer', block(-.22,.22,-.9,-.5,-3,3)
    for z in (-1.6,0,1.6):
        yield 'joist', block(-.6,.6,-.5,-.15,z-.14,z+.14)
    for j in range(4):
        x = -.6+j*.3
        yield 'landing', block(x,x+.3,-.15,0,-2,2)


def flight():
    def incline(role,y,h,z,w):
        m = block(.6,5.4,y,y+h,z-w,z+w)
        m.vertices[:,1] += (m.vertices[:,0]-.6)*.625
        return role,m
    for z in (-1.6,0,1.6):
        yield incline('stringer',-.5,.35,z,.14)
    for i in range(15):
        x,y = .6+i*.32,i*.2
        step = block(x,x+.32,y-.15,y+.2,-2,2)
        step.vertices[step.vertices[:,1]<y,1] += (step.vertices[step.vertices[:,1]<y,0]-x)*.625
        yield 'tread',step
        for z in (-1.85,1.85):
            yield 'picket',block(x+.12,x+.2,y+.2,y+1.1,z-.05,z+.05)
    for z in (-1.85,1.85):
        yield incline('rail',1.03,.14,z,.09)


def lodge():
    yield from tier(18,16,13,19,10)
    yield 'ridge',block(-3,3,23,23.22,-1,1)
    yield "crest",block(-3.4,3.4,23.22,23.8,-.32,.32)
    for x in (-12,-6,6,12):
        for z in range(-10,11,5):
            yield 'column',block(x-.35,x+.35,0,12,z-.35,z+.35)
        yield 'summer',block(x-.39,x+.39,12,12.5,-16,16)
        for j in range(4):
            for i in range(10):
                u = x+(.5+i*.51)*(1 if x>0 else -1)
                z = j*5-9.65
                yield 'tatami',block(u-.25,u+.25,0,.14,z,z+4.3)
    for i in range(21):
        z = i-10
        yield 'coffer',block(-12,12,12.5,12.8,z-.09,z+.09)


def members():
    for i in range(9):
        x,y = -24+6*i,8+3*i
        for role,m in portal(y):
            yield role,m.apply_translation([x,y,0])
        if i<8:
            for role,m in flight():
                yield role,m.apply_translation([x,y,0])
            for z in (-4,4):
                for h in range(3,y+2,4):
                    yield 'nuki',block(x+.45,x+5.55,h,h+.32,z-.18,z+.18)
    for side,y in [(-1,8),(1,32)]:
        for role,m in place(lodge(),44*side,0,1 if side<0 else 3):
            yield role,m.apply_translation([0,y,0])
        for j in range(22):
            z = 2*j-22
            edge = 26+(7*j%9)*.12
            yield 'ishi',block(*sorted((side*edge,side*(65+j%3))),0,y-1,z,z+2)
        yield 'terrace',block(*sorted((side*25,side*65)),y-1,y,-22,22)
        yield 'threshold',block(*sorted((side*24.6,side*25)),y-.5,y,-2,2)
