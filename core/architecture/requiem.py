"""Requiem: a double charnel range across a processional garth."""
from math import pi, sin, cos
import numpy as np
from .galilee import WEST, barrel

X = 20


def ossuary(c):
    z = c.cross

    def lay(part,x,v,y,w,d,h,role='transept'):
        c.ashlar(role,(X+x,c.b+y+h/2,z+v),(w,h,d),requiem=part)

    def opening(x,v,y,w,h,turn=False,glass=False):
        c.window('clerestory_frame' if glass else 'nave_arcade',X+x,c.b+y,z+v,
                 w,h,.5,pi/2 if turn else 0,glazed=glass)

    edge = c.w*.51-X
    lay('entry',edge/2,0,-c.b,-edge,6,c.b,'foundation')
    lay('garth',15,0,-c.b,31,29,c.b,'foundation')
    # West walk and east charnel house. Three through arches tie each
    # tier of the latter into the processional circuit.
    for x,w in ((2,4),(27,6)):
        lay(('deck',x),x,0,4.6,w,28,.4,'floor')
        for v in range(-12,13,4):
            opening(x-w/2,v,0,4,4.6,True)
            opening(x+w/2,v,0,4,4.6,True,x==27)
            if x==27:
                opening(24,v,5,4,4,True,abs(v)!=12)
                opening(30,v,5,4,4,True,True)
            else:
                lay('coping',0,v,5,.45,4,1,'sill')
        for v in range(-10,11,4):
            opening(x,v,0,w,4.6)
            if x==27:
                for y in (0,5):
                    for s in (-1,1):
                        for offset in (-.87,.87):
                            u = x+s*2.12
                            for j in range(3):
                                base = y+j*.87
                                lay('coffer',u,v+offset,base,1,1.65,.69,'cloister_pier')
                                lay('lid',u,v+offset,base+.69,1.1,1.72,.18,'pier_capital')
                                lay('seal',u-s*.55,v+offset,base+.2,.13,.32,.32,'vault_boss')
    barrel(c,X+27,z-14-WEST,28,c.b+9,3,3.6)

    # Linked dancers: an open skull ring, hanging ribs and alternating
    # bent knees, with the hands mortised into the next figure.
    def dance(x,v,sign):
        def bone(points,r=.075,closed=False):
            c.rib('pier_capital',[(X+x+sign*a,c.b+5.2+b,z+v) for a,b in points],r,closed)
        bone([(.22*cos(i*pi/5),1.65+.23*sin(i*pi/5)) for i in range(10)],.083,True)
        bone([(0,1.5),(0,.67)])
        bone([(-1,1),(-.54,1.45),(0,1.29),(.57,1.06),(1,1)])
        for y in (.9,1.1):
            bone([(-.27,y-.08),(0,y),(.27,y-.08)])
        for a in (-1,1):
            bone([(0,.71),(.21*a,.68),(.35*a+.24,.39),(.48*a,0)])

    for s in (-1,1):
        opening(2,s*14,0,4,4.6)
        opening(27,s*14,0,6,4.6,False,True)
        opening(27,s*14,5,6,4,False,True)
        lay(('walk',s),14,s*12,4.6,20,4,.4,'floor')
        for x in range(6,23,4):
            for v in (10,14):
                opening(x,s*v,0,4,4.6)
                if x!=14:
                    lay('base',x,s*v,5,4,.46,.2,'sill')
                    for a in (-1,1):
                        dance(x+a,s*v,a)
                    for end in ((-2,2) if x in (10,22) else (-2,)):
                        lay("jamb",x+end,s*v,5.2,.24,.4,1.9,"pier_shaft")
                    lay('frieze',x,s*v,7.1,4,.46,.24,'sill')
                    c.arch('facade_gallery',X+x,c.b+7.34,z+s*v,4,2.8,.48,.23,cusped=True)
                    c.profiled_prism('pinnacle',X+x-2,c.b+8.8,z+s*v,.37,.37,2.8)
        # A raised landing returns across the outer arch at x=14.
        lay('stairbed',8.5,s*16,-c.b,13,3.5,c.b,'foundation')
        for j in range(25):
            lay(('step',s,j),4.15+.3*j,s*16,0,.3,3.5,(j+1)/5,'approach_step')
        lay(('landing',s),13.25,s*16,0,3.5,3.5,5)
        lay('newel',14.75,s*16,5,.5,3.5,1,'sill')
        for v in (14.45,17.55):
            c.rib('sill',[(X+4,c.b+.94,z+s*v),(X+11.5,c.b+5.94,z+s*v)],.14)
            for j in range(0,25,3):
                lay('post',4.15+.3*j,s*v,(j+1)/5,.22,.22,.82,'pier_shaft')

        # Two pierced longitudinal spines support the chantry. The middle
        # bay opens toward the altar; side lancets admit raking light.
        for v in range(-8,9,4):
            opening(14+s*2,v,0,4,4.6,True)
            opening(14+s*2,v,5,4,5,True,True)
        opening(14,s*10,5,4,5)
        lay('altar',14+s*1.19,0,5,.78,2,1.1,'pier_capital')
    lay('chantry',14,0,4.6,4,20,.4,'floor')
    barrel(c,X+14,z-10-WEST,20,c.b+10,2,2.6)


def route():
    for x in np.arange(-4,2.1,.25):
        yield x,0,0
    for v in np.arange(-12,12.1,.25):
        yield 2,v,0
        yield 27,v,0
        yield 27,v,5
        yield 14,v,5
    for s in (-1,1):
        for x in np.arange(2,27.1,.25):
            yield x,s*12,0
            yield x,s*12,5
        for j in range(25):
            yield 4.15+.3*j,s*16,(j+1)/5
        for x in np.arange(11.5,14,.25):
            yield x,s*16,5
        for v in np.arange(12,16.1,.25):
            yield 14,s*v,5
        for v in np.arange(12,16.1,.25):
            yield 3,s*v,0
        for x in np.arange(3,4,.25):
            yield x,s*16,0


def faults(tri,cross):
    from .stone_routes import blocked
    yield from blocked(tri[tri[:,:,0].max(1)>X-4.1]-[X,.45,cross],route())
