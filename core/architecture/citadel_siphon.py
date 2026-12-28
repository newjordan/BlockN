"""The Saddle: paired stone pressure lines under a low inspection causeway.

Local t runs inward from either cliff. A shared mid-landing connects the
high valve loft and the causeway without a stair crossing either wet shaft.
"""
import numpy as np


LENGTH = 96


def siphon(c):
    origin = c.d/2
    offset = (3+c.w/2)/2

    def lay(role, a, b, low, high, start, end):
        c.ashlar(role, ((a+b)/2, (low+high)/2, origin+(start+end)/2),
                 (b-a, high-low, end-start))

    # Six low arches; the continuous bed doubles as the patrol pavement base.
    for i in range(7):
        z = 24+8*i
        a, b = max(24,z-1), min(72,z+1)
        lay('pier', -6,6,0,4.4,max(24,a-.6),min(72,b+.6))
        lay('pier', -6,6,4.4,7.5,a,b)
        if i < 6:
            c.arch('z', origin+z+4,0,12,4.4,7.5,3,.6,19,10)
    lay('invert', -6,6,7.5,8,24,72)
    lay('road', -2.6,2.6,8,10,24,72)
    for s in (-1,1):
        for a,b in [(2.6,offset-.5),(offset+.5,6)]:
            lay('liner', *sorted((s*a,s*b)),8,9,24,72)
        lay('seal', *sorted((s*2.6,s*6)),9,10,24,72)
        lay('guard', *sorted((s*5.5,s*6)),10,11,24,72)
        for i in range(24):
            lay('crown', *sorted((s*5.5,s*6)),11,12,24+2*i,25+2*i)

    for far in (False,True):
        def at(t):
            return LENGTH-t if far else t

        def stone(role,a,b,low,high,t,u):
            lay(role,a,b,low,high,*sorted((at(t),at(u))))

        stone('road',-2.6,2.6,0,10,0,24)
        stone('road',-2.6,2.6,10,16,0,4)
        stone('road',-2.6,0,10,16,4,20)
        stone('road',-2.6,0,10,24,20,24)
        for i in range(40):
            t = 4+.4*i
            stone('tread',-2.6,0,16,16.2+.2*i,t,t+.4)
            if i < 29:
                stone('tread',0,2.6,10,15.8-.2*i,t,t+.4)
        stone('road',0,2.6,23.4,24,20,24)
        stone('guard',0,2.6,24,25,20,20.3)
        stone('guard',-2.6,2.6,24,25,23.6,24)
        bed = 23.6 if far else 24.2
        for s in (-1,1):
            def side(role,a,b,*args):
                stone(role,*sorted((s*a,s*b)),*args)

            # Two right-angle elbows cut out of each tower shoulder.
            side('pier',2.6,6,0,7.5,0,24)
            side('invert',2.6,6,7.5,8,0,24)
            for a,b in [(2.6,offset-.5),(offset+.5,6)]:
                side('liner',a,b,8,25.5,0,24)
            side('pier',offset-.5,offset+.5,8,bed,0,17.5)
            side('seal',offset-.5,offset+.5,9,25.5,18.5,24)
            # Lifted gate and bronze windlass over the intake throat.
            for dx in (-.7,.5):
                side('guide',offset+dx,offset+dx+.2,25.5,28.5,14.6,15.4)
            side('leaf',offset-.5,offset+.5,25.2,26.6,14.85,15.15)
            side('lift',offset-.1,offset+.1,26.6,28,14.9,15.1)
            side('axle',offset-.5,offset+.5,28,28.4,14.8,15.2)
            side('pier',6,7.5,0,25.5,0,24)
            for i in range(6):
                t = 4*i
                for a,b in [(0,1),(3,4)]:
                    side('pier',6,7.5,25.5,28,t+a,t+b)
                for a,b in [(0,.6),(3.4,4)]:
                    side('pier',6,7.5,28,30,t+a,t+b)
                c.arch('z',origin+at(t+2),s*6.75,1.5,28,30,1.4,.4,11,2)
            side('pier',6.6,7.5,30,37,0,24)
            for i in range(12):
                side('crown',6.6,7.5,37,38.4,2*i,2*i+1)
        c.arch('x',0,origin+at(12),24,30,37,6.6,.7,31,20)


def siphon_clear(c,lo,hi):
    def free(a,b,y,h,t,u):
        return not np.any((lo[:,0]<b-.001)&(hi[:,0]>a+.001)&(lo[:,1]<h-.001)&
                          (hi[:,1]>y+.001)&(lo[:,2]<c.d/2+u-.001)&(hi[:,2]>c.d/2+t+.001))

    if not free(.1,2.5,10,12.3,16,80):
        return False
    for s in (-1,1):
        x = s*(3+c.w/2)/2
        if not free(x-.5,x+.5,8,9,17.5,78.5):
            return False
        for z,bed,a,b in [(18,24.2,0,18),(78,23.6,78,96)]:
            if not (free(x-.5,x+.5,8,bed+.9,z-.5,z+.5) and
                    free(x-.5,x+.5,bed,bed+.9,a,b)):
                return False
    for far in (False,True):
        def walk(a,b,y,t,u):
            return free(a,b,y,y+2.3,*( (96-u,96-t) if far else (t,u) ))
        if not (walk(-2.5,2.5,16,0,4) and walk(-2.5,2.5,24,20.3,23.6)):
            return False
        for i in range(40):
            t = 4+.4*i
            if not walk(-2.5,-.1,16.2+.2*i,t,t+.4):
                return False
            if i<30 and not walk(.1,2.5,15.8-.2*i,t,t+.4):
                return False
    return True
