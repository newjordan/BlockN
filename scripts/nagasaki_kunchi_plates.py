"""python -m scripts.nagasaki_kunchi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki_kunchi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(yaw="ce4422",pitch="1c9598",journal="ffbc37",heart="81362b",heel="bd672e",red="be341a",jade="168780",gold="ffb239",lamp="ffcf78",rafter="e18e56")
    path = OUT/'nagasaki_kunchi.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'lamp':[.86,.14,.02]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.25,.57,1],[0,18,0],133,None),
             ('interior',[.54,.78,1],[0,5,0],35,None),
             ('section',[0,0,1],[0,26,0],58,None),
             ('joinery',[.53,.63,1],[0,4,9],3.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (x*x+z*z<17**2)&(tri[:,:,1].max(1)<9)&(roles!="brace")
        if i==2:
            return (x*x+z*z<19**2)&(z<.4)
        if i==3:
            keep = (abs(x)<1.14)&(abs(z-9)<.8)&np.isin(roles,['heart','journal','pitch','yaw','heel'])
            for s in (-1,1):
                tri[keep&(roles=='yaw')&(s*(y-4)>0)] += [-.38,s*.52,-.07]
                tri[keep&(roles=='pitch')&(s*(z-9)>0)] += [.38,s*.05,s*.55]
                tri[keep&(roles=='heel')&(s*x>0)] += [s*.57,0,-.1]
            rgb[keep] *= 1.25
            return keep
        return np.ones(len(x),bool)
    compare('nagasaki_kunchi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
