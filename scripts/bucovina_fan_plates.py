"""python -m scripts.bucovina_fan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bucovina_fan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(collar='167879',dog='ffb921',bolt='e64724',mast='a2572e',
                  gold='e89b30',straw='f1bf63',red='ae3625',kawara='44596a',queen='c14d2b',
                  rafter='bc7945',knee='ce7538',plate='773127')
    path = OUT/'bucovina_fan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.63,.57,1],[0,13,0],167,None),
             ('interior',[.55,.38,1],[0,12,0],34,None),
             ('section',[1,.085,.12],[0,17,0],39,None),
             ('joinery',[.8,.62,1],[0,14.9,6],5.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            within = (tri[:,:,0].min(1)<12.5)&(tri[:,:,0].max(1)>-12.5)
            tri[:,:,0] = np.clip(tri[:,:,0],-12.5,12.5)
            return within&(abs(z)<10)&(tri[:,:,1].max(1)<22)&~np.isin(roles,['kawara','red','rafter'])
        if i==2:
            within = (tri[:,:,0].min(1)<1)&(tri[:,:,0].max(1)>-7)
            tri[:,:,0] = np.clip(tri[:,:,0],-7,1)
            return within&(abs(z)<12)
        if i==3:
            keep = (abs(x)<2)&(abs(z-6)<2)&np.isin(roles,['mast','dog','bolt','collar'])
            tri[keep&(roles=='dog')] += [1.45,0,0]
            tri[keep&(roles=='bolt')] += [0,0,1.6]
            return keep
        return np.ones(len(x),bool)
    compare('bucovina_fan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
