"""python -m scripts.kumano_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kumano import members, HEIGHT
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bark='553834',cedar='794937',rail='ed4924',hijiki='d85b2d',hashira='d93416',
                  pile='a54322',radial='df9247',crag='49584e',gold='ffc548',chigi='e49e38')
    path = OUT/'kumano.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.64,-.56],[0,25,0],79,None),
             ('interior',[.65,.52,-1],[20,3,8],13,None),
             ('section',[0,.025,-1],[0,25,0],68,(2,0)),
             ('joinery',[.7,.57,-1],[23.3,HEIGHT-.95,0],3.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>13)&(y<10)&(z>2)&(z<16)&~np.isin(roles,['bark','cedar','ridge','taruki','fascia','crag'])
        if i==2:
            return (tri[:,:,2].min(1)<5)|(roles=='crag')
        if i==3:
            keep = (abs(z)<.6)&(x>19)&np.isin(roles,['pile','kusabi','radial'])
            tri[keep&(roles=='kusabi')] += [.25,.22,-1.05]
            tri[keep&(roles=='radial')] += [0,.78,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kumano',tri,rgb,views,filters)


if __name__=='__main__':
    main()
