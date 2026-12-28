"""python -m scripts.bhaktapur_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bhaktapur import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='bf9876',kawara='b85132',brick='bb573e',ridge='613127',
                  gold='ffcb45',eye='095367',bird='208a89',quill='24a39b',deck='c48348',
                  socket='8f442b',tundal='e69847',keeper='ffce45',jamb='391e19',
                  jali='562c21',rosette='dc943e',carving='743325',column='952717')
    path = OUT/'bhaktapur.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,1,-1],[0,6,0],94,None),
             ('interior',[.45,.26,-1],[0,6,20],18,(2,16)),
             ('section',[-1,.15,-.21],[0,9,25],24,(0,-2.2)),
             ('joinery',[1,.75,-.55],[0,1.4,20],2.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>15)&(abs(x)<15)&(y<13.5)
        if i==2:
            broad = np.isin(roles,["board","plate","ridge"]) & (z>12) & (abs(x)<14)
            tri[broad,:,0] = tri[broad,:,0].clip(-2.2,5)
            return (tri[:,:,0].min(1)<5)&(z>12)&(z<34)&(tri[:,:,0].max(1)>-2.2)
        if i==3:
            keep = (abs(x)<1)&(z>16)&(y<4.1)&np.isin(roles,['socket','tundal','keeper'])
            tri[keep&(roles=='tundal')] += [0,.83,-.16]
            tri[keep&(roles=='keeper')] += [0,.32,-.65]
            return keep
        return np.ones(len(tri),bool)
    compare('bhaktapur',tri,rgb,views,filters)


if __name__=='__main__':
    main()
