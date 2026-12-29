"""python -m scripts.saimaa_jahti_plates [--reload]"""
import sys
import numpy as np
from core.architecture.saimaa_jahti import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ice='97ccda',fir='e5b370',red='ae3927',glass='ffdd92',post='823620',
                  tar='245166',blue='35677c',brass='efb64a',linen='fff5db',seat='cf7331',
                  rib='a64728',web='db873e',mast='bd5e26',heart='bd5a2a',sap='e8a557',
                  oak='137272',birch='30c3bc',tie='904127',knee='d67832')
    path = OUT/'saimaa_jahti.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.67,.64,-1],[0,8,-11],154,None),
             ('interior',[.22,.26,-1],[-9,18,-3],44,(2,-18)),
             ('section',[0,0,-1],[-27,16,0],58,(2,-.35)),
             ('joinery',[1,.68,-.52],[-9,33.6,1],5.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x+9)<9)&(y>=0)&~np.isin(roles,['tar','blue','brass'])
        if i==2:
            return (x<0)&(z<3)&(roles!='ice')
        if i==3:
            keep = (abs(x+9)<1)&np.isin(roles,['heart','sap','oak','birch'])
            tri[keep&(roles=='heart')] += [0,-1,-.65]
            tri[keep&(roles=='sap')] += [0,1,.65]
            tri[keep&(roles=='oak')] += [1.55,.25,-.45]
            tri[keep&(roles=='birch')] += [.22,0,.45]
            return keep
        return np.ones(len(tri),bool)
    compare('saimaa_jahti',tri,rgb,views,filters)


if __name__=='__main__':
    main()
