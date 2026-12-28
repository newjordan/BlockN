"""python -m scripts.zosen_plates [--reload]"""
import sys
import numpy as np
from core.architecture import zosen
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pillar='ad3019',water='26879a',quay='897e70',jaw='bb4023',upper='ffcf15',
                  lower='ec7524',bed='cda577',rib='edb76b',hull='a8532b',wale='b62012',
                  gate='683d26',lining='a36536',queen='af3919',ridge='bc5422')
    path = OUT/'zosen.glb'
    if '--reload' not in sys.argv:
        export(path,zosen.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.71,.45,-1],[0,14,-6],101,None),
             ('interior',[.48,.74,-1],[9,4,-4],32,(2,-16)),
             ('section',[0,0,-1],[0,16,0],53,None),
             ('joinery',[.68,.52,-1],[10,1,0],5.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return y<10
        if i==2:
            return (tri[:,:,2].min(1)<2.1)&(tri[:,:,2].max(1)>-2.1)|np.isin(roles,["quay","ishi","keel","lining","plate"])
        if i==3:
            keep = (abs(x-10)<3)&(abs(z)<1)&np.isin(roles,['jaw','sleeper','upper','lower','bed'])
            tri[roles=='upper',:,0] += .97
            tri[roles=='upper',:,1] += .32
            tri[roles=='lower',:,0] -= .87
            tri[(roles=='jaw')&(x>10),:,2] -= 1.32
            tri[roles=='sleeper',:,1] -= .18
            return keep
        return np.ones(len(tri),bool)
    compare('zosen',tri,rgb,views,filters)


if __name__=='__main__':
    main()
