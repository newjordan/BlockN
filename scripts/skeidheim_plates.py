"""python -m scripts.skeidheim_plates [--reload]"""
import sys
import numpy as np
from core.architecture import skeidheim
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fore='bc6334',aft='f2b95c',lock='dc3731',pine='dd924c',tar='9d502b',
                  wale='b42e28',rib='d9a966',stem='76351c',split='544237',shake='725546',
                  pad='aca69e',mast='62301d',tie='844329',knee='d78843',wall='b97039',
                  gable='cc8751',barge='bf472e',king='673821',plate='572d20')
    path = OUT/'skeidheim.glb'
    if '--reload' not in sys.argv:
        export(path,skeidheim.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.8,.4,-1],[0,8,0],67,None),
             ('interior',[.28,.74,-1],[0,4,-2],41,(2,-23)),
             ('section',[0,0,-1],[0,10,0],31,(2,-.38)),
             ('joinery',[1,.55,-.5],[5.5,.8,0],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,['split','shake','wall','gable','spar','plate','ridge','barge','king'])
        if i==2:
            return (z<3)|np.isin(roles,['plate','ridge'])
        if i==3:
            keep = (x>0)&np.isin(roles,['fore','aft','lock'])
            tri[keep&(roles=='fore'),:,1] -= .55
            tri[keep&(roles=='aft'),:,1] += .55
            tri[keep&(roles=='lock'),:,0] += 1.65
            return keep
        return np.ones(len(tri),bool)
    compare('skeidheim',tri,rgb,views,filters)


if __name__=='__main__':
    main()
