"""python -m scripts.petajavesi_soitto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.petajavesi_soitto import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='b65724',toe='e39847',drift='ffda44',brass='f4bb50',log='98412b',
                  sea='166366',ice='318589',jade='409583',pine='b05832',gold='f2c476',
                  ivory='fff7e1',pipe='fdd775',mouth='351d16',slate='23445a',cross='ffcd51')
    name = 'petajavesi_soitto'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.73,.48,-1],[0,22,0],82,None),
             ('interior',[.35,.24,-1],[0,10,4],26,(2,0)),
             ('section',[0,0,-1],[0,29,0],69,(2,0)),
             ('joinery',[1,.85,.56],[10,21.85,0],3.9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (tri[:,:,2].max(1)>0)
        if i==2:
            return (tri[:,:,2].max(1)>0)&(tri[:,:,2].min(1)<10.5)
        if i==3:
            keep = (x>9)&(abs(z)<4)&(y<21.8)&np.isin(roles,['toe','heel','drift'])
            tri[roles=='toe',:,1] += .98
            tri[roles=='drift',:,0] += 1.24
            tri[roles=='drift',:,1] += .52
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
