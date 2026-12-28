"""python -m scripts.mino_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mino import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(paper='ffe9b3',arbor='cf5024',journal='ffc550',bearing='9a4921',
                  pulp='6cabaa',reed='ffda83',socket='ce8723',sling='a6391c',
                  hashira='b43719',pier='ad3016',keta='bc4923',standard='81351a')
    path = OUT/'mino.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    assert (roles=="saddle").sum()==458*12
    views = [('exterior',[.55,.62,-1],[0,6,0],103,None),
             ('interior',[.45,.59,-1],[0,1,8],22,(2,3)),
             ('section',[0,0,-1],[0,15,0],42,(2,0)),
             ('joinery',[1,.65,-.75],[7.35,3.6,6],2.65,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        center = (abs(x)<19)&(abs(z)<19)
        if i==1:
            return center&(y<5)&(z<15)
        if i==2:
            return center&(z<8)
        if i==3:
            keep = (z>5)&(z<7)&np.isin(roles,['arbor','journal','bearing','standard'])
            # Extract the square-bored journal axially from its housing.
            tri[keep&(roles=='journal')&(x>0),:,0] += 1
            return keep
        return np.ones(len(tri),bool)
    compare('mino',tri,rgb,views,filters)


if __name__=='__main__':
    main()
