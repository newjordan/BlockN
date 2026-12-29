"""python -m scripts.jinju_nam_plates [--reload]"""
import sys
import numpy as np
from core.architecture.jinju_nam import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='168675',lotus='ed6138',gold='ffc040',collar='275872',shoe='275872',red='b72b1c',
                  pale='f6d79b',sun='ffda55',fire='ff3319',sky='46cdff',river='163663',taruki='287763')
    name = 'jinju_nam'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'sun':[1,.63,.05],'fire':[1,.06,.01],'sky':[.07,.5,1]})
    tri,rgb,r = reload(path)
    views = [('exterior',[.39,.66,-1],[0,13,-19],134,None),
             ('interior',[.43,.19,-1],[0,14,3],19,(2,-3)),
             ('section',[1,0,0],[0,27,0],65,(0,2)),
             ('joinery',[.62,.67,-1],[0,18,0],7.3,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<2.8)&(abs(z)<2.8)&(((y>16.1)|(r=="shoe"))&(y>=15.99)&(y<18.01))&np.isin(r,['jade','lotus','gold','shoe'])
            for role,dy in [('lotus',.45),('gold',1.15)]:
                tri[keep&(r==role),:,1] += dy
            tri[keep&((y>17.01)|((r=="shoe")&(y>16.9))),:,1] += 1.25
            return keep
        if i==2:
            return (x>-3)&(z>-27)
        if i==1:
            return (y<=19)&(z<15)&(x<12)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
