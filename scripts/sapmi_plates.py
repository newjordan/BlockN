"""python -m scripts.sapmi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sapmi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ice='b7d2de',snow='f1fbff',bark='39465b',log='a44832',hide='ddaf74',
                  stripe='97362b',pale='ac784c',stake='493026',fork='b76732',heel='e8a922',
                  tip='249694',lintel='844531',horn='f5dbab',tine='f5dbab',grille='e2ac59')
    path = OUT/'sapmi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,1.18,-1],[0,2,0],88,None),
             ('interior',[.5,.44,-1],[0,5,0],19,(2,-1)),
             ('section',[-1,0,0],[5,4,37],11,(0,5)),
             ('joinery',[.8,.5,-1],[-2,3.12,12],2.7,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9)&(z<9)
        if i==2:
            return ((tri[:,:,0].min(1)>4.999)&(x<10)&(abs(z-37)<6))|(roles=='ice')
        if i==3:
            keep = (abs(x+2)<1.5)&(abs(z-12)<1)&np.isin(roles,['stump','fork','heel','tip','lintel','horn','tine'])
            for role,delta in [('heel',[.65,-.44,.85]),('tip',[0,-.23,-.85]),('lintel',[0,.73,0])]:
                tri[keep&(roles==role)] += delta
            return keep
        return np.ones(len(tri),bool)
    compare('sapmi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
