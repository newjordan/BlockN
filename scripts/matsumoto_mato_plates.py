"""python -m scripts.matsumoto_mato_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsumoto_mato import members, groups, LENGTH
from .echizen_suki_plates import four_bar
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    four_bar(path,members,groups,LENGTH,'Winter salute',43,6)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffba29',red='ef3622',paper='fff4e1',ivory='ffd997',ink='141a35',
                  snow='dcebf3',straw='ad7947',standard='833721',drift='ffc133',stub='218479',
                  journal='eb7c26',arm='d83620',eye='eb9832',nut='311e23',head='262136',
                  kawara='253347',renji='151520',plaster='fff6dc',sill='311f22')
    path = OUT/'matsumoto_mato.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.29,.53,-1],[0,10,-16],103,None),
             ('interior',[.42,.47,-1],[0,12,0],24,(2,-2)),
             ('section',[-1,.16,-.08],[0,12,-17],68,(0,-.01)),
             ('joinery',[.8,.54,-1],[-2,3.7,-19],3.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<14)&(z>-12)&(y<21)
        if i==3:
            keep = (abs(x+2)<1)&((roles=='standard')|(y>2.95))&np.isin(roles,['standard','stub','drift','journal','head'])
            for role,d in [('stub',.8),('journal',-.44),('head',-.72)]:
                tri[keep&(roles==role),:,2] += d
            tri[keep&(roles=='drift'),:,0] += 1.08
            return keep
        return np.ones(len(y),bool)
    compare('matsumoto_mato',tri,rgb,views,filters)


if __name__=='__main__':
    main()
