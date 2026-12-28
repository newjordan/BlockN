"""python -m scripts.butai_plates"""
import numpy as np
from core.architecture.butai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(shelf='878060', bench='788257', soseki='afa697', mast='80452c',
                  cross='bf7138', long='d79b5c', daito='ce8545', deck='e4b77e',
                  rail='be3c19', newel='aa321a', bronze='4b7164', column='b94324',
                  paper='fff3cf', gilt='ffc74b', plinth='a99b86')
    path = OUT/'butai.glb'
    export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior',[-.64,.37,-1],[0,1,6],68,None),
             ('interior',[.52,.22,-1],[0,-6,-10],18,(2,-12.9)),
             ('section',[-1,0,0],[0,1,6],55,(0,-.12)),
             ('joinery',[.78,.41,-1],[15,-4.63,-15],2.3,None)]

    def filters(i):
        if i == 3:
            return np.isin(roles,['mast','cross','long','kusabi']) & (tri[:,:,2].min(1)<-14)
        return np.ones(len(tri),bool)
    compare('butai',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
