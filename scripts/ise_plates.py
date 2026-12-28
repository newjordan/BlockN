"""python -m scripts.ise_plates [--reload]"""
import sys
import numpy as np
from core.architecture import ise
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='dc984e',mune='913725',gold='ffce48',reed='b78448',rush='946536',
                  straw='c89552',panel='ffe0a4',gable='ebbe7b',column='b66632',pale='efcb96',
                  rail='af6a33',chigi='ffdb9a',billet='dfab67',cap='46352b',dais='ac4921')
    path = OUT/'ise.glb'
    if '--reload' not in sys.argv:
        export(path,ise.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.69,-1],[0,5,0],118,None),
             ('interior',[.48,.48,-1],[27,8,0],29,None),
             ('section',[-1,0,0],[27,9,-3],43,(0,27)),
             ('joinery',[1,.43,-.57],[37,14.5,0],5,None)]

    def filters(i):
        if i==1:
            return (tri[:,:,0].min(1)>12) & (tri[:,:,0].max(1)<42) & (tri[:,:,2].min(1)>=-12) & ~np.isin(roles,['reed','rush','straw','taruki','billet','cap','chigi','gold','panel','gable','pale','rail'])
        if i==2:
            return tri[:,:,0].max(1)<32
        if i==3:
            tri[roles=='mune',:,1] += .95
            return np.isin(roles,['fork','mune']) & (tri[:,:,0].max(1)>36)
        return np.ones(len(tri),bool)
    compare('ise',tri,rgb,views,filters)


if __name__=='__main__':
    main()
