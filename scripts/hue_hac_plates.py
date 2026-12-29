"""python -m scripts.hue_hac_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hue_hac import members
from .nara_tokae_plates import rotate_groups
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='boss':
                start,pivot = i,m.bounds.mean(0)
            if role=='pintle':
                groups.append((start,i,pivot))
            yield role,m
    export(path,stream,emission={'lamp':[1,.29,.04]})
    rotate_groups(path,groups,'Flight over the Perfume River',swing=.14,phase_step=np.pi/4)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pond='337c83',kawara='216558',red='ed1e14',gold='ffc144',pillar='af2718',lamp='ff8522',
                  ridge='d0962a',fascia='ab3421',reed='c38439',arm='c6341e',lintel='ba351b',
                  wing='fff9ec',body='fff0dd',head='fffefe',neck='fffafa',ink='192438',beak='ff9831',
                  boss='ad431e',lug='b65729',spar='719338',pintle='237f89',drift='ffbb19',cap='29808a')
    path = OUT/'hue_hac.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.43,-1],[0,11,-4],94,None),
             ('interior',[.4,.74,-1],[0,2,-17],26,None),
             ('section',[1,0,0],[0,13,-4],48,None),
             ('joinery',[.68,.83,-1],[0,.34,-17],4.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(y<9)&(roles!='pond')&(roles!='pillar')&~np.isin(roles,['screenpost','reed','gold'])
        if i==2:
            return (x<.3)&(x>-33)&(roles!='pond')
        if i==3:
            keep = (abs(x)<1)&np.isin(roles,['boss','spar','lug','drift','pintle','cap','bed'])
            tri[roles=='spar',:,2] = tri[roles=='spar',:,2].clip(-18.65,-15.35)
            for r in ['spar','drift','lug']:
                mask = roles==r
                axis = 2 if r=='lug' else 0
                tri[mask,:,axis] += {'lug':.25,'spar':.5,'drift':1.3}[r]*np.sign((x[mask] if r=='spar' else z[mask]+17)[:,None])
            tri[roles=='bed',:,1] -= .4
            tri[np.isin(roles,['cap','pintle']),:,1] += 1.05
            return keep
        return np.ones(len(x),bool)
    compare('hue_hac',tri,rgb,views,filters)


if __name__=='__main__':
    main()
