"""python -m scripts.powys_awen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.powys_awen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hammer='a7431b',pillar='e99031',pin='ffcf36',foot='766862',mast='913618',
                  neck='ffa627',string='fff59b',arch='e48638',knee='df853a',rafter='bd6431',
                  light='ffeaaa',roof='295661',green='257c68',gold='ffb320',seam='418579',
                  skirt='397569',eave='bb3218',tier='905830',seat='ffbd4e',back='c63721',
                  stage='e19849',deck='ac7443',finial='ffcc24',wind='ed9e48')
    name = 'powys_awen'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.35,.45,-1],[0,13,0],99,None),
             ('interior',[.22,.22,-1],[24,12,0],25,(2,-1)),
             ('section',[0,0,-1],[0,19,0],92,(2,-1)),
             ('joinery',[.62,.45,-1],[26.9,15.5,0],11,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (x>22)&(abs(z)<1)&np.isin(r,['hammer','pin','pillar'])
            tri[keep&(r=='pin'),:,2] -= 2
            tri[keep&(r=='pillar'),:,1] += 2.2
            return keep
        if i==1:
            return ~np.isin(r,['roof','gold','seam','skirt'])&(x>10)&(z<31)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
