"""python -m scripts.kumasi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kumasi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(reed='bd8846',straw='d29d54',clay='a3361a',earth='893820',court='daa467',
                  gold='ffc145',diamond='f6e2b3',relief='f08444',crest='553728',rail='bf5922',
                  stile='248381',pin='ffc854',neck='df912c',tip='df912c',boss='d74c2a')
    path = OUT/'kumasi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.84,-1],[0,4,0],91,None),
             ('interior',[.42,.36,-1],[0,3,24],20,(2,20)),
             ('section',[-1,0,0],[0,7,25],19,(0,-.02)),
             ('joinery',[.65,.38,1],[1.5,4.55,21],2.85,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<5.8)&(z>20)&~np.isin(roles,['reed','straw','rafter'])
        if i==2:
            return ((x<3)&(x>-3)&(z>18)) | (roles=="earth")
        if i==3:
            keep = (x>0)&(x<3)&(abs(z-21)<.3)&np.isin(roles,['rail','stile','boss','neck','tip','pin'])
            for role,dz in [('rail',-.6),('stile',.45),('pin',.88)]:
                tri[keep&(roles==role),:,2] += dz
            return keep
        return np.ones(len(tri),bool)
    compare('kumasi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
