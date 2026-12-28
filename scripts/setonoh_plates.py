"""python -m scripts.setonoh_plates [--reload]"""
import sys
import numpy as np
from core.architecture.setonoh import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(head='95532f',sleeper='e69b55',sole='269486',crown='ffba19',
                  jar='a64023',water='458291',mat='dab35c',tier='a13e24',column='dc4927',
                  cedar='fbd49b',pine='287655',board='e9ac64',rail='ed5033',hashira='b64126')
    path = OUT/'setonoh.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.83,.85,.56],[-5,4,-3],100,None),
             ('interior',[.47,.39,-1],[0,7,2],30,None),
             ('section',[1,0,0],[0,7,-9],51,(0,.12)),
             ('joinery',[.55,.58,1],[0,1.94,-6],3.98,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>-10)&(abs(x)<12)&~np.isin(roles,'water kawara taruki ridge fascia tier joist mat step raker purlin column pile'.split())
        if i==2:
            return ((abs(x)<2.85)|((abs(x)<6.6)&(z>-10)))&(roles!='water')
        if i==3:
            keep = np.isin(roles,['head','sleeper','sole','crown'])&(abs(x)<1.44)&(abs(z+6)<.35)
            tri[roles=='sleeper'] += [0,.94,0]
            tri[roles=='head'] -= [0,.55,0]
            for role,dx,dy in [('sole',-.48,0),('crown',.48,.32)]:
                mask = roles==role
                tri[mask,:,0] += dx*np.sign(z[mask,None]+6)
                tri[mask,:,1] += dy
            return keep
        return np.ones(len(tri),bool)
    compare('setonoh',tri,rgb,views,filters)


if __name__=='__main__':
    main()
