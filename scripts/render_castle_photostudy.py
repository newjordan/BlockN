"""Offline Cycles stills from BlockN placements. bpy 4.5, numpy, trimesh, scipy.

Coordinates remain right-handed: BlockN (x,y,z) -> Blender (x,-z,y). The
scene is batched by substance, not imported as tens of thousands of objects.
No photo geometry, matte painting, or castle imagery is used in the scenes.
"""
import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from collections import defaultdict

import bpy
import numpy as np
import trimesh
from mathutils import Vector
from neuschwanstein_camera import fit

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'builds/german-castles'
SLUGS=('neuschwanstein-inspired-palace','burg-eltz-inspired-castle','hohenzollern-inspired-castle')
sys.path.insert(0,str(ROOT))
from core.architecture.alpine_site import bedrock
from scipy.ndimage import map_coordinates
CUBE=trimesh.creation.box(); RNG=np.random.default_rng(318)


def linear(color):
    s=np.clip(np.asarray(color),0,1);return np.where(s<.04045,s/12.92,((s+.055)/1.055)**2.4)


def material(name,colors,rough=.82,grain=3.,bump=.04):
    m=bpy.data.materials.new(name);m.use_nodes=True;nt=m.node_tree;pr=nt.nodes.get('Principled BSDF');pr.inputs['Roughness'].default_value=rough
    geo=nt.nodes.new('ShaderNodeNewGeometry'); noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=grain;noise.inputs['Detail'].default_value=4.5;noise.inputs['Roughness'].default_value=.62;nt.links.new(geo.outputs['Position'],noise.inputs['Vector'])
    ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.18;ramp.color_ramp.elements[1].position=.82
    for e,color in zip(ramp.color_ramp.elements,colors):e.color=(*linear(color),1)
    nt.links.new(noise.outputs['Fac'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],pr.inputs['Base Color'])
    if bump:
        relief=nt.nodes.new('ShaderNodeBump');relief.inputs['Distance'].default_value=bump;relief.inputs['Strength'].default_value=.35;nt.links.new(noise.outputs['Fac'],relief.inputs['Height']);nt.links.new(relief.outputs[0],pr.inputs['Normal'])
    return m


def batch(name,verts,faces,mat,collection=None,smooth=False):
    v=np.ascontiguousarray(verts,dtype=np.float32);f=np.ascontiguousarray(faces,dtype=np.int32);m=bpy.data.meshes.new(name);m.vertices.add(len(v));m.vertices.foreach_set('co',v.ravel());m.loops.add(3*len(f));m.loops.foreach_set('vertex_index',f.ravel());m.polygons.add(len(f));m.polygons.foreach_set('loop_start',np.arange(0,3*len(f),3,dtype=np.int32));m.polygons.foreach_set('loop_total',np.full(len(f),3,dtype=np.int32));m.update(calc_edges=True);obj=bpy.data.objects.new(name,m);(collection or bpy.context.scene.collection).objects.link(obj);obj.data.materials.append(mat)
    m.polygons.foreach_set('use_smooth',np.full(len(f),smooth,dtype=bool));m.update()
    return obj


def build_castle(doc):
    groups=defaultdict(list)
    for p in doc['placements']:
        q=p['parameters'];sub=p['substance'];role=p['role']
        # In a landscape view the uncut DGM is the ground. The same crop's
        # museum plinth (with sawn sides and underside) belongs only in the GLB.
        if role=='crag' and doc['request']['product']==SLUGS[0]:continue
        cat='rock' if role=='crag' else ('glass' if role=='light' else sub)
        groups[(cat,tuple(p['material'][:3]))].append(p)
    for (sub,rgb),parts in groups.items():
        c=np.array(rgb)/255; verts=[];faces=[]; patina=[];n=0
        roof=sub=='slate'; rock=sub=='rock'; glass=sub=='glass'; dark=.53 if rock else (.65 if roof else .89)
        m=material(sub,[c*dark,np.clip(c*(1.23 if rock else 1.045),0,1)],rough=.21 if glass else (.48 if roof else .84),grain=1.1 if rock else (8 if roof else 10),bump=.53 if rock else (.013 if glass else .036))
        if glass:
            pr=m.node_tree.nodes.get('Principled BSDF');pr.inputs['Metallic'].default_value=.35;pr.inputs['Coat Weight'].default_value=.44
        for p in parts:
            q=p['parameters'];v=np.asarray(q.get('vertices',CUBE.vertices));dims=np.array(p['dimensions']); shrink=np.maximum(1-.011/dims,.98) if not glass and not rock else 1.
            v=v*dims*shrink+np.asarray(p['position']);v=v[:,[0,2,1]].copy();v[:,1]*=-1
            verts.append(v);faces.append(np.asarray(q.get('faces',CUBE.faces))+n);n+=len(v)
            # A small color shift per cut member makes the coursing legible in
            # diffuse light; don't fake mortar with a grid across arched reveals.
            patina.extend([RNG.uniform(.83,1.) if not glass else 1.]*len(v))
        obj=batch(sub,np.vstack(verts),np.vstack(faces),m)
        attribute=obj.data.attributes.new('Stone tone','FLOAT','POINT');attribute.data.foreach_set('value',np.asarray(patina,'f4'))
        nt=m.node_tree;attr=nt.nodes.new('ShaderNodeAttribute');attr.attribute_name='Stone tone';mul=nt.nodes.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;pr=nt.nodes.get('Principled BSDF');nt.links.new(pr.inputs['Base Color'].links[0].from_socket,mul.inputs[1]);nt.links.new(attr.outputs['Fac'],mul.inputs[2]);nt.links.new(mul.outputs[0],pr.inputs['Base Color'])


@lru_cache(maxsize=1)
def valley():
    path=ROOT/'public/castle-survey/schwangau-valley.npz'
    with np.load(path) as data:return data['elevation'],data['bounds']


def utm(x,y):
    a=math.radians(25.291);u=np.asarray(x)+6.36;v=np.asarray(y)-3.03
    return 631615.119+u*math.cos(a)-v*math.sin(a),5268603.162+u*math.sin(a)+v*math.cos(a)


def ground(x,y,region,w,d,base):
    if region==0:
        x,y=np.broadcast_arrays(x,y);e,n=utm(x,y);g,(x0,y0,x1,y1)=valley()
        far=map_coordinates(g,np.array([(n-y0)/25-.5,(e-x0)/25-.5]).reshape(2,-1),order=1,mode='nearest').reshape(x.shape)-961.75
        dist=np.maximum(np.abs(x),np.abs(y));blend=np.clip((160-dist)/45,0,1)
        return base+blend*bedrock(x,y)+(1-blend)*far-.25
    rr=np.hypot(x/(w*.53),y/(d*.54));dist=np.hypot(x,y)
    # A steep south-facing spur opens to the plain beyond, rather than a ring
    # of mountains. Field boundaries follow the valley floor in the distance.
    noise=2.8*np.sin(.065*x+.043*y)+2.2*np.sin(.103*y-.011*x)+.72*np.cos(.22*x+.14*y)
    skirt=np.exp(-np.maximum(0,rr-.85)**1.35*1.42)
    valley_floor=-24+noise+5*np.sin(x*.018)+2*np.sin(y*.017)
    near=(base-.55)*skirt+(1-skirt)*valley_floor
    blend=np.clip((dist-140)/500,0,1);plain=(-62 if region==0 else -24)+12*np.sin(y*.005+x*.003)+5*np.cos(x*.014)
    ridge=(24 if region==0 else 70)*(1+.55*np.cos(y*.008-x*.008))*(.5+.5*np.cos(x*.003+y*.004))
    if region==1:
        # Eltzbach cuts around the isolated rock. The far slope is wooded,
        # not grass fields stretching to a row of alpine peaks.
        floodplain=-17+42*(1-np.exp(-((y+30)/115)**2))+noise*.42
        terrain=(1-blend)*near+blend*(plain+.42*ridge)
        cut=3.6*np.clip((y-9)/5,0,1)*np.exp(-(x/20)**4)*np.exp(-((y-19)/15)**4)
        return terrain + np.clip(dist/92-.4,0,1)*(floodplain-terrain)-cut
    # Zeller Horn looks across the summit towards the low Alb foreland.
    # Far ground should fall below the ridge silhouette, not climb behind it.
    return (1-blend)*near+blend*(-170+26*np.cos(x*.007)+18*np.sin(y*.009))


def terrain(region,w,d,base):
    extent=11000 if region==0 else 2200
    ax=np.r_[-np.geomspace(extent,151,200),np.linspace(-150,150,171),np.geomspace(151,extent,200)]
    x,y=np.meshgrid(ax,ax);x+=RNG.uniform(-.65,.65,x.shape);y+=RNG.uniform(-.65,.65,y.shape);v=np.stack([x,y,ground(x,y,region,w,d,base)],-1);ids=np.arange(x.size).reshape(x.shape); f=np.concatenate([np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,1:]],-1).reshape(-1,3),np.stack([ids[:-1,:-1],ids[1:,1:],ids[1:,:-1]],-1).reshape(-1,3)])
    grass=material('Heath and pasture',[(.22,.30,.13),(.47,.52,.29)],grain=.047,bump=.05);obj=batch('Foothills',v.reshape(-1,3),f,grass,smooth=True)
    if region==0:
        # Steep faces bordering the ravine expose bedrock, not grass. Blend
        # slopes from measured geometry with rock grain at metre and cm scale.
        # Reproject the valley orthophoto in metres. Never project the castle
        # image onto our mesh: the inner 110 m use only procedural materials.
        g,(x0,y0,x1,y1)=valley();nt=grass.node_tree;geo=nt.nodes.new('ShaderNodeNewGeometry');coords=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(geo.outputs['Position'],coords.inputs[0]);combine=nt.nodes.new('ShaderNodeCombineXYZ')
        for j in range(2):
            co=np.array(utm(0.,0.));ux=np.array(utm(1.,0.))-co;uy=np.array(utm(0.,1.))-co
            den=(x1-x0,y1-y0)[j];node=nt.nodes.new('ShaderNodeVectorMath');node.operation='DOT_PRODUCT';node.inputs[1].default_value=(ux[j]/den,uy[j]/den,0);nt.links.new(geo.outputs['Position'],node.inputs[0]);add=nt.nodes.new('ShaderNodeMath');add.operation='ADD';add.inputs[1].default_value=(co[j]-(x0,y0)[j])/den;nt.links.new(node.outputs['Value'],add.inputs[0]);nt.links.new(add.outputs[0],combine.inputs[j])
        tex=nt.nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(ROOT/'public/castle-survey/schwangau-valley.jpg'));tex.extension='EXTEND';nt.links.new(combine.outputs[0],tex.inputs[0]);length=nt.nodes.new('ShaderNodeVectorMath');length.operation='LENGTH';nt.links.new(geo.outputs['Position'],length.inputs[0]);fade=nt.nodes.new('ShaderNodeMapRange');fade.inputs['From Min'].default_value=115;fade.inputs['From Max'].default_value=190;nt.links.new(length.outputs['Value'],fade.inputs['Value']);mix=nt.nodes.new('ShaderNodeMixRGB');nt.links.new(fade.outputs[0],mix.inputs[0]);pr=nt.nodes.get('Principled BSDF');nt.links.new(pr.inputs['Base Color'].links[0].from_socket,mix.inputs[1]);nt.links.new(tex.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],pr.inputs['Base Color']);normal=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(geo.outputs['Normal'],normal.inputs[0]);r=nt.nodes.new('ShaderNodeValToRGB');r.color_ramp.elements[0].position=.36;r.color_ramp.elements[0].color=(1,1,1,1);r.color_ramp.elements[1].position=.83;r.color_ramp.elements[1].color=(0,0,0,1);nt.links.new(normal.outputs['Z'],r.inputs[0]);prox=nt.nodes.new('ShaderNodeMath');prox.operation='SUBTRACT';prox.inputs[0].default_value=1;nt.links.new(fade.outputs[0],prox.inputs[1]);prod=nt.nodes.new('ShaderNodeMath');prod.operation='MULTIPLY';nt.links.new(prox.outputs[0],prod.inputs[0]);nt.links.new(r.outputs[0],prod.inputs[1]);mix2=nt.nodes.new('ShaderNodeMixRGB');nt.links.new(prod.outputs[0],mix2.inputs[0]);nt.links.new(mix.outputs[0],mix2.inputs[1]);noise=nt.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=1.8;noise.inputs['Detail'].default_value=5;nt.links.new(geo.outputs['Position'],noise.inputs[0]);rockr=nt.nodes.new('ShaderNodeValToRGB');rockr.color_ramp.elements[0].color=(.060,.064,.055,1);rockr.color_ramp.elements[1].color=(.29,.26,.216,1);nt.links.new(noise.outputs['Fac'],rockr.inputs[0]);nt.links.new(rockr.outputs[0],mix2.inputs[2]);nt.links.new(mix2.outputs[0],pr.inputs['Base Color']);return
    if region==1:return
    fieldm=[]
    for col in ((.43,.53,.23),(.39,.48,.19),(.47,.52,.27),(.54,.51,.32),(.30,.42,.26)):
        cc=np.array(col);fieldm.append(material('Valley field',[cc*.89,cc*1.13],grain=.025,bump=0));obj.data.materials.append(fieldm[-1])
    xy=v.reshape(-1,3)[f[:,0],:2];dx,dy=xy.T; far=np.hypot(dx,dy)>340; k=(np.floor((dx+.22*dy)/100)*11+np.floor((dy-.09*dx)/66)*7).astype(int)%5
    obj.data.polygons.foreach_set('material_index',np.where(far,k+1,0).astype(np.int32));obj.data.update()


def forest(region,w,d,base):
    # Reusable full trees with clusters of small leaf cards and fine branchlets,
    # rather than flat-sided cones. No per-tree duplication of mesh data.
    branchmat=material('Bark',[(.19,.14,.09),(.34,.29,.20)],grain=14,bump=.025)
    def prototype(k):
        evergreen=k%3==0;coll=bpy.data.collections.new(f'Forest specimen {k:02d}');V=[];F=[];offset=0
        def append(v,f):
            nonlocal offset;V.append(v);F.append(f+offset);offset+=len(v)
        tree_height=RNG.uniform(.88,1.12); crownr=RNG.uniform(.185,.31) if not evergreen else RNG.uniform(.13,.20)
        def stick(a,b,r0,r1,n=6):
            axis=b-a;axis/=np.linalg.norm(axis);u=np.cross(axis,(0,1,0));u/=np.linalg.norm(u);v=np.cross(axis,u);theta=np.arange(n)*math.tau/n
            rad=np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*v;pts=np.vstack([a+rad*r0,b+rad*r1]);i=np.arange(n);j=(i+1)%n
            append(pts,np.vstack([np.stack([i,j,i+n],1),np.stack([j,j+n,i+n],1)]))
        stick(np.array([0.,0.,0.]),np.array([0.,0.,.95])*tree_height,.024,.004,8)
        leaf_centers=[]
        count=88 if evergreen else 56
        for j in range(count):
            z0=.10+.78*j/count;angle=j*2.39996+RNG.uniform(-.25,.25)
            reach=crownr*((1-z0)**.7 if evergreen else np.sin(np.pi*(.05+.88*j/count))**.57)*RNG.uniform(.74,1.16)
            dr=np.array([np.cos(angle),np.sin(angle),0.]);p0=np.array([0.,0.,z0*tree_height]);end=p0+reach*dr+np.array([0,0,(.035 if evergreen else .17)*tree_height]);stick(p0,end,.007,.0015,4)
            pts=RNG.normal(size=(100 if evergreen else 70,3));pts*=([.029,.029,.017] if evergreen else [.042,.042,.045]);t=RNG.uniform(.42,1.12,(len(pts),1));leaf_centers.append(p0+(end-p0)*t+pts)
        batch('Branches',np.vstack(V),np.vstack(F),branchmat,coll);pts=np.vstack(leaf_centers);n=len(pts);angles=RNG.uniform(0,math.tau,n);sz=RNG.uniform(.006,.014,n)*(1. if evergreen else 1.17);dx=sz*np.cos(angles);dy=sz*np.sin(angles);u=np.stack([dx,dy,sz*.24],1);v=np.stack([-dy*.55,dx*.55,sz*RNG.uniform(.36,.84,n)],1)
        quad=np.stack([pts-u,pts+.74*v-.2*u,pts+.84*v+.36*u,pts+u,pts-.72*v+.16*u,pts-.58*v-.38*u,pts+[0,0,.003]],axis=1).reshape(-1,3);indices=np.arange(n)*7;fa=np.vstack([indices[:,None]+[j,(j+1)%6,6] for j in range(6)])
        clr=np.array([.17,.253,.146]) if evergreen else np.array([.26+.027*(k%4),.33+.028*(k%5),.15+.009*(k%4)]);lm=material('Needles' if evergreen else 'Leaves',[clr*.67,clr*1.22],grain=4.1,bump=.012)
        leaves=batch('Foliage',quad,fa,lm,coll);return coll
    trees=[prototype(i) for i in range(11)];n=2400;angle=RNG.uniform(0,math.tau,n);radius=RNG.uniform(.94,4.8,n);x=w*.54*radius*np.cos(angle);y=d*.57*radius*np.sin(angle)
    # Denser trees on the apron immediately below the castle, including the
    # southwest foreground. Leave clear the east road and Eltz north approach.
    n2=850;a=RNG.uniform(0,math.tau,n2);r=RNG.uniform(.98,1.85,n2);x=np.r_[x,w*.55*r*np.cos(a)];y=np.r_[y,d*.58*r*np.sin(a)]
    far=1350;angle=RNG.uniform(0,math.tau,far);rad=RNG.uniform(145,550,far);x=np.r_[x,rad*np.cos(angle)];y=np.r_[y,rad*np.sin(angle)]
    avoid=((np.abs(y)<4)&(x>w*.33)) if region==0 else ((np.abs(x)<3.4)&(y>d*.16));avoid|=(np.abs(x)<w*.49)&(np.abs(y)<d*.44)
    if region==1:
        avoid|=(np.abs(x+8.8)<6.2)&(y>13)&(y<68)
        # Keep detached outworks clear; draw the enclosing wooded Eltzbach
        # hillside in successive belts rather than isolated trees in fields.
        avoid|=(np.abs(x)<20.5)&(y>5)&(y<22)
        x=np.r_[x,RNG.uniform(-190,185,4400)];y=np.r_[y,RNG.uniform(-205,-34,4400)];avoid=np.r_[avoid,np.zeros(4400,dtype=bool)]
    population=[]
    if region==0:
        # Measured crown centres carry the open gate road and the break of
        # slope. The render adds branches, not arbitrary trees in the view cone.
        for px,py,ht in np.load(ROOT/'public/castle-survey/neuschwanstein-canopy.npz')['crowns']:
            population.append((float(px),float(py),float(ht)))
            if py < -23 and px < 30:
                # Coppice and intermediate canopy are hidden beneath measured
                # dominant crowns in a top-down hard-return height raster.
                for j in range(3):
                    dx,dy=RNG.uniform(-6.5,6.5,2); yy=py+dy
                    if yy < -22:population.append((px+dx,yy,ht*RNG.uniform(.4,.74)))
    else:
        for px,py in zip(x[~avoid],y[~avoid]):
            rr=np.hypot(px/(w*.55),py/(d*.57));tall=RNG.uniform(7.2,16.2)*.72*(.68 if rr<1.10 else 1.)
            population.append((px,py,tall))
    garden={}
    if region==2:
        # Lindens in the Burghof and the two stone-curbed ramp gardens.
        for px,py,z,tall in ((-3,0,22.90,9),(2.,2.3,22.90,8),(-9.5,2.5,22.90,7.3),
                             (17.5,-19.8,14.6,7.1)):
            garden[px,py]=z;population.append((px,py,tall))
    for px,py,tall in population:
        ob=bpy.data.objects.new('Woodland',None);bpy.context.scene.collection.objects.link(ob);ob.instance_type='COLLECTION';ob.instance_collection=trees[RNG.integers(len(trees))];ob.empty_display_size=.1;ob.location=(px,py,garden.get((px,py),ground(px,py,region,w,d,base))-.18);ob.scale=(tall,tall,tall);ob.rotation_euler[2]=RNG.uniform(0,math.tau)


def light(world,region):
    world.use_nodes=True;nt=world.node_tree; sky=nt.nodes.new('ShaderNodeTexSky');sky.sky_type='NISHITA';sky.sun_elevation=math.radians(39);sky.sun_rotation=math.radians(225);sky.sun_disc=False;sky.air_density=1.0;sky.dust_density=.78;bg=nt.nodes.get('Background');nt.links.new(sky.outputs['Color'],bg.inputs[0]);bg.inputs[1].default_value=.27
    # Camera-visible sky is exposed for the clear northern horizon; the Nishita
    # sky still supplies illumination and glass reflections.
    path=nt.nodes.new('ShaderNodeLightPath');mix=nt.nodes.new('ShaderNodeMixShader');camera_bg=nt.nodes.new('ShaderNodeBackground');coord=nt.nodes.new('ShaderNodeTexCoord');sep=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(coord.outputs['Generated'],sep.inputs[0]);ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(.31,.52,.85,1);ramp.color_ramp.elements[1].position=.32;ramp.color_ramp.elements[1].color=(.15,.37,.71,1);nt.links.new(sep.outputs['Z'],ramp.inputs[0]);nt.links.new(ramp.outputs[0],camera_bg.inputs[0]);nt.links.new(bg.outputs[0],mix.inputs[1]);nt.links.new(camera_bg.outputs[0],mix.inputs[2]);nt.links.new(path.outputs['Is Camera Ray'],mix.inputs[0]);nt.links.new(mix.outputs[0],nt.nodes.get('World Output').inputs[0])
    sun=bpy.data.lights.new('Southwest afternoon','SUN');sun.energy=3.3;sun.angle=.025;sun.color=(1.,.944,.844);ob=bpy.data.objects.new('Southwest afternoon',sun);bpy.context.scene.collection.objects.link(ob);ob.rotation_euler=Vector(((.92,.22,-.89),(-.88,-.60,-.76),(.94,.41,-.83))[region]).to_track_quat('-Z','Y').to_euler()


def pose(index,view):
    if index==0:
        az,el,dist,focal,cx,cy=fit()[0]; center=np.array([-7.,36.,0.]);angle=az; elev=el; lens=36*focal/960
        if view=='southwest': shift=((480-cx)/960,(cy-365.5)/960)
        elif view=='east':angle,elev,dist,lens=1.50,.16,298,79;center=np.array([1.,31.,0.]);shift=(0,0)
        elif view=='crown':angle,elev,dist,lens=-.3,.18,123,83;center=np.array([-43.,60.,0.]);shift=(0,0)
        elif view=='court':angle,elev,dist,lens=1.10,.45,180,52;center=np.array([-2.,34.,0.]);shift=(0,0)
        elif view=='west':angle,elev,dist,lens=-.98,.15,220,59;center=np.array([-27.,36.,0.]);shift=(0,0)
        else:raise ValueError(view)
    else:
        center=np.array([0.,22.,0.]);angle,elev,dist,lens=(-.46,.17,141,63) if index==1 else (.61,.065,350,143);shift=(0,0)
        if view=='court':angle+=1.32;elev=.62;dist*=1.06
        elif view=='crown':center[1]+=12;dist*=.68
        elif view=='west':angle-=1.28
        elif view=='east':angle+=.84
        elif view!='southwest':raise ValueError(view)
        # The principal facade of Eltz faces north (negative BlockN Z).
        if index==1:angle+=math.pi
    ray=np.array([np.sin(angle)*np.cos(elev),np.sin(elev),np.cos(angle)*np.cos(elev)]); eye=center+dist*ray
    convert=lambda a:Vector((a[0],-a[2],a[1]));return convert(eye),convert(center),lens,shift


def deliver(sc,target):
    sc.render.filepath=str(target.with_suffix('.part.png'));bpy.ops.render.render(write_still=True);Path(sc.render.filepath).replace(target);print('SAVED',target,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--castle',choices=SLUGS,default=SLUGS[0]);ap.add_argument('--views',nargs='+',default=['southwest']);ap.add_argument('--width',type=int,default=1280);ap.add_argument('--height',type=int,help='Frame height; default matches the surveyed photograph');ap.add_argument('--samples',type=int,default=32);ap.add_argument('--limit',type=int,default=0,help='Cycles time limit per image, seconds');ap.add_argument('--frames',type=int,default=0,help='Also render a slow camera move, saving numbered frames');ap.add_argument('--out',type=Path,default=OUT/'quality-session'/'proofs');ap.add_argument('--cpu',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    assert json.loads((OUT/(args.castle+'.quality.json')).read_text())['status']=='pass';doc=json.loads((OUT/(args.castle+'.architecture.json')).read_text());idx=SLUGS.index(args.castle);bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;sc.render.engine='CYCLES';sc.render.threads_mode='FIXED';sc.render.threads=6
    if not args.cpu:
        pref=bpy.context.preferences.addons['cycles'].preferences;pref.compute_device_type='OPTIX';pref.refresh_devices();device=False
        for d in pref.devices:d.use=d.type=='OPTIX';device|=d.use
        if device:sc.cycles.device='GPU'
    sc.cycles.samples=args.samples;sc.cycles.time_limit=args.limit;sc.cycles.use_adaptive_sampling=True;sc.cycles.adaptive_threshold=max(.006,min(.10,.55/math.sqrt(args.samples)));sc.cycles.max_bounces=5;sc.cycles.transparent_max_bounces=2;sc.cycles.use_denoising=True;sc.cycles.seed=34;sc.render.use_persistent_data=True
    sc.render.resolution_x=args.width;sc.render.resolution_y=(args.height or round(args.width*731/960));sc.render.resolution_percentage=100;sc.render.image_settings.file_format='PNG';sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.world=bpy.data.worlds.new('Alpine daylight');light(sc.world,idx)
    build_castle(doc);dims=((144,54),(44,36),(68,50))[idx];base=doc['metadata']['germancastles_rules']['summit'];terrain(idx,*dims,base);forest(idx,*dims,base);cam=bpy.data.cameras.new('Plate camera');cam.clip_end=15500;ob=bpy.data.objects.new('Plate camera',cam);sc.collection.objects.link(ob);sc.camera=ob
    for view in args.views:
        eye,center,lens,shift=pose(idx,view);ob.location=eye;ob.rotation_euler=(center-eye).to_track_quat('-Z','Y').to_euler();cam.lens=lens;cam.shift_x,cam.shift_y=shift
        # Preserve breathing room at the finials in the wider film aperture;
        # the surveyed 960×731 comparison retains its own calibrated lens.
        if args.height and args.width / args.height > 1.4:
            cam.lens*=.88
            cam.shift_y-=.034
        target=args.out/f'{args.castle}-{view}.png';deliver(sc,target)
        if args.frames:
            from mathutils import Matrix
            folder=args.out/(args.castle+'-'+view);folder.mkdir(exist_ok=True)
            for i in range(args.frames):
                u=i/max(1,args.frames-1);t=u*u*(3-2*u);rad=eye-center
                moved=center+Matrix.Rotation(math.radians((t-.5)*(22 if idx==0 else 27)),3,'Z')@rad*(1.025-.05*t)
                ob.location=moved;ob.rotation_euler=(center-moved).to_track_quat('-Z','Y').to_euler();deliver(sc,folder/f'{i:04d}.png')


if __name__=='__main__':main()
