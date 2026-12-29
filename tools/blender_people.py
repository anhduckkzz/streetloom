"""Run from the repo with blender -b --factory-startup -P tools/blender_people.py.
Rebuild the CC0 MakeHuman cast from the release pack without source downloads.
Keep original meshlet topology for cloth and skin. Bake additional Blender meshes
and in-between poses offline so the GPU still renders ordinary rigid instances.
"""
import struct
from pathlib import Path
import bpy, bmesh
import numpy as np

src = Path("assets/city.lsp")
dst = Path("assets/city_hd.lsp")
with src.open("rb") as f:
    assert f.read(8) == b"LSPK\x01\0\0\0"
    f.seek(16)
    sec = [struct.unpack("<QQ", f.read(16)) for _ in range(8)]
    f.seek(0)
    data = f.read(sec[7][0])
def section(i):
    a, n = sec[i]
    return data[a:a+n]

vt = np.dtype([("p","<u2",3),("n","i1",2),("uv","<u2",2),("pad","<u4")])
mt = np.dtype([("sphere","<f4",4),("cone","<f4",4),("uv","<f4",4),
               ("v","<u4"),("t","<u4"),("counts","<u4"),("mat","<u4")])
original = section(0)
meshes = bytearray(original)
clusters = np.frombuffer(section(1), mt)
vertices = np.frombuffer(section(2), vt)
triangles = section(3)
mats = bytearray(section(4))
def material(rgb, rough=.72):
    mats.extend(struct.pack("<8f8I", *rgb, 0, rough, 0, 1, 1,
                            0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 12, 32, 0, 0))
    return len(mats)//64 - 1
iris = material((.028,.018,.014),.36)
sole = material((.31,.29,.26))
leather = material((.034,.033,.037),.52)
denim = material((.033,.05,.081))
knit = material((.087,.098,.115))
brass = material((.22,.17,.095),.38)

def loft(rings, sides=10):
    """Smooth elliptical cross sections, triangulated and normalised in Blender."""
    bm = bmesh.new()
    rows = []
    for x,y,z,rx,ry in rings:
        rows.append([bm.verts.new((x+rx*np.cos(a),y+ry*np.sin(a),z))
                     for a in np.arange(sides)*2*np.pi/sides])
    for a,b in zip(rows,rows[1:]):
        for j in range(sides):
            bm.faces.new((a[j-1],a[j],b[j],b[j-1]))
    bm.faces.new(rows[0][::-1])
    bm.faces.new(rows[-1])
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.normal_update()
    bm.verts.index_update()
    p = np.array([v.co[:] for v in bm.verts])
    n = np.array([v.normal[:] for v in bm.verts])
    t = np.array([[v.index for v in f.verts] for f in bm.faces],'<u4')
    bm.free()
    assert len(p)<=64 and len(t)<=124
    return p,n,t

def oval():
    return loft([(0,0,np.sin(a),np.cos(a),np.cos(a)) for a in np.linspace(-1.49,1.49,6)])
ball = oval()
shoe = loft([(0,0,.018,.50,.49),(.01,0,.048,.5,.5),(.02,0,.076,.45,.46),
             (-.12,0,.106,.29,.41),(-.21,0,.15,.19,.35),(-.21,0,.16,.17,.32)])
rubber = loft([(0,0,0,.48,.46),(0,0,.008,.505,.5),(0,0,.027,.51,.51),(0,0,.032,.49,.48)])
def oct8(n):
    n = n / np.maximum(abs(n).sum(1,keepdims=True),1e-8)
    q = n[:,:2].copy()
    neg = n[:,2]<0
    q[neg] = (1-abs(q[neg,::-1]))*np.where(q[neg]>=0,1,-1)
    return np.rint(q*127).astype('i1')

def extra(template, center, scale, mat, angle=0):
    pos,norm,t = template
    c,s = np.cos(angle),np.sin(angle)
    r = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    p = (pos*scale)@r.T+center
    v = np.zeros(len(p),vt)
    v['n'] = oct8((norm/scale)@r.T)
    m = np.zeros(1,mt)
    m['counts'] = len(p)+256*len(t)
    m['mat'] = mat
    m['uv'][0,2:] = 1
    return m,v,p,(t[:,0]+256*t[:,1]+65536*t[:,2]).tobytes()

def source(i,k):
    o = meshes.index(f"ped_{i}_{k}\0".encode())
    lo,ext = np.array(struct.unpack_from("<8f",original,o+48)).reshape(2,4)[:,:3]
    levels = []
    for level in range(4):
        a,n,err,_ = struct.unpack_from("<IIfI",original,o+80+level*16)
        m = clusters[a:a+n]
        groups = []
        for g in np.split(m, np.flatnonzero(np.diff(m['mat']))+1):
            v0,t0 = int(g[0]['v']),int(g[0]['t'])
            v = vertices[v0:v0+int((g['counts']&255).sum())]
            p = lo+v['p']*ext/65535
            t = triangles[t0*4:(t0+int((g['counts']>>8).sum()))*4]
            groups.append((g.copy(),v.copy(),p,t))
        levels.append((err,groups))
    return o,levels

def smooth(t):
    t = np.clip(t,0,1)
    return t*t*(3-2*t)

def dress(i,k,mid):
    o,levels = source(i,k)
    def key(g): return int(g[0][0]["mat"])
    ids = list(dict.fromkeys(map(key,levels[0][1])))
    skin,feet,hair,pants,shirt,eyes = [np.vstack([g[2] for g in levels[0][1] if key(g)==mat]) for mat in ids]
    standing = k==8
    phase = (k+.5*mid)/8
    eye = (eyes.min(0)+eyes.max(0))/2
    size = hair[:,2].max()/1.75
    head = (hair[:,2].max()-eye[2])/.125
    waist = pants[:,2].max()
    # Keep the support foot stationary for the first half of each stride.
    anchors = {}
    items = []
    sway = (.012 if standing else .022*np.sin(2*np.pi*phase))*size
    for side in (-1,1):
        fp = feet[feet[:,1]*side>0]
        ankle = (fp.min(0)+fp.max(0))/2
        f = (phase + (.5 if side<0 else 0))%1
        if standing:
            x,z,angle = .042*side,0,0
        else:
            x = np.interp(f,np.arange(9)/8,[.42,.239,.058,-.124,-.305,-.395,-.18,.216,.42])
            z = np.interp(f,np.arange(9)/8,[0,0,0,0,0,.033,.1,.069,0])
            angle = np.interp(f,np.arange(9)/8,[-.12,0,0,.025,.27,.65,.43,-.05,-.12])
        target = np.array([x,side*(.124 if standing else .089)*size,z+abs(np.sin(angle))*.142*size])
        anchors[side] = (ankle,target)
        dims = [.282*size,.122*size,size]
        items.extend([extra(shoe,target,dims,leather,angle),extra(rubber,target,dims,sole,angle)])
        for j in range(3):
            a = (-.02+j*.025)*size
            items.append(extra(ball,target+[a+.095*size*np.sin(angle),0,(.105-j*.008)*size-a*np.sin(angle)],
                               np.array([.006,.043,.005])*size,knit,angle))
    # Body weight transfer and a small shoulder counter-rotation.
    def deform(p,part):
        x,y,z = p.T
        leg = smooth((waist*.87-z)/(.66*size))
        if part==0:
            leg *= 1-smooth((z/size-.58)/.12)
        if part in (0,3):
            for side,(ankle,target) in anchors.items():
                weight = leg*(side*y>0)
                x += weight*(target[0]-ankle[0] + .012*size)
                y += weight*(target[1]-ankle[1])*(.83+.17*smooth((.45*size-z)/.23))
                z += weight*(target[2]+.088*size-ankle[2])
        if part in (0,4):
            arm = smooth((z/size-.58)/.12)*smooth((abs(y)/size-.18)/.072)*smooth((1.48-z/size)/.5)
            x -= arm*(.125 if standing else .062)*size
            y *= 1-.11*arm
            if mid:
                x += arm*np.sign(y)*.095*np.sin(phase*2*np.pi)
        if part==4:
            hem = smooth((waist+.05*size-z)/(.06*size))*smooth((.244*size-abs(y))/.05)
            z += hem*(waist-.046*size-z)
            x += hem*(x-.025)*.118
            y *= 1+.103*hem
        if part==3:
            z[:] = np.minimum(z,waist-.025*size)
        y += sway*smooth(z/(.83*size))
        x += (.008 if standing else .025*np.cos(phase*2*np.pi))*y*smooth((z/size-1.)/.36)
        if part==0:
            # Compact the spread fingers toward the palm, without moving the wrist.
            for side in (-1,1):
                hand = (z>.66*size)&(z<1.04*size)&(side*y>.14*size)
                if hand.any():
                    reach = smooth((z[hand].min()+.135*size-z[hand])/(.128*size))
                    x[hand] += .39*reach*(np.median(x[hand])-x[hand])
                    y[hand] += .27*reach*(np.median(y[hand])-y[hand])
    eye[1] += sway
    # Brows, dark irises, a shaped crown and side locks cover the scalloped scalp edge.
    hairmat = int(levels[0][1][2][0][0]['mat'])
    r = np.ptp(eyes[:,1])/2-.014*head
    for side in (-1,1):
        items.append(extra(ball,eye+[.013*head,side*r,0],np.array([.0045,.006,.006])*head,iris))
        items.append(extra(ball,eye+[.008*head,side*r,.016*head],np.array([.009,.022,.0038])*head,iris))
        items.append(extra(ball,eye+np.array([-.09,side*.078,.029])*head,
                           np.array([.068,.019,.067])*head,hairmat))
    items.append(extra(ball,eye+np.array([-.093,0,.089])*head,
                       np.array([.121,.098,.058])*head,hairmat))
    if i in (1,3,5):
        for side in (-1,1):
            items.append(extra(ball,eye+np.array([-.137,side*.069,-.05])*head,
                               np.array([.071,.041,.155])*head,hairmat))
    if i in (0,4,6,7):
        # Slim metal temples, bridge and rims.
        for side in (-1,1):
            for a in np.arange(12)*np.pi/6:
                c = np.array([.022,side*.033+.026*np.cos(a),.017*np.sin(a)])*head
                items.append(extra(ball,eye+c,np.array([.002,.008*abs(np.sin(a))+.002,.005*abs(np.cos(a))+.002])*head,leather))
            items.append(extra(ball,eye+np.array([-.026,side*.063,.005])*head,np.array([.05,.002,.002])*head,leather))
        items.append(extra(ball,eye+np.array([.022,0,.004])*head,np.array([.002,.012,.002])*head,brass))
    # Fit a sock between the animated ankle and the shoe collar.
    cuff = levels[0][1][0][2] if i in (3,7) else pants
    cuff = cuff.copy()
    deform(cuff,0 if i in (3,7) else 3)
    for side,(ankle,target) in anchors.items():
        leg = cuff[cuff[:,1]*side>0]
        bottom = leg[leg[:,2]<leg[:,2].min()+.046*size].mean(0)
        start = target+np.array([-.053,0,.09])*size
        finish = bottom+np.array([0,0,.028])*size
        rings = [(*((1-u)*start+u*finish),.037*size,.033*size) for u in (0.,.5,1.)]
        if finish[2]>start[2]:
            items.append(extra(loft(rings),[0,0,0],[1,1,1],knit))
    for level,(err,groups) in enumerate(levels):
        out = []
        for g in groups:
            part = ids.index(key(g))
            m,v,p,t = g
            if part==1: continue
            deform(p,part)
            if part==3 and i in (3,7):
                hem = .37*size + .022*np.sin(phase*2*np.pi)*p[:,1]
                p[:,2] = np.maximum(p[:,2],hem)
            if part==0 and i not in (3,7):
                # Remove covered shins below the trouser cuffs, keeping hands and face.
                vv = np.cumsum(m['counts']&255)-(m['counts']&255)
                tid = np.repeat(vv,m['counts']>>8).astype(int)
                tri = np.frombuffer(t,'u1').reshape(-1,4)
                keep = p[tid+tri[:,0],2]>.624*size
                counts = np.add.reduceat(keep.astype(int),(np.cumsum(m['counts']>>8)-(m['counts']>>8)).astype(int))
                active = counts>0
                m['counts'] = (m['counts']&255)+(counts<<8)
                live = np.repeat(active,m['counts']&255)
                g = m[active],v[live],p[live],tri[keep].tobytes()
            if part==5:
                struct.pack_into("<3f",mats,int(m[0]['mat'])*64,.125,.10,.079)
            if part==3 and i in (0,2,4,6): m['mat']=denim
            out.append(g)
        out.extend((m,v,p.copy(),t) for m,v,p,t in (items if level<2 else [items[j] for j in (0,1,5,6)]))
        # Turn the skull, eyes and accessories together around the neck.
        for m,v,p,t in out:
            angle = (.115*np.sin(i*2.4+.4)+.037*np.sin(phase*2*np.pi))*smooth((p[:,2]-eye[2]+.17*head)/(.09*head))
            c,s = np.cos(angle),np.sin(angle)
            x,y = p[:,0]-.04,p[:,1]-sway
            p[:,0],p[:,1] = .04+c*x-s*y,sway+s*x+c*y
        levels[level] = err,out
    return o,levels

# Replace the contiguous cast range, relocating all subsequent geometry.
start = meshes.index(b"ped_0_0\0")
end = meshes.index(b"ped_7_8\0")+176
a = struct.unpack_from('<I',meshes,start+80)[0]
b = struct.unpack_from('<I',meshes,end+80)[0]
v0,t0 = map(int,(clusters[a]['v'],clusters[a]['t']))
v1,t1 = map(int,(clusters[b]['v'],clusters[b]['t']))
mb,vb,tb = bytearray(section(1)[:a*64]),bytearray(section(2)[:v0*16]),bytearray(triangles[:t0*4])
def bake(name,levels):
    p = np.vstack([g[2] for _,groups in levels for g in groups])
    lo,hi = p.min(0),p.max(0)
    ext = hi-lo
    table = bytearray(struct.pack("<32s12f",name.encode(),*((lo+hi)/2),np.linalg.norm(ext)/2,*lo,4,*ext,0))
    for err,groups in levels:
        first,nt = len(mb)//64,len(tb)//4
        for m,v,pos,t in groups:
            m = m.copy()
            counts = m['counts']&255
            offsets = np.cumsum(counts)-counts
            tris = m['counts']>>8
            m['v'] = len(vb)//16+offsets
            m['t'] = len(tb)//4+np.cumsum(tris)-tris
            center = (np.minimum.reduceat(pos,offsets.astype(int))+np.maximum.reduceat(pos,offsets.astype(int)))/2
            m['sphere'][:,:3] = center
            m['sphere'][:,3] = np.maximum.reduceat(np.linalg.norm(pos-np.repeat(center,counts,axis=0),axis=1),offsets.astype(int))+.0001
            m['cone'] = [0,0,0,1]
            v['p'] = np.rint((pos-lo)/ext*65535)
            mb.extend(m.tobytes())
            vb.extend(v.tobytes())
            tb.extend(t)
        table.extend(struct.pack('<IIfI',first,len(mb)//64-first,err,len(tb)//4-nt))
    return table+bytes(32)

for i in range(8):
    for k in range(9):
        o,levels = dress(i,k,False)
        meshes[o:o+176] = bake(f'ped_{i}_{k}',levels)
        if k!=8:
            _,levels = dress(i,k,True)
            meshes.extend(bake(f'half_{i}_{k}',levels))
    print('Baked',i,flush=True)
delta = len(mb)//64-b
for o in range(end,sec[0][1],176):
    for l in range(6):
        at = o+80+l*16
        first,count = struct.unpack_from('<II',meshes,at)
        if count:
            assert first>=b
            struct.pack_into('<I',meshes,at,first+delta)
tail = clusters[b:].copy()
tail['v'] = tail['v']-v1+len(vb)//16
tail['t'] = tail['t']-t1+len(tb)//4
mb.extend(tail.tobytes())
vb.extend(section(2)[v1*16:])
tb.extend(triangles[t1*4:])
tmp = dst.with_suffix('.tmp')
with tmp.open('wb') as out:
    out.write(data[:16]+bytes(128))
    table = []
    for buf in (meshes,mb,vb,tb,mats,section(5),section(6),None):
        out.write(bytes(-out.tell()%256))
        table.append((out.tell(),len(buf) if buf is not None else sec[7][1]))
        if buf is not None: out.write(buf)
    import shutil
    for j in range(4):
        with Path(str(src)+(f'.{j}' if j else '')).open('rb') as f:
            if not j: f.seek(sec[7][0])
            shutil.copyfileobj(f,out,4*1024*1024)
    assert out.tell()==sum(table[-1])
    out.seek(16)
    for entry in table: out.write(struct.pack('<QQ',*entry))
tmp.replace(dst)
print(dst,table)
