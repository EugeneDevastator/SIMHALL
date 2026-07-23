import pyray as rl
import math

SCREEN_W = 1920
SCREEN_H = 1080
FONT_SIZE = 32

def v3(x,y,z): return rl.Vector3(x,y,z)
def v2(x,y):   return rl.Vector2(x,y)
def sub3(a,b): return v3(a.x-b.x, a.y-b.y, a.z-b.z)
def add3(a,b): return v3(a.x+b.x, a.y+b.y, a.z+b.z)
def scale3(a,s): return v3(a.x*s, a.y*s, a.z*s)
def dot3(a,b): return a.x*b.x+a.y*b.y+a.z*b.z
def cross3(a,b): return v3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x)
def lensq3(a): return a.x*a.x+a.y*a.y+a.z*a.z
def norm3(a):
    l=math.sqrt(lensq3(a))
    return v3(a.x/l,a.y/l,a.z/l) if l>1e-9 else v3(0,0,0)

# ── plane ──────────────────────────────────────────────────────────────────────
def plane_of(v0,v1,v2):
    n=norm3(cross3(sub3(v1,v0),sub3(v2,v0)))
    return n, -dot3(n,v0)

def ray_plane_t(o,d,n,pd):
    den=dot3(n,d)
    if abs(den)<1e-9: return None
    t=-(dot3(n,o)+pd)/den
    return t if t>1e-5 else None

# ── project occluder vertex through source S onto plane (n,pd) ─────────────────
def project_through(S, V, n, pd):
    d=sub3(V,S)
    t=ray_plane_t(S,d,n,pd)
    if t is None: return None
    return add3(S,scale3(d,t))

# ── Sutherland-Hodgman clip polygon by half-plane (inside = dot(n2d,p)>=0) ────
def clip_poly_by_edge(poly, a, b):
    # edge a->b, keep left side
    def inside(p):
        ex,ey = b[0]-a[0], b[1]-a[1]
        return (-ey)*(p[0]-a[0]) + ex*(p[1]-a[1]) >= -1e-7
    def intersect(p1,p2):
        dx,dy = p2[0]-p1[0], p2[1]-p1[1]
        ex,ey = b[0]-a[0], b[1]-a[1]
        denom = (-ey)*dx + ex*dy
        if abs(denom)<1e-12: return p1
        t=((-ey)*(p1[0]-a[0])+ex*(p1[1]-a[1]))/denom
        return (p1[0]+t*dx, p1[1]+t*dy)
    if not poly: return []
    out=[]
    for i in range(len(poly)):
        cur,prv = poly[i], poly[i-1]
        if inside(cur):
            if not inside(prv): out.append(intersect(prv,cur))
            out.append(cur)
        elif inside(prv):
            out.append(intersect(prv,cur))
    return out

def sutherland_hodgman(subject, clip):
    # clip: list of (x,y) forming convex polygon
    poly=list(subject)
    n=len(clip)
    for i in range(n):
        if not poly: return []
        poly=clip_poly_by_edge(poly, clip[i], clip[(i+1)%n])
    return poly

# ── project 3d point onto local 2d basis of triangle ──────────────────────────
def make_basis(v0,v1,v2):
    ox,oy,oz = v0.x,v0.y,v0.z
    ux=norm3(sub3(v1,v0))
    n=norm3(cross3(sub3(v1,v0),sub3(v2,v0)))
    uy=cross3(n,ux)
    return (ox,oy,oz),(ux.x,ux.y,ux.z),(uy.x,uy.y,uy.z)

def to2d(p, orig, ux, uy):
    dx,dy,dz = p.x-orig[0], p.y-orig[1], p.z-orig[2]
    return (dx*ux[0]+dy*ux[1]+dz*ux[2], dx*uy[0]+dy*uy[1]+dz*uy[2])

def to3d(p2, orig, ux, uy):
    return v3(orig[0]+p2[0]*ux[0]+p2[1]*uy[0],
              orig[1]+p2[0]*ux[1]+p2[1]*uy[1],
              orig[2]+p2[0]*ux[2]+p2[1]*uy[2])

# ── fan-triangulate a polygon ──────────────────────────────────────────────────
def fan_tris(poly):
    if len(poly)<3: return []
    tris=[]
    for i in range(1,len(poly)-1):
        tris.append((poly[0],poly[i],poly[i+1]))
    return tris

# ── main ───────────────────────────────────────────────────────────────────────
def make_scene():
    tris=[]
    # receiver: big floor quad (2 tris)
    tris.append((v3(-4,-1,-4), v3( 4,-1,-4), v3( 4,-1, 4)))
    tris.append((v3(-4,-1,-4), v3( 4,-1, 4), v3(-4,-1, 4)))
    # occluders
    tris.append((v3(-1, 0,-1), v3( 1, 0,-1), v3( 0, 2, 0)))
    tris.append((v3(-0.5,-1, 1), v3( 1.5,-1, 0.5), v3( 0.5, 1.5, 0.5)))
    return tris

def compute_shadow_clips(source, tris):
    # returns list of (lit_tris_3d, shadow_tris_3d, base_tri)
    results=[]
    for i,(v0,v1,v2) in enumerate(tris):
        n,pd = plane_of(v0,v1,v2)
        # skip if source is behind this plane (no lit side)
        if dot3(n,source)+pd < 1e-4:
            results.append(([],[],  (v0,v1,v2)))
            continue

        orig,ux,uy = make_basis(v0,v1,v2)
        base2d = [to2d(v0,orig,ux,uy), to2d(v1,orig,ux,uy), to2d(v2,orig,ux,uy)]

        shadow_union = []  # list of 2d polygons that are shadowed

        for j,(u0,u1,u2) in enumerate(tris):
            if i==j: continue
            # project occluder verts through source onto plane of receiver
            p0=project_through(source,u0,n,pd)
            p1=project_through(source,u1,n,pd)
            p2=project_through(source,u2,n,pd)
            if p0 is None or p1 is None or p2 is None: continue

            # check occluder is actually between source and receiver
            # (t of occluder centroid < t of receiver centroid)
            cen_occ = v3((u0.x+u1.x+u2.x)/3,(u0.y+u1.y+u2.y)/3,(u0.z+u1.z+u2.z)/3)
            cen_rec = v3((v0.x+v1.x+v2.x)/3,(v0.y+v1.y+v2.y)/3,(v0.z+v1.z+v2.z)/3)
            d_occ = sub3(cen_occ,source)
            d_rec = sub3(cen_rec,source)
            if lensq3(d_occ) >= lensq3(d_rec): continue

            proj2d=[to2d(p0,orig,ux,uy), to2d(p1,orig,ux,uy), to2d(p2,orig,ux,uy)]
            clipped=sutherland_hodgman(base2d, proj2d)
            if len(clipped)>=3:
                shadow_union.append(clipped)

        # lit region = base minus all shadow polys
        # simple approach: collect shadow tris and lit = base minus shadow
        # for rendering: draw base as lit, then overdraw shadow polys
        lit_tris=[]
        shadow_tris=[]
        for sp in shadow_union:
            for tri in fan_tris(sp):
                t3=[to3d(p,orig,ux,uy) for p in tri]
                shadow_tris.append(t3)
        # lit = full triangle (we'll draw shadow on top)
        lit_tris.append([v0,v1,v2])
        results.append((lit_tris, shadow_tris, (v0,v1,v2)))
    return results

def main():
    rl.init_window(SCREEN_W,SCREEN_H,b"Triangle Shadow Clipping")
    rl.set_target_fps(60)
    rl.disable_cursor()

    cam=rl.Camera3D(v3(0,5,9),v3(0,0,0),v3(0,1,0),60.0,rl.CAMERA_PERSPECTIVE)
    source=v3(0,4,0)
    tris=make_scene()
    clips=compute_shadow_clips(source,tris)

    yaw,pitch=0.0,0.2
    speed,sens=6.0,0.002

    while not rl.window_should_close():
        dt=rl.get_frame_time()
        md=rl.get_mouse_delta()
        yaw  +=md.x*sens
        pitch =max(-1.4,min(1.4,pitch-md.y*sens))
        fwd  =v3(math.cos(pitch)*math.sin(yaw),math.sin(pitch),math.cos(pitch)*math.cos(yaw))
        right=v3(math.cos(yaw),0,-math.sin(yaw))
        mv=v3(0,0,0)
        if rl.is_key_down(rl.KEY_W): mv=add3(mv,fwd)
        if rl.is_key_down(rl.KEY_S): mv=add3(mv,v3(-fwd.x,-fwd.y,-fwd.z))
        if rl.is_key_down(rl.KEY_A): mv=add3(mv,right)
        if rl.is_key_down(rl.KEY_D): mv=add3(mv,v3(-right.x,-right.y,-right.z))
        if lensq3(mv)>1e-9:
            cam.position=add3(cam.position,scale3(norm3(mv),speed*dt))
        cam.target=add3(cam.position,fwd)

        # move source with arrow keys
        if rl.is_key_down(rl.KEY_UP):    source=add3(source,v3(0,0,-2*dt))
        if rl.is_key_down(rl.KEY_DOWN):  source=add3(source,v3(0,0, 2*dt))
        if rl.is_key_down(rl.KEY_LEFT):  source=add3(source,v3(-2*dt,0,0))
        if rl.is_key_down(rl.KEY_RIGHT): source=add3(source,v3( 2*dt,0,0))
        if rl.is_key_down(rl.KEY_E):     source=add3(source,v3(0, 2*dt,0))
        if rl.is_key_down(rl.KEY_Q):     source=add3(source,v3(0,-2*dt,0))

        clips=compute_shadow_clips(source,tris)

        rl.begin_drawing()
        rl.clear_background(rl.Color(20,20,28,255))
        rl.begin_mode_3d(cam)

        for (lit,shadow,base) in clips:
            # lit (yellow-white)
            for tri in lit:
                rl.draw_triangle_3d(tri[0],tri[1],tri[2], rl.Color(220,200,120,200))
                rl.draw_triangle_3d(tri[2],tri[1],tri[0], rl.Color(220,200,120,200))
            # shadow overdraw (dark blue)
            for tri in shadow:
                rl.draw_triangle_3d(tri[0],tri[1],tri[2], rl.Color(30,40,90,230))
                rl.draw_triangle_3d(tri[2],tri[1],tri[0], rl.Color(30,40,90,230))
            # wireframe
            v0,v1,v2=base
            rl.draw_line_3d(v0,v1,rl.Color(180,180,180,255))
            rl.draw_line_3d(v1,v2,rl.Color(180,180,180,255))
            rl.draw_line_3d(v2,v0,rl.Color(180,180,180,255))

        # source
        rl.draw_sphere(source,0.15,rl.Color(255,255,80,255))
        # rays from source to each tri centroid
        for (v0,v1,v2) in tris:
            c=v3((v0.x+v1.x+v2.x)/3,(v0.y+v1.y+v2.y)/3,(v0.z+v1.z+v2.z)/3)
            rl.draw_line_3d(source,c,rl.Color(255,255,80,60))

        rl.end_mode_3d()
        rl.draw_text(b"WASD+Mouse: fly  Arrows/Q/E: move light source",20,20,FONT_SIZE,rl.Color(200,200,200,255))
        rl.draw_text(b"yellow=lit  blue=shadow  (clipped per triangle)",20,60,FONT_SIZE-6,rl.Color(140,140,140,255))
        rl.end_drawing()

    rl.enable_cursor()
    rl.close_window()

main()
