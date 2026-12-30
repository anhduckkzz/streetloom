/* The living street of the landing page. Data: a drive exported from the simulator, see assets/street_a.js.
   Bundled to docs/assets/street.js with esbuild and three.js (MIT). */
import { WebGLRenderer, Scene, PerspectiveCamera, OrthographicCamera, BufferGeometry, InstancedBufferGeometry, BufferAttribute, InstancedBufferAttribute, Float32BufferAttribute, Points, Mesh, LineSegments, ShaderMaterial, WebGLRenderTarget, DepthTexture, UnsignedIntType, NearestFilter, LinearFilter, HalfFloatType, Sphere, Vector2, Vector3, Vector4, Matrix3, DynamicDrawUsage, DoubleSide, NoBlending, AdditiveBlending, GLSL3 } from "three";

const NIGHT = [.059, .071, .086];
/* colours of the classes, in the numbers of `semantic` */
const PAL = Array.from({ length: 32 }, () => new Vector3(.5, .54, .6));
[[1, .30, .33, .39], [2, .52, .47, .50], [3, .55, .60, .68], [4, .5, .5, .55], [5, .62, .54, .5], [6, .72, .76, .82], [7, 1, .72, .11], [8, 1, .85, .35], [9, .28, .56, .38], [10, .40, .58, .33], [12, 1, .36, .3], [13, 1, .36, .3], [14, .23, .52, 1], [15, .35, .6, 1], [16, .45, .68, 1], [19, 1, .5, .3], [20, .78, .7, .6], [24, .95, .95, .92]].forEach(([k, r, g, b]) => PAL[k].set(r, g, b));

const WAVE = `
uniform float R,T,TIME;uniform vec2 O;uniform vec3 E;uniform int now,was;uniform float rings;uniform vec3 pal[32];uniform float yaw,open;
float rnd(float n){return fract(sin(n*12.9898)*43758.5453);}
float front(vec2 p){return R-distance(p,O);}
vec3 reach(float d){float k=1.-exp(-d/24.);return k<.45?mix(vec3(1.,.74,.16),vec3(1.,.36,.2),k/.45):mix(vec3(1.,.36,.2),vec3(.2,.46,1.),min(1.,(k-.45)/.4));}
float sweep(vec2 p){float a=fract((atan(p.y-E.y,p.x-E.x)-yaw)/6.28319+TIME*.55);return pow(a,14.);}
`;
const POINT_V = (mover) => `
precision highp float;precision highp int;
in vec3 c;in vec3 a;uniform float PX,most,coarse;${mover ? "uniform vec4 pose[16];" : ""}${WAVE}
out vec4 col;flat out float soft;
void main(){
  vec3 p=position/${mover ? "500." : "200."};float cls=a.x,seen=a.y,cell=a.z/400.;
  ${mover ? "vec4 q=pose[int(a.y)];float cs=cos(q.w),sn=sin(q.w);p=vec3(p.x*cs-p.y*sn,p.x*sn+p.y*cs,p.z)+q.xyz;seen=0.;cell=.064;" : ""}
  float w=front(p.xy),d=distance(p,E),r=rnd(float(gl_VertexID));int m=w>0.?now:was;float size,glow=0.;vec3 k;bool gone=false;
  if(m==0){float age=T-seen;gone=age<0.||seen>254.;k=reach(d)*(.62+.38*r);float s=sweep(p.xy)*smoothstep(55.,20.,d);if(rings>.5){k=mix(k,vec3(.42,.5,.62),.55)*.42;glow=0.;}else{k=k*(.78+1.1*s)+vec3(1.,.9,.7)*exp(-age*.55)*.7;glow=s*.5+exp(-age*.5)*.55;}size=max(.05,cell*.5);soft=1.;${mover ? "gone=d>50.;k=mix(k,vec3(1.),.25)*(rings>.5&&a.y>.5?.6:1.);" : ""}}
  else if(m==1){k=c*1.06;size=cell*1.45;soft=0.;}
  else if(m==2){k=pal[int(cls)]*(.72+.5*dot(c,vec3(.35,.5,.15)))*(.9+.2*r);size=cell*1.4;soft=0.;}
  else{${mover ? "p=(floor(p/.2)+.5)*.2;k=pal[int(cls)]*(.75+.35*rnd(dot(floor(p/.2),vec3(1.,57.,113.))));size=.24;soft=2.;" : "gone=true;k=vec3(0.);size=0.;soft=0.;"}}
  float b=exp(-w*w/(w>0.?5.:.8))*step(.5,R);if(R<150.){p.z+=b*(.25+1.5*r*r);k=mix(k,vec3(1.,.66,.1),b*.6);glow=max(glow,b*.3);${mover ? "" : "if(m==3&&w>0.&&w<5.){gone=false;size=cell*1.4*(1.-w/5.);k=vec3(1.,.72,.11);}"}}
  float fog=smoothstep(34.,${mover ? "75." : "52."},distance(p.xy,E.xy)-max(0.,p.z)*.3);k=mix(k,vec3(${NIGHT}),${mover ? "0." : "fog"});glow*=1.-fog;
  if((cls==9.||cls==10.)&&distance(p,cameraPosition)<open*(.93+.12*r))gone=true;
  vec4 v=viewMatrix*vec4(p,1.);gl_Position=projectionMatrix*v;gl_PointSize=clamp(size*(m==0?1.:coarse)*PX/-v.z,1.,m==0?most*.2:most);col=vec4(k,glow);
  if(gone||fog>.995)gl_Position=vec4(2.,2.,2.,1.);
}`;
/* round for the laser; the other forms are square and need no discard, which lets the depth test skip hidden ones */
const POINT_F = (round) => `precision mediump float;in vec4 col;flat in float soft;out vec4 o;void main(){${round ? "vec2 q=gl_PointCoord-.5;if(soft==1.&&dot(q,q)>.25)discard;" : ""}o=col;}`;
/* the LiDAR's own rings: each point of the turn it has just made, where that laser met something. x: metres, y: how bright it came back, z: azimuth, w: elevation */
const RING_V = `
precision highp float;precision highp int;in vec2 hit;in vec2 way;uniform mat3 stand;uniform vec3 from;uniform float PX;${WAVE}
out vec4 col;flat out float soft;
void main(){
  float r=hit.x*48./4095.;vec3 p=stand*(r*vec3(cos(way.y)*cos(way.x),cos(way.y)*sin(way.x),sin(way.y)))+from;float w=front(p.xy);bool gone=r<.5||(w>0.?now:was)!=0;
  float b=hit.y/15.,h=smoothstep(0.,4.,p.z-from.z+1.9);vec3 k=mix(vec3(1.,.66,.16),mix(vec3(1.,.34,.24),vec3(.3,.56,1.),smoothstep(.25,.8,h)),smoothstep(.02,.22,h))*(.72+.75*b);
  float a=fract((atan(p.y-from.y,p.x-from.x)-yaw)/6.28319+TIME*.55);k*=.86+.5*pow(a,10.);float fog=smoothstep(40.,50.,r);
  vec4 v=viewMatrix*vec4(p,1.);v.z+=.06;gl_Position=projectionMatrix*v;gl_PointSize=clamp(.075*PX/-v.z,1.7,6.);col=vec4(k*(1.-fog),.16+.3*b);soft=1.;if(gone)gl_Position=vec4(2.,2.,2.,1.);
}`;
const CUBE_V = `
precision highp float;precision highp int;in vec4 at;uniform float g;${WAVE}
out vec3 col;out vec2 q;out float glow;
void main(){int f=int(at.w)/32;float k=at.w-float(f*32);vec3 n=f==0?vec3(1.,0.,0.):f==1?vec3(-1.,0.,0.):f==2?vec3(0.,1.,0.):f==3?vec3(0.,-1.,0.):vec3(0.,0.,1.),a=f<2?vec3(0.,1.,0.):vec3(1.,0.,0.),b2=f<4?vec3(0.,0.,1.):vec3(0.,1.,0.);
  vec3 p=(at.xyz+.5)*g;float w=front(p.xy);float r=rnd(dot(at.xyz,vec3(1.,31.,77.)));float s=now==3?smoothstep(0.,5.,w-r*2.):(was==3&&w<=0.?1.:0.);
  float fog=smoothstep(24.,37.,distance(p.xy,E.xy));if(fog>.97||dot(cameraPosition-p-n*.5*g,n)<0.)s=0.;if((k==9.||k==10.)&&distance(p,cameraPosition)<open*(.93+.12*r))s=0.;
  float b=now==3&&R<150.?exp(-w*w/12.)*step(0.,w):0.;p.z+=(1.-s)*(1.5+2.*r);vec3 v=p+(position.x*a+position.y*b2+n*.5)*g*s;q=position.xy*2.;
  float l=.62+.38*max(0.,dot(n,normalize(vec3(-.45,.35,.8))))+.16*n.z;col=mix(pal[int(k)]*l*(.92+.16*r),vec3(1.,.72,.11),b*.6);col=mix(col,vec3(${NIGHT}),fog);glow=b*.35;
  gl_Position=s<.01?vec4(2.,2.,2.,1.):projectionMatrix*viewMatrix*vec4(v,1.);}`;
const CUBE_F = `precision mediump float;in vec3 col;in vec2 q;in float glow;out vec4 o;void main(){float m=max(abs(q.x),abs(q.y)),w=fwidth(m);o=vec4(col*(1.-.34*smoothstep(.86-w,.9+w,m)),glow);}`;
const LINE_V = `precision highp float;precision highp int;in float j;uniform vec4 pose[16];${WAVE}out float s;void main(){vec4 q=pose[int(j)];float cs=cos(q.w),sn=sin(q.w);vec3 p=vec3(position.x*cs-position.y*sn,position.x*sn+position.y*cs,position.z)+q.xyz;float w=front(q.xy);int m=w>0.?now:was;s=(m==2?1.:m==0?.4:0.)*smoothstep(62.,40.,distance(q.xy,E.xy));gl_Position=s<.01?vec4(2.,2.,2.,1.):projectionMatrix*viewMatrix*vec4(p,1.);}`;
const LINE_F = `precision mediump float;in float s;out vec4 o;void main(){o=vec4(vec3(1.,.74,.16)*s,.5*s);}`;
const FULL_V = `out vec2 u;void main(){u=uv;gl_Position=vec4(position.xy,0.,1.);}`;
/* depth between neighbours darkens edges, which gives bare points a shape */
const EDGE_F = `precision highp float;in vec2 u;uniform sampler2D c,z,b;uniform vec2 px;uniform float near,far,dim,strong;out vec4 o;
float L(vec2 q){float d=texture(z,q).r;return d>=1.?20.:log2(near*far/(far-d*(far-near)));}
void main(){vec4 k=texture(c,u);float m=L(u),s=0.;if(m>19.)k.rgb=vec3(.059,.071,.086);else{for(int i=0;i<8;i++){float t=float(i)*.7854;vec2 e=vec2(cos(t),sin(t));s+=max(0.,m-L(u+e*px*1.2))+.5*max(0.,m-L(u+e*px*3.2));}}
  float v=exp(-min(s,2.4)*strong);vec3 x=k.rgb*mix(.16,1.,v)+texture(b,u).rgb;o=vec4(mix(vec3(${NIGHT}),x,dim),1.);}`;
const GLOW_F = `precision mediump float;in vec2 u;uniform sampler2D c;uniform vec2 way;uniform float first;out vec4 o;void main(){vec3 s=vec3(0.);float w=0.;for(int i=-6;i<=6;i++){float g=exp(-float(i*i)/14.);vec4 k=texture(c,u+way*float(i));s+=k.rgb*(first>.5?k.a:1.)*g;w+=g;}o=vec4(s/w,1.);}`;

const bytes = (s) => { const r = atob(s), u = new Uint8Array(r.length); for (let i = 0; i < r.length; i++) u[i] = r.charCodeAt(i); return u; };
/* columns to rows */
const rows = (T, s, n, k) => { const v = new T(bytes(s).buffer), o = new T(n * k); for (let a = 0; a < k; a++) for (let i = 0; i < n; i++) o[i * k + a] = v[a * n + i]; return o; };

export function start(canvas, { still = false, small = false, changed = () => {} } = {}) {
  const D = window.STREET[0], N = D.track.length, J = D.kind.length;
  const gl = new WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: "high-performance", stencil: false });
  gl.autoClear = false; gl.setClearColor(0x000000, 0);
  const scene = new Scene(), cam = new PerspectiveCamera(46, 1, .5, 260); cam.up.set(0, 0, 1);
  const pose = Array.from({ length: 16 }, () => new Vector4(0, 0, -99, 0));
  const U = { R: { value: 999 }, T: { value: 0 }, TIME: { value: 0 }, O: { value: new Vector2() }, E: { value: new Vector3() }, now: { value: 0 }, was: { value: 0 }, pal: { value: PAL }, yaw: { value: 0 }, open: { value: 15 }, PX: { value: 500 }, most: { value: 60 }, coarse: { value: 2.3 }, pose: { value: pose }, g: { value: D.v.g }, rings: { value: 0 }, stand: { value: new Matrix3() }, from: { value: new Vector3() } };
  const make = (v, f, more) => new ShaderMaterial({ glslVersion: GLSL3, vertexShader: v, fragmentShader: f, uniforms: U, blending: NoBlending, ...more });
  const fixed = make(POINT_V(false), POINT_F(true)), square = make(POINT_V(false), POINT_F(false)), moving = make(POINT_V(true), POINT_F(true));
  const add = (o) => { o.frustumCulled = false; scene.add(o); return o; };
  function points(d, mat, arity = 3) {
    const g = new BufferGeometry(); g.setAttribute("position", new BufferAttribute(rows(Int16Array, d.p, d.n, 3), 3)); g.setAttribute("c", new BufferAttribute(rows(Uint8Array, d.c, d.n, 3), 3, true)); g.setAttribute("a", new BufferAttribute(rows(Uint8Array, d.a, d.n, arity), arity)); d.p = d.c = d.a = null; return add(new Points(g, mat));
  }
  /* a part of the street: one object for each tile of 14 m, left out when it is behind the camera or in the dark */
  function street(d) {
    const p = rows(Int16Array, d.p, d.n, 3), c = rows(Uint8Array, d.c, d.n, 3), a = rows(Uint8Array, d.a, d.n, 3); let i = 0; d.p = d.c = d.a = null;
    return d.tiles.map((n) => { const g = new BufferGeometry(), P = p.subarray(3 * i, 3 * (i + n)), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; g.setAttribute("position", new BufferAttribute(P, 3)); g.setAttribute("c", new BufferAttribute(c.subarray(3 * i, 3 * (i + n)), 3, true)); g.setAttribute("a", new BufferAttribute(a.subarray(3 * i, 3 * (i + n)), 3)); i += n;
      for (let k = 0; k < P.length; k++) { const q = k % 3, v = P[k] / 200; if (v < lo[q]) lo[q] = v; if (v > hi[q]) hi[q] = v; }
      const m = lo.map((v, q) => (v + hi[q]) / 2), o = new Points(g, fixed); g.boundingSphere = new Sphere(new Vector3(...m), Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 + 1.5); o.position.set(0, 0, 0); o.matrixAutoUpdate = false; o.renderOrder = 1; scene.add(o); return o; });
  }
  const ground = [street(D)]; points(D.m, moving, 2);
  /* cubes: one square for each side that can be seen, again tile by tile */
  const cubes = (() => {
    const n = D.v.n, at = rows(Int16Array, D.v.p, n, 3), k = bytes(D.v.c), f = bytes(D.v.f), tiles = new Map(), span = 14 / D.v.g, m = make(CUBE_V, CUBE_F, { side: DoubleSide }), quad = new Float32BufferAttribute([-.5, -.5, 0, .5, -.5, 0, -.5, .5, 0, .5, .5, 0], 3);
    for (let i = 0; i < n; i++) { const id = Math.floor(at[3 * i] / span) + "," + Math.floor(at[3 * i + 1] / span); let t = tiles.get(id); if (!t) tiles.set(id, t = []); for (let b = 0; b < 5; b++) if (f[i] >> b & 1) t.push(at[3 * i], at[3 * i + 1], at[3 * i + 2], k[i] + 32 * b); }
    return [...tiles.values()].map((t) => { const g = new InstancedBufferGeometry(); g.setIndex([0, 1, 2, 2, 1, 3]); g.setAttribute("position", quad); g.setAttribute("at", new InstancedBufferAttribute(new Int16Array(t), 4)); g.instanceCount = t.length / 4;
      const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < t.length; i++) { const q = i & 3; if (q < 3) { lo[q] = Math.min(lo[q], t[i] * D.v.g); hi[q] = Math.max(hi[q], t[i] * D.v.g + D.v.g); } }
      g.boundingSphere = new Sphere(new Vector3(...lo.map((v, q) => (v + hi[q]) / 2)), Math.hypot(...lo.map((v, q) => hi[q] - v)) / 2 + 3); const o = new Mesh(g, m); o.matrixAutoUpdate = false; scene.add(o); return o; });
  })();
  { const v = [], j = []; D.size.forEach((s, n) => { if (!n) return; const c = (i) => [((i & 1) - .5) * s[0], ((i >> 1 & 1) - .5) * s[1], (i >> 2) * s[2]]; [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]].forEach((e) => e.forEach((i) => { v.push(...c(i)); j.push(n); })); });
    const g = new BufferGeometry(); g.setAttribute("position", new Float32BufferAttribute(v, 3)); g.setAttribute("j", new Float32BufferAttribute(j, 1)); add(new LineSegments(g, make(LINE_V, LINE_F, { blending: AdditiveBlending, transparent: true, depthWrite: false }))); }
  /* the scan of each moment, once its data has arrived */
  let ring = null, turned = -1;
  function rings() {
    const q = window.STREET_SCAN; if (!q || ring) return; const n = q.beams * q.steps, raw = bytes(q.d), d = new Int16Array(raw.buffer, 0, q.n * n), low = new Uint8Array(raw.buffer, 2 * q.n * n), way = new Float32Array(2 * n), g = new BufferGeometry(); q.d = null;
    for (let b = 0; b < q.beams; b++) for (let i = 0; i < q.steps; i++) { way[2 * (b * q.steps + i)] = q.az[b] + q.turn * i; way[2 * (b * q.steps + i) + 1] = q.el[b]; }
    const hit = new BufferAttribute(new Uint16Array(2 * n), 2); hit.setUsage(DynamicDrawUsage); g.setAttribute("hit", hit); g.setAttribute("way", new BufferAttribute(way, 2)); g.setDrawRange(0, n); ring = { q, n, d, low, hit, o: add(new Points(g, make(RING_V, POINT_F(true)))) }; ring.o.renderOrder = 1e4; turned = -1; U.rings.value = 1; scan(U.T.value);
  }
  function scan(f) {
    if (!ring) return; const k = Math.min(ring.q.n - 1, Math.floor(f)); if (k === turned) return; turned = k; const { q, n, d, low, hit } = ring, a = hit.array;
    for (let i = 0, at = k * n; i < n; i++, at++) { a[2 * i] = (i % q.steps ? a[2 * i - 2] : 0) + d[at]; a[2 * i + 1] = at & 1 ? low[at >> 1] & 15 : low[at >> 1] >> 4; } hit.needsUpdate = true;
    const [slope, bank] = q.tilt[k], e = D.track[k][0], c = Math.cos(e[3]), s = Math.sin(e[3]), l = Math.hypot(1, slope), m = Math.hypot(1, bank), x = [c / l, s / l, slope / l], y = [-s / m, c / m, bank / m], z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]], h = q.mount;
    U.stand.value.set(x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]); U.from.value.set(e[0] + z[0] * h[2], e[1] + z[1] * h[2], e[2] + z[2] * h[2]);
  }
  /* passes over the whole picture */
  const flat = new OrthographicCamera(-1, 1, 1, -1, 0, 1), tri = new BufferGeometry(); tri.setAttribute("position", new Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)); tri.setAttribute("uv", new Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
  const pass = new Mesh(tri), only = new Scene(); pass.frustumCulled = false; only.add(pass);
  const full = new WebGLRenderTarget(4, 4, { minFilter: LinearFilter, magFilter: LinearFilter, type: HalfFloatType, depthTexture: new DepthTexture(4, 4, UnsignedIntType) }); full.depthTexture.minFilter = full.depthTexture.magFilter = NearestFilter;
  const ga = new WebGLRenderTarget(4, 4, { type: HalfFloatType, depthBuffer: false }), gb = ga.clone();
  const glowM = new ShaderMaterial({ glslVersion: GLSL3, vertexShader: FULL_V, fragmentShader: GLOW_F, uniforms: { c: { value: null }, way: { value: new Vector2() }, first: { value: 1 } }, depthTest: false, depthWrite: false });
  const edgeM = new ShaderMaterial({ glslVersion: GLSL3, vertexShader: FULL_V, fragmentShader: EDGE_F, uniforms: { c: { value: full.texture }, z: { value: full.depthTexture }, b: { value: gb.texture }, px: { value: new Vector2() }, near: { value: cam.near }, far: { value: cam.far }, dim: { value: 1 }, strong: { value: 1.1 } }, depthTest: false, depthWrite: false });
  const draw = (m, to) => { pass.material = m; gl.setRenderTarget(to); gl.render(only, flat); };

  let ratio = Math.min(devicePixelRatio || 1, small ? 1.4 : 1.6), W = 0, H = 0, w = 0, h = 0;
  function fit() { const a = canvas.clientWidth, b = canvas.clientHeight; if (!a || !b) return false; const x = Math.round(a * ratio), y = Math.round(b * ratio); if (x === w && y === h) return true; W = a; H = b; w = x; h = y; gl.setPixelRatio(1); gl.setSize(w, h, false); full.setSize(w, h); ga.setSize(w >> 2, h >> 2); gb.setSize(w >> 2, h >> 2); edgeM.uniforms.px.value.set(1 / w, 1 / h).multiplyScalar(Math.max(1, ratio));
    cam.aspect = a / b; if (a > 1000) cam.setViewOffset(a, b, -a * .13, 0, a, b); else cam.setViewOffset(a, b, 0, -b * .13, a, b); cam.updateProjectionMatrix(); U.PX.value = h / 2 / Math.tan(cam.fov * Math.PI / 360); U.most.value = 34 * ratio; return true; }

  /* time runs with the drive; at its end the picture dims and the drive begins again */
  let lean = false, t = still ? 7 : 0, mode = 0, auto = !still, held = null, own = 0, spin = 0, turn = 0, lift = 0, since = 0, on = false, last = 0, slow = 0, count = 0; const aim = new Vector3(), long = (N - 1) * D.dt;
  function place(s) { const f = Math.min(N - 1.001, s / D.dt), i = Math.floor(f), q = f - i; for (let j = 0; j < J; j++) { const a = D.track[i][j], b = D.track[i + 1][j]; pose[j].set(a[0] + (b[0] - a[0]) * q, a[1] + (b[1] - a[1]) * q, a[2] + (b[2] - a[2]) * q, a[3] + (b[3] - a[3]) * q); } U.T.value = f; U.E.value.set(pose[0].x, pose[0].y, pose[0].z + 1.8); U.yaw.value = pose[0].w; scan(f); }
  function choose(m, byHand) { if (byHand) auto = false; if (m === mode && U.R.value > 0 && byHand) return; U.was.value = mode; mode = m; U.now.value = m; U.O.value.set(pose[0].x, pose[0].y); U.R.value = still ? 999 : 0; since = 0; changed(m); if (still) paint(); }
  function paint() {
    if (!fit()) return; const e = U.E.value, a = Math.PI + .3 + .42 * Math.sin(spin * .16) + turn, p = Math.max(.07, Math.min(1.45, .30 + .15 * Math.sin(spin * .11 + 1) + lift)), far = (small ? 27 : 23) + 4 * Math.sin(spin * .13), r = Math.max(9, Math.min(far, 12.5 / Math.max(.01, Math.abs(Math.sin(a + .1)) * Math.cos(p))));   // stays between the houses
    aim.set(e.x + (small ? 1.5 : 3) * Math.cos(U.yaw.value), e.y + (small ? 1.5 : 3) * Math.sin(U.yaw.value), e.z - .8); cam.position.set(aim.x + r * Math.cos(p) * Math.cos(a), aim.y + r * Math.cos(p) * Math.sin(a), aim.z + r * Math.sin(p)); cam.lookAt(aim); U.open.value = r * .9;
    const R = U.R.value; { const any = mode !== 3 || R < 150; const box = mode === 3 || (U.was.value === 3 && R < 150), near = (g, far) => { const b = g.geometry.boundingSphere; g.renderOrder = Math.hypot(b.center.x - cam.position.x, b.center.y - cam.position.y); return Math.hypot(b.center.x - e.x, b.center.y - e.y) - Math.min(b.radius, 11) < far; }, mat = mode === 0 || (U.was.value === 0 && R < 150) ? fixed : square;
      cubes.forEach((g) => { g.visible = box && near(g, 38); }); ground.forEach((part, i) => part.forEach((g) => { g.visible = any && (i < 2 || !lean) && near(g, 53); g.material = mat; })); }
    if (ring) ring.o.visible = mode === 0 || (U.was.value === 0 && R < 150);
    gl.setRenderTarget(full); gl.clear(); gl.render(scene, cam);
    const g = glowM.uniforms; g.c.value = full.texture; g.first.value = 1; g.way.value.set(5 / w, 0); draw(glowM, ga); g.c.value = ga.texture; g.first.value = 0; g.way.value.set(0, 5 / h); draw(glowM, gb);
    edgeM.uniforms.strong.value = mode === 0 ? .25 : mode === 3 ? .5 : .95; edgeM.uniforms.dim.value = still ? 1 : Math.min(1, t / .3, Math.max(0, (long - t) / .25)); draw(edgeM, null);
  }
  /* quality follows the speed: down at once when frames are late, up again when there is time to spare, but not back to what was too much */
  let best = ratio, wait = 20; ratio = Math.min(ratio, Math.max(.8, Math.sqrt(1.9e6 / Math.max(1, canvas.clientWidth * canvas.clientHeight))));
  function pace(dt) {
    if (wait > 0) { wait--; return; } slow += dt; if (++count < 24) return; const each = slow / count; slow = count = 0;
    if (each > .021) { if (ratio > .95) { best = ratio * .92; ratio = Math.max(.9, ratio * .8); } else if (!lean && ground.length > 2) { lean = true; best = 1.1; U.coarse.value = 1.6; } else if (ratio > .6) { best = ratio * .95; ratio *= .85; } wait = 10; }
    else if (each < .0172 && ratio < best) { ratio = Math.min(best, ratio * 1.12); wait = 10; }
  }
  function frame(s) {
    if (!on) return; requestAnimationFrame(frame); const dt = Math.max(0, Math.min(.05, (s - last) / 1000)); last = s;
    t += dt; if (t >= long) t = 0; place(t); U.TIME.value += dt; if (!held) spin += dt * (own > 0 ? 0 : 1); own = Math.max(0, own - dt); if (U.R.value < 999) { U.R.value += dt * (16 + U.R.value * 1.5); if (U.R.value > 170) U.R.value = 999; } since += dt;
    if (auto && since > (mode ? 6.5 : 8)) choose((mode + 1) % 4);
    paint(); pace(dt);
  }
  place(t); paint();
  canvas.addEventListener("pointerdown", (e) => { held = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => { if (!held) return; turn -= (e.clientX - held[0]) * .006; lift = Math.max(-.4, Math.min(1.2, lift + (e.clientY - held[1]) * .005)); held = [e.clientX, e.clientY]; own = 3; if (still) paint(); });
  const free = () => { held = null; }; canvas.addEventListener("pointerup", free); canvas.addEventListener("pointercancel", free);
  canvas.addEventListener("keydown", (e) => { const k = { ArrowLeft: [.12, 0], ArrowRight: [-.12, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08] }[e.key]; if (k) { e.preventDefault(); turn += k[0]; lift = Math.max(-.4, Math.min(1.2, lift + k[1])); own = 3; if (still) paint(); } });
  addEventListener("resize", () => { if (!on) paint(); });
  rings();
  return { rings() { rings(); if (!on) paint(); }, hold() { auto = false; }, choose, more() { const sum = [2.3, 1.6, 1]; while (window.STREET.length > 1) { ground.push(street(window.STREET.pop())); if (!lean) U.coarse.value = sum[Math.min(2, ground.length - 1)]; wait = 20; } if (!on) paint(); }, run(v) { if (still || v === on) return; on = v; if (on) { wait = 12; last = performance.now(); requestAnimationFrame(frame); } }, seek(s, m, r, b) { t = s; place(t); U.O.value.set(pose[0].x, pose[0].y); if (m !== undefined) { U.now.value = mode = m; U.was.value = b === undefined ? m : b; } if (r !== undefined) U.R.value = r; U.TIME.value = s; paint(); }, state: () => ({ t, mode, ratio, lean, gpu: (gl.getContext().getExtension("WEBGL_debug_renderer_info") && gl.getContext().getParameter(37446)) }) };
}
