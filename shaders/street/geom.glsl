#ifndef DENTS
#define DENTS true                                                                          // shade.comp has a version without them
#endif
// Which triangle a pixel sees and its texture coordinates. Shared by shade.comp and need.comp, so both ask for the same texels.
// Everything that leads to a texture gradient is `precise`: at grazing angles the last bits matter, and a compiler that fuses operations
// differently in the two shaders would make one of them read a level the other did not ask for. `precise` stops at function calls, hence the
// copies of xform, vpos and vuv written out here.
struct Hit { bool ok; uvec2 pair; Instance o; Mesh m; Meshlet t; vec3 p[3]; uvec3 idx; vec3 fn; float z; vec3 q; };
Hit fetch(Globals g, View w, uint vis, vec3 ray) {
    Hit h; h.ok = vis != NONE; if (!h.ok) return h;
    uvec2 c = g.clusters.v[vis >> 7]; h.pair = g.inst.v[c.x]; h.o = g.instances.v[h.pair.y]; h.m = g.meshes.v[mesh_of(h.pair.y, g.statics, h.o)]; h.t = g.meshlets.v[c.y]; uint i = g.tris.v[h.t.tris + (vis & 127u)]; h.idx = uvec3(i & 255u, i >> 8 & 255u, i >> 16 & 255u) + h.t.verts; if (h.pair.y >= g.statics && mirrored(h.o)) h.idx = h.idx.xzy;
    precise vec3 off = tile_offset(g, h.o.tile, w.cam_tile.xy) - w.cam.xyz; for (int k = 0; k < 3; k++) { Vertex v = g.vertices.v[h.idx[k]]; precise vec4 a = vec4(h.m.lo.xyz + h.m.ext.xyz * vec3(v.a & 0xffffu, v.a >> 16, v.b & 0xffffu) / 65535.0, 1); if (step_of(h.m) > 0.0) a.xyz = h.m.lo.xyz + vec3(v.a & 0xffffu, v.a >> 16, v.b & 0xffffu) * step_of(h.m); if (turns(h.t) && h.pair.y >= g.statics) a.xyz = turned(h.t, h.o, a.xyz); if (DENTS && h.pair.y >= g.statics) a.xyz = dented(g, h.pair.y, h.t, a.xyz); precise vec3 c1 = vec3(dot(h.o.r0, a), dot(h.o.r1, a), dot(h.o.r2, a)) + off; h.p[k] = c1; }
    precise vec3 fn = cross(h.p[1] - h.p[0], h.p[2] - h.p[0]); precise float dn = dot(fn, ray), z = dot(fn, h.p[0]) / (abs(dn) < 1e-20 ? 1e-20 : dn); precise vec3 q = ray * z; h.fn = fn; h.z = z; h.q = q; return h;
}
vec3 bary(Hit h, vec3 q) { precise float d = dot(h.fn, h.fn); precise vec3 b; b.x = dot(cross(h.p[2] - h.p[1], q - h.p[1]), h.fn) / d; b.y = dot(cross(h.p[0] - h.p[2], q - h.p[2]), h.fn) / d; b.z = 1.0 - b.x - b.y; return b; }
// Point on a static surface -> its 8 m cell. `l` is relative to tile `t`.
uvec4 cell_at(Globals g, uint t, vec3 l) { if (g.side == 0) return uvec4(0); ivec2 n = ivec2(g.side) * 16, c = (ivec2(t & 0xffffu, t >> 16) * 16 + ivec2(floor(l.xy / 8.0)) + n) % n; uint k = uint(c.y / 16 * int(g.side) + c.x / 16) * 256u + uint(c.y % 16 * 16 + c.x % 16); return g.cells.v[k]; }
bool on_decal(Globals g, Hit h, vec3 l, uint i, out Decal d, out vec3 q) { d = g.decals.v[i]; precise vec4 p = vec4(l + tile_offset(g, h.o.tile, ivec2(d.tile & 0xffffu, d.tile >> 16)), 1); precise vec3 at = vec3(dot(d.r0, p), dot(d.r1, p), dot(d.r2, p)); q = at; precise float up = dot(normalize(d.r2.xyz), normalize(h.fn)); return all(lessThan(abs(q), vec3(0.5))) && up > 0.6; }
bool takes_decals(Globals g, Hit h, uint cls) { return (g.features & F_DECALS) != 0 && h.pair.y < g.statics && (cls <= 4u || cls == 10u || cls == 24u); }
// The packed texture coordinates of the three corners.
uvec3 corners(Globals g, Hit h) { uvec3 l = h.idx - h.t.verts + h.t.tris - (h.t.counts & 255u); return uvec3(g.tris.v[l.x], g.tris.v[l.y], g.tris.v[l.z]); }
// Roads have three more layers from t3 on: worn asphalt, litter and smooth asphalt. Each has its colour, then its normal map, and before them the rest.
const float LAYER = 1.5;                                                                   // how much smaller their pattern is
bool layered(Material m) { return m.cls == 1u && m.t3 != NONE && (m.flags & (M_WORLD_UV | M_NIGHT | M_EMISSIVE)) == M_WORLD_UV; }
void coords(Hit h, Material m, vec3 b, vec3 qx, vec3 qy, vec3 lp, Vertex v0, Vertex v1, Vertex v2, uvec3 tc, inout vec3 n, out precise vec2 uv, out precise vec2 dx, out precise vec2 dy, out vec3 T, out vec3 B) {
    precise vec3 fn = normalize(h.fn);
    if ((m.flags & M_WORLD_UV) != 0) {
        n = fn; int a = abs(n.z) > 0.7 ? 0 : abs(n.x) > abs(n.y) ? 1 : 2; mat2x3 ax = a == 0 ? mat2x3(1, 0, 0, 0, -1, 0) : a == 1 ? mat2x3(0, 1, 0, 0, 0, -1) : mat2x3(1, 0, 0, 0, 0, -1);
        uv = lp * ax * m.uv; dx = (qx - h.q) * ax * m.uv; dy = (qy - h.q) * ax * m.uv; T = ax[0]; B = -ax[1];
    } else {
        precise vec2 u0 = h.t.uv.xy + h.t.uv.zw * vec2(tc[0] & 0xffffu, tc[0] >> 16) / 65535.0, u1 = h.t.uv.xy + h.t.uv.zw * vec2(tc[1] & 0xffffu, tc[1] >> 16) / 65535.0, u2 = h.t.uv.xy + h.t.uv.zw * vec2(tc[2] & 0xffffu, tc[2] >> 16) / 65535.0; float us = m.uv; vec3 bx = bary(h, qx), by = bary(h, qy);
        uv = (u0 * b.x + u1 * b.y + u2 * b.z) * us; dx = (u0 * bx.x + u1 * bx.y + u2 * bx.z) * us - uv; dy = (u0 * by.x + u1 * by.y + u2 * by.z) * us - uv;
        vec2 e1 = u1 - u0, e2 = u2 - u0; vec3 P1 = h.p[1] - h.p[0], P2 = h.p[2] - h.p[0]; float det = e1.x * e2.y - e1.y * e2.x, r = abs(det) < 1e-12 ? 0.0 : 1.0 / det; T = (P1 * e2.y - P2 * e1.y) * r; B = -(P2 * e1.x - P1 * e2.x) * r;
    }
}
#ifdef LENS
// A wide lens: which way does a point of the picture look, in the camera's frame (x right, y down, z forward) and in the world?
const uint TABLE = 2048;
bool lens(Eye e, vec2 p, out precise vec3 c, out precise vec3 d) {
    Table t = Table(e.lens); precise vec2 u = (p - e.k.zw) / e.k.xy; precise float r = sqrt(dot(u, u)), x = r * e.span.x; uint i = min(uint(x), TABLE - 2); precise float a = t.v[i] + (t.v[i + 1] - t.v[i]) * (x - float(i)), s = r > 1e-9 ? sin(a) / r : 1.0;
    c = vec3(u * s, cos(a)); d = e.right.xyz * c.x - e.up.xyz * c.y + e.fwd.xyz * c.z; return a <= e.span.y;
}
// Each pixel belongs to the face whose axis is nearest.
bool mine(Eye e, vec3 c) { Table t = Table(e.lens); uint b = 0; float m = -2.0; for (uint i = 0; i < e.faces; i++) { uint k = 2 * TABLE + 3 * i; float q = dot(c, vec3(t.v[k], t.v[k + 1], t.v[k + 2])); if (q > m) { m = q; b = i; } } return b == e.face; }
// The ray of a point, one metre deep in the view of this face, and the sample it falls on.
vec3 aim(View w, Eye e, vec2 p) { precise vec3 c, d; lens(e, p, c, d); precise vec3 q = d / dot(d, w.fwd.xyz); return q; }
ivec2 sample_at(View w, vec3 q) { precise vec2 n = vec2(dot(q, w.ray_x.xyz) / dot(w.ray_x.xyz, w.ray_x.xyz), -dot(q, w.ray_y.xyz) / dot(w.ray_y.xyz, w.ray_y.xyz)); return ivec2(w.rect.xy) + clamp(ivec2(floor((n * 0.5 + 0.5) * w.rect.zw)), ivec2(0), ivec2(w.rect.zw) - 1); }
#endif
// Where the neighbouring pixels' rays meet the plane of the triangle, and the hit point in world and tile coordinates.
void around(Globals g, View w, Hit h, vec3 rdx, vec3 rdy, out precise vec3 qx, out precise vec3 qy, out precise vec3 wp, out precise vec3 lp) {
    vec3 nx = h.fn; precise float k0 = dot(nx, h.p[0]), kx = k0 / dot(nx, rdx), ky = k0 / dot(nx, rdy); qx = rdx * kx; qy = rdy * ky; wp = h.q + w.cam.xyz; lp = wp - tile_offset(g, h.o.tile, w.cam_tile.xy);
}
void decal_grad(Decal d, Hit h, vec3 qx, vec3 qy, out precise vec2 dx, out precise vec2 dy) { precise vec3 a = qx - h.q, b = qy - h.q; dx = vec2(dot(d.r0.xyz, a), -dot(d.r1.xyz, a)); dy = vec2(dot(d.r0.xyz, b), -dot(d.r1.xyz, b)); }
