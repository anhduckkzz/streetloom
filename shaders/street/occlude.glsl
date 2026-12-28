// Is everything between clip-space bounds lo and hi behind the solid bodies? `hi.z` over `lo.w` bounds the nearest depth (larger is nearer).
const uint HZB_LEVELS = 8;
bool behind(Globals g, View w, vec2 lo, vec2 hi, float nearest) {
    vec2 full = w.ext.x > 0 ? g.shadow_atlas : g.atlas, a = w.rect.xy + (clamp(lo, -1.0, 1.0) * 0.5 + 0.5) * w.rect.zw - 1.0, b = w.rect.xy + (clamp(hi, -1.0, 1.0) * 0.5 + 0.5) * w.rect.zw + 1.0;
    ivec2 size = (ivec2(full) + 7) / 8, p = ivec2(max(a, vec2(0))) / 8, q = min(ivec2(b) / 8, size - 1); uint at = 0, k = 0;
    while (any(greaterThan(q - p, ivec2(3)))) { if (++k == HZB_LEVELS) return false; at += uint(size.x * size.y); size = (size + 1) / 2; p >>= 1; q >>= 1; }
    for (int y = p.y; y <= q.y; y++) for (int x = p.x; x <= q.x; x++) if (nearest * 1.000001 >= g.hzb.v[at + uint(y * size.x + x)]) return false;
    return true;
}
// A sphere, by interval arithmetic on the rows of the projection.
bool sphere_behind(Globals g, View w, vec3 c, float r) {
    if ((g.features & F_OCCLUDE) == 0) return false; mat4 m = transpose(w.vp); vec4 h = w.vp * vec4(c, 1), e = r * vec4(length(m[0].xyz), length(m[1].xyz), length(m[2].xyz), length(m[3].xyz)); float w0 = h.w - e.w, w1 = h.w + e.w; if (w0 <= g.near) return false;
    vec2 a = h.xy - e.xy, b = h.xy + e.xy; return behind(g, w, min(a / w0, a / w1), max(b / w0, b / w1), max((h.z + e.z) / w0, (h.z + e.z) / w1));
}
// The box around a mesh.
bool box_behind(Globals g, View w, Instance o, Mesh m, vec3 off) {
    if ((g.features & F_OCCLUDE) == 0) return false; vec2 lo = vec2(1e9), hi = vec2(-1e9); float z = -1e9;
    for (int k = 0; k < 8; k++) { vec4 h = w.vp * vec4(xform(o, m.lo.xyz + m.ext.xyz * vec3(k & 1, k >> 1 & 1, k >> 2)) + off, 1); if (h.w <= g.near) return false; vec3 q = h.xyz / h.w; lo = min(lo, q.xy); hi = max(hi, q.xy); z = max(z, q.z); }
    return behind(g, w, lo, hi, z);
}
