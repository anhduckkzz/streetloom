// What flies about: spray and smoke as soft clouds, sparks as short bright lines, broken pieces as small flat triangles. See src/sim/specks.rs. Labels do not know them; LiDAR meets the clouds, see `murky`.
const uint SPECKS = 320, SPRAY = 0, SMOKE = 1, SPARK = 2, SHARD = 3;
// How much of a cloud a line from the camera goes through until `far`. `p`: middle of the cloud, `d`: a unit vector.
const float RIM = 0.044;                                                                    // the clouds end 2.5 sigma from their middle
float erf_(float x) { float a = abs(x), t = 1.0 / (1.0 + 0.47047 * a); return sign(x) * (1.0 - t * (0.3480242 + t * (-0.0958798 + t * 0.7478556)) * exp(-a * a)); }
float through(Speck s, vec3 p, vec3 d, float far, out float at) {
    float k = length(s.way); vec3 u = s.way / k; float q = 1.0 - 1.0 / k; p -= u * dot(p, u) * q; d -= u * dot(d, u) * q; float dd = dot(d, d); at = dot(p, d) / dd; vec3 off = p - d * at; float m = exp(-0.5 * dot(off, off) / (s.size * s.size)) - RIM; if (m <= 0.0) return 0.0;
    float w = s.size * inversesqrt(dd) * 1.41421356; float a = 0.5 * (erf_((far - at) / w) - erf_(-at / w)); at = clamp(at, 0.0, far); return m * a * s.thick * sqrt(s.size / 0.3 + 0.2);
}
#ifndef SENSOR
uint lump(ivec3 i) { return hash(uint(i.x) * 73856093u ^ uint(i.y) * 19349663u ^ uint(i.z) * 83492791u) & 1023u; }
float lumps(vec3 p) { ivec3 i = ivec3(floor(p)); vec3 f = fract(p); f = f * f * (3.0 - 2.0 * f); float r = 0.0; for (int k = 0; k < 8; k++) { ivec3 o = ivec3(k & 1, k >> 1 & 1, k >> 2); vec3 w = mix(1.0 - f, f, vec3(o)); r += w.x * w.y * w.z * float(lump(i + o)); } return r / 1023.0; }
shared uint sp_first, sp_wide, sp_some[10]; shared vec3 sp_axis; bool sp_any = false; uint sp_mine[10];
vec3 speck_at(Globals g, View w, Speck s) { return s.pos + tile_offset(g, s.tile, w.cam_tile.xy) - w.cam.xyz; }
// Which specks can be seen in this block of pixels? `d`: the way this pixel looks. Every thread of the block has to come here.
void find_specks(Globals g, View w, vec3 d, bool inside) {
    uint base = uint(w.cam_tile.z) * SPECKS, n = g.flying == uvec2(0) ? 0u : Specks(g.flying).v[base].kind; sp_any = n > 0u; if (!sp_any) return; uint me = gl_LocalInvocationIndex; d = normalize(d);
    if (me == 0u) { sp_first = 64u; sp_wide = 0u; } if (me < 10u) sp_some[me] = 0u; barrier(); if (inside) atomicMin(sp_first, me); barrier(); if (sp_first == me) sp_axis = d; barrier();
    vec3 a = sp_axis; bool none = sp_first == 64u; if (inside) atomicMax(sp_wide, floatBitsToUint(length(d - a))); barrier(); float wide = none ? 0.0 : uintBitsToFloat(sp_wide) * 1.3 + 0.003;
    if (!none) for (uint i = me; i < n; i += 64u) { Speck s = Specks(g.flying).v[base + 1u + i]; vec3 p = speck_at(g, w, s); float r = s.kind <= SMOKE ? 2.6 * s.size * length(s.way) : s.kind == SPARK ? length(s.way) + 0.01 : 1.5 * s.size, z = length(p); bool hit = z < r * 1.05; if (!hit) { float t = asin(min(r / z, 1.0)) + 2.0 * asin(min(0.5 * wide, 1.0)); hit = t > 3.1 || dot(p, a) > z * cos(t); } if (hit) atomicOr(sp_some[i >> 5], 1u << (i & 31u)); }
    barrier(); for (uint k = 0u; k < 10u; k++) sp_mine[k] = sp_some[k];
}
void all_specks(Globals g, View w) { uint n = g.flying == uvec2(0) ? 0u : Specks(g.flying).v[uint(w.cam_tile.z) * SPECKS].kind; sp_any = n > 0u; for (uint k = 0u; k < 10u; k++) sp_mine[k] = n >= (k + 1u) * 32u ? ~0u : n > k * 32u ? (1u << (n - k * 32u)) - 1u : 0u; }
// Light of lamps that a drop at `p` throws towards the camera. `d`: the way the camera looks. Drops throw most of it on ahead.
vec3 lamp_on_mist(Light L, vec3 at, vec3 d) { float d2 = dot(at, at), k = d2 / (L.radius * L.radius); if (k >= 1.0) return vec3(0); vec3 l = at / sqrt(d2); float c = dot(-l, L.dir); if (c <= L.cone) return vec3(0); float edge = smoothstep(L.cone, L.cone + 0.22, c), w = 1.0 - k * k; if (L.cone > 0.0) edge = 3.0 * pow(edge, 7.0); w = w * w / (d2 + 0.6 + 0.0035 * L.radius * L.radius) * edge; float m = dot(l, d); return L.color * w * (0.10 + 0.9 * pow(1.0 / (1.0 + 0.72 * 0.72 - 1.44 * m), 1.5) * 0.4816) * 0.24; }
// Lays them over the colour `c` that a pixel would have without them, `far` metres away along `d`; `px`: size of a pixel one metre away. Returns how much of what is behind is still seen.
float fly(Globals g, View w, vec3 d, float far, float px, inout vec3 c) {
    uint base = uint(w.cam_tile.z) * SPECKS + 1u; Env E = g.env.v[uint(w.ext.z)]; float all = 0.0, where = 0.0, keep = 1.0; vec3 tint = vec3(0), glow = vec3(0); float night = w.ext2.z; bool sunny = E.sun_col.g > 0.03 && (g.features & F_NO_SUN) == 0;
    for (uint k = 0u; k < 10u; k++) for (uint b = sp_mine[k]; b != 0u; b &= b - 1u) {
        Speck s = Specks(g.flying).v[base + k * 32u + uint(findLSB(b))]; vec3 p = speck_at(g, w, s);
        if (s.kind <= SMOKE) {
            float at, t = through(s, p, d, far, at); if (t < 0.004) continue; uint q = hash(s.seed); vec3 o = d * at - p, u = normalize(s.way), from = vec3(q & 255u, q >> 8 & 255u, q >> 16 & 255u);
            if (s.kind == SMOKE) { o = o / s.size * 1.15 + from; o.z -= s.age * 0.8; float n = 0.65 * lumps(o) + 0.35 * lumps(o * 2.7 + 9.1); t *= smoothstep(0.22, 0.72, n) * 1.7; }
            else {                                                                          // water: a veil drawn out along its way, and drops in what the tyre has just thrown up
                bool sheet = (s.seed & 1u) != 0u; vec3 e = o - u * dot(o, u) * (sheet ? 0.80 : 0.65); e = e / sqrt(s.size) * 3.2 + from; float n = 0.5 * lumps(e) + 0.3 * lumps(e * 2.9 + 9.1) + 0.2 * lumps(e * 8.3 + 3.7); t *= mix(1.0, smoothstep(0.25, 0.75, n) * 1.9, sheet ? 0.85 : 0.6);
                float grain = 1.0 / (0.010 + 0.9 * px * at); if (sheet || s.age < 0.35) { float k = lumps((o - u * dot(o, u) * 0.82) * grain + from); t *= mix(1.0, 0.55 + 2.0 * smoothstep(0.55, 0.9, k), sheet ? 0.8 : 0.45 * (1.0 - s.age / 0.35)); } }
             all += t; where += t * at; tint += t * (s.kind == SPRAY ? vec3(.90, .93, .95) : vec3(.70, .70, .71));
        } else if (s.kind == SPARK) {
            // The place where the line of sight and the spark come closest.
            vec3 u = s.way; float uu = dot(u, u) + 1e-9, du = dot(d, u), dp = dot(d, p), up = dot(u, p), m = clamp((du * dp - up) / (uu - du * du + 1e-9), 0.0, 1.0); vec3 q = p + u * m; float z = dot(q, d); if (z < 0.05 || z > far + 0.02) continue; float r = length(q - d * z), wide = max(s.size, 0.42 * px * z); float e = exp(-r * r / (wide * wide)) * min(s.size / wide, 1.0);
            glow += e * s.thick * (1.0 - 0.8 * m) * mix(vec3(1.0, .22, .03), vec3(1.0, .50, .16), s.thick) * 26.0;
        } else {
            vec3 n = normalize(s.way); float dn = dot(d, n); if (abs(dn) < 0.03) dn = dn < 0.0 ? -0.03 : 0.03; float z = dot(p, n) / dn; if (z < 0.05 || z > far + 0.01) continue; uint q = hash(s.seed & 0xffffu); vec3 o = d * z - p, x = normalize(abs(n.z) < 0.9 ? cross(n, vec3(0, 0, 1)) : cross(n, vec3(1, 0, 0))), y = cross(n, x); float turn = float(q & 1023u) * 0.00614; mat2 R = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)); vec2 e = R * vec2(dot(o, x), dot(o, y)) / s.size; float in_ = 1e3;
            for (int i = 0; i < 4; i++) { float a = 1.5708 * float(i) + 0.9 * float(q >> (6 + 5 * i) & 31u) / 31.0; in_ = min(in_, (0.35 + 0.5 * float(q >> (4 + 6 * i) & 63u) / 63.0) - dot(e, vec2(cos(a), sin(a)))); }
            float soft = px * z / s.size / max(abs(dn), 0.25), part = clamp(in_ / soft + 0.5, 0.0, 1.0) * min(1.0, 1.2 / soft); if (part <= 0.0) continue; if (dn > 0.0) n = -n; vec3 l = irradiance(E, n), wp = d * z + w.cam.xyz; uint sort = q >> 28; bool glass = s.thick == 0.0;
            vec3 base_ = glass ? vec3(.32, .37, .35) : sort < 11u ? vec3(.025) : sort < 12u ? vec3(.20, .20, .21) : sort < 14u ? vec3(.42, .02, .015) : vec3(.55, .20, .02); vec3 lit = base_ * l;
            if (sunny) { float s1 = max(dot(n, E.sun_dir.xyz), 0.0), sp = pow(max(dot(n, normalize(E.sun_dir.xyz - d)), 0.0), glass ? 400.0 : 40.0); if (s1 > 0.0) lit += lit_by_sun(g, w, wp, n, s1, z) * E.sun_col.rgb * (base_ * s1 * 0.318 + sp * (glass ? 9.0 : 0.12)); }
            vec3 m = reflect(d, n); lit += sky(g, w, m, 3.0) * (glass ? 0.05 + 0.6 * pow(1.0 + dot(d, n), 5.0) : 0.03) * smoothstep(-0.1, 0.2, m.z); if (night > 0.0) lit += lamps_there(g, w, wp, n, -d, base_ / 1.0);
            if (glass) part *= 0.55; c = mix(c, lit, part); keep *= 1.0 - part;
        }
    }
    if (all > 0.0) {
        tint /= all; where /= all; vec3 wp = d * where + w.cam.xyz; vec3 l = 0.55 * irradiance(E, vec3(0, 0, 1)) + 0.45 * irradiance(E, normalize(vec3(-d.xy, 0.15)));
        if (sunny) { float m = dot(d, E.sun_dir.xyz); l += lit_by_sun(g, w, wp + vec3(0, 0, .1), vec3(0, 0, 1), 1.0, where) * E.sun_col.rgb * (0.17 + 0.0796 * (1.0 - 0.36) / pow(1.36 - 1.2 * m, 1.5)); }
        if (night > 0.0) { uvec4 cell = near_cell(g, w, wp); for (uint i = 0; i < min(cell.w, 24u); i++) { Light L = g.lights.v[g.items.v[cell.z + i]]; l += lamp_on_mist(L, L.pos + tile_offset(g, L.tile, w.cam_tile.xy) - wp, d); } for (uint i = 0; i < g.n_moving; i++) { Light L = g.moving.v[uint(w.cam_tile.z) * g.n_moving + i]; if (L.radius > 0.1) l += lamp_on_mist(L, L.pos + tile_offset(g, L.tile, w.cam_tile.xy) - wp, d); } }
        float left = exp(-all); c = mix(l * tint, c, left); keep *= left;
    }
    c += glow; return keep;
}
#endif
