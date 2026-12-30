// Light followed along its real way: from a point seen by the camera, rays go to the sun, the lamps and the surroundings, several bounces deep.
// One call follows a few random ways; the pictures of many calls are averaged. Places are relative to the camera's tile, as `wp` in shade.comp.
struct Sum { vec4 rest, soft, place, half_way; };   // light but for the scattered part; that part before it meets the colour of the surface, and its noise; where the surface is and which way it faces, 0 for nothing
layout(buffer_reference, scalar) buffer Sums { Sum v[]; };
bool only_colours = false; vec3 soft, soft_by, soft_n, soft_at;
const float PI = 3.14159265; const int BOUNCES = 3; const float FAR_RAY = 700.0;
// Random numbers that fill the square evenly over the passes: Owen-scrambled Sobol points (Laine and Karras 2011, Burley 2020).
uint way_seed, way_pass, way_dim;
uint shuffle(uint x, uint s) { x = bitfieldReverse(x) + s; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u; return bitfieldReverse(x); }
vec2 dice() {
    uint s = hash(way_seed ^ way_dim++ * 0x9e3779b9u), i = shuffle(way_pass, s), x = bitfieldReverse(i), y = 0u;
    for (uint v = 0x80000000u; i != 0u; i >>= 1, v ^= v >> 1) if ((i & 1u) != 0u) y ^= v;
    return (vec2(shuffle(x, hash(s + 1u)) >> 8, shuffle(y, hash(s + 2u)) >> 8) + 0.5) / 16777216.0;
}
vec3 scatter(vec3 n) { vec2 u = dice(); float r = sqrt(u.x), a = 2.0 * PI * u.y; return frame_of(n) * vec3(r * cos(a), r * sin(a), sqrt(max(1.0 - u.x, 0.0))); }
#ifndef PHOTO
vec3 to_sun(vec3 d) { return d; }
#else
vec3 to_sun(vec3 d) { vec2 u = dice(); float r = 0.0047 * sqrt(u.x), a = 2.0 * PI * u.y; mat3 f = frame_of(d); return normalize(d + f[0] * (r * cos(a)) + f[1] * (r * sin(a))); }
#endif
// A mirror direction of a rough surface and its weight without the Fresnel term (Heitz 2018).
vec3 glossy(vec3 n, vec3 v, float a, out vec3 h, out float weight) {
    mat3 f = frame_of(n); vec3 q = v * f; vec3 s = normalize(vec3(a * q.xy, max(q.z, 1e-3))); vec3 t1 = dot(s.xy, s.xy) > 1e-9 ? vec3(-s.y, s.x, 0) / length(s.xy) : vec3(1, 0, 0), t2 = cross(s, t1);
    vec2 u = dice(); float r = sqrt(u.x), k = 2.0 * PI * u.y, x = r * cos(k), y = r * sin(k), m = 0.5 * (1.0 + s.z); y = (1.0 - m) * sqrt(max(1.0 - x * x, 0.0)) + m * y;
    vec3 w = x * t1 + y * t2 + sqrt(max(1.0 - x * x - y * y, 0.0)) * s; w = normalize(vec3(a * w.xy, max(w.z, 1e-6))); vec3 l = reflect(-q, w); h = f * w;
    float c = l.z; weight = c <= 0.0 ? 0.0 : 2.0 * c / (c + sqrt(a * a + (1.0 - a * a) * c * c)); return f * l;
}
#ifndef PHOTO
// The light of all lamps on a surface. The two that give most may be hidden behind something; the others are weak enough for nobody to notice.
vec3 lamps(Globals g, Lidar l, View w, vec3 p, vec3 n, vec3 v, vec3 diff, float a, vec3 f0, bool two) {
    ivec2 k = ivec2(floor(p.xy / TILE)); ivec2 t = w.cam_tile.xy + k; if (g.side > 0u) t = (t % int(g.side) + int(g.side)) % int(g.side); uvec4 cell = g.side > 0u ? cell_at(g, uint(t.x) | uint(t.y) << 16, vec3(p.xy - vec2(k) * TILE, p.z)) : uvec4(0);
    vec3 sum = vec3(0), c1 = vec3(0), c2 = vec3(0), to1 = vec3(0), to2 = vec3(0); float s1 = 0.0, s2 = 0.0; uint n1 = min(cell.w, 24u), base = uint(w.cam_tile.z) * g.n_moving;
    for (uint i = 0; i < n1 + g.n_moving; i++) {
        Light L; if (i < n1) L = g.lights.v[g.items.v[cell.z + i]]; else { if (reach_mask != ~0u && (i - n1 > 31u || (reach_mask >> (i - n1) & 1u) == 0u)) continue; L = g.moving.v[base + i - n1]; }
        vec3 at = L.pos + tile_offset(g, L.tile, w.cam_tile.xy) - p, c = lamp(L, at, n, v, diff, a, f0, two); float s = c.r + c.g + c.b; if (s <= 0.0) continue; sum += c;
        if (s > s1) { s2 = s1; c2 = c1; to2 = to1; s1 = s; c1 = c; to1 = at; } else if (s > s2) { s2 = s; c2 = c; to2 = at; }
    }
    if (s1 > 0.002) { float far = length(to1); if (blocked(g, l, w, p, to1 / far, max(far - 0.45, 0.01))) sum -= c1; } if (s2 > 0.02) { float far = length(to2); if (blocked(g, l, w, p, to2 / far, max(far - 0.45, 0.01))) sum -= c2; } return max(sum, vec3(0));
}
#else
// The light of all lamps on a surface, from one of them picked by its share.
vec3 lamps(Globals g, Lidar l, View w, vec3 p, vec3 n, vec3 v, vec3 diff, float a, vec3 f0, bool two) {
    ivec2 k = ivec2(floor(p.xy / TILE)); ivec2 t = w.cam_tile.xy + k; if (g.side > 0u) t = (t % int(g.side) + int(g.side)) % int(g.side); uvec4 cell = g.side > 0u ? cell_at(g, uint(t.x) | uint(t.y) << 16, vec3(p.xy - vec2(k) * TILE, p.z)) : uvec4(0);
    float all = 0.0, u = dice().x; vec3 best = vec3(0), to = vec3(0); float share = 1.0; uint n1 = min(cell.w, 24u), base = uint(w.cam_tile.z) * g.n_moving;
    for (uint i = 0; i < n1 + g.n_moving; i++) {
        Light L; if (i < n1) L = g.lights.v[g.items.v[cell.z + i]]; else L = g.moving.v[base + i - n1]; vec3 at = L.pos + tile_offset(g, L.tile, w.cam_tile.xy) - p, c = lamp(L, at, n, v, diff, a, f0, two); float s = c.r + c.g + c.b; if (s <= 0.0) continue;
        all += s; float q = s / all; if (u < q) { u /= q; best = c; share = s; to = at; } else u = (u - q) / (1.0 - q);
    }
    if (all <= 0.0) return vec3(0); float far = length(to); vec3 d = to / far; return blocked(g, l, w, p, d, max(far - 0.45, 0.01)) ? vec3(0) : best * (all / share);
}
#endif
float lampshare(View w) { return buried * (1.0 - w.ext2.z) * DAYLAMP + w.ext2.z; }
vec3 heaven(Globals g, View w, vec3 d, float lod) { return sky(g, w, d, lod) + w.ext2.z * vec3(.023, .034, .054) * (0.35 + 0.65 * max(d.z, 0.0)); }
// What comes back along a ray. `mirror`: the eye sees it, so lamps show; otherwise their light is counted by `lamps` alone.
vec3 gather(Globals g, Lidar l, View w, Env E, vec3 p, vec3 d, float lod, bool mirror, int deep) {
    vec3 c = vec3(0), through = vec3(1); float night = w.ext2.z, wet = w.ext.w; bool sunny = E.sun_col.g > 0.03;
    for (int k = 0; k < deep; k++) {
        Found f = look(g, l, w, p, d, FAR_RAY); if (f.inst == NONE) { c += through * heaven(g, w, d, lod); break; }
        bool moves = f.inst >= g.statics; Instance o = g.instances.v[f.inst]; uint id = f.mat & 0xfffu; Material m = g.materials.v[id]; vec4 mean = l.tints.v[id]; vec3 n = facing(o, f.mat), base = mean.rgb; if (dot(n, d) > 0.0) n = -n;
        p += d * f.t + n * 0.012; uint oh = hash(moves ? o.seed & 1023u : o.seed); float lum = dot(base, vec3(.3, .6, .1));
        if ((m.flags & M_PAINT) != 0 && m.tint.r == m.tint.g && (m.flags & M_TINT) != 0 || (m.flags & (M_PAINT | M_TINT)) == M_PAINT && g.side == 0) base = PAINT[oh & 7u]; else if ((m.flags & (M_TINT | M_PAINT)) == M_TINT) base = PLASTER[oh & 7u] * clamp(lum / 0.21, 0.4, 1.7);
        if (m.cls == 9u) base = mix(vec3(lum), base, .62); else if (m.cls == 1u) base *= 1.3; else if ((m.cls == 12u || m.cls == 13u) && m.albedo != NONE) base = dyed(m, hash(oh + (m.lamp >= 64u ? m.lamp - 64u : id) * 7u));
        if (wet > 0.0) base *= mix(1.0, 0.62, wet * (0.35 + 0.65 * max(n.z, 0.0)));
        bool glass = (m.flags & M_GLASS) != 0; if (glass) {
            base = vec3(.02); vec3 r = reflect(d, n); c += through * mix(.07, 1.0, pow(1.0 - max(dot(r, n), 0.0), 5.0)) * heaven(g, w, r, 3.0);
            if (m.cls == 3u) { float s = float(hash(o.seed ^ floatBitsToUint(o.r0.w) ^ hash(floatBitsToUint(o.r2.w))) & 255u) / 255.0; c += through * night * (m.emit > 0.0 ? vec3(.21, .16, .11) : s < .52 ? vec3(.24, .17, .09) : vec3(.004)); } }
        bool parked = !moves && m.cls >= 13u && m.cls <= 16u; float on = (m.flags & M_NIGHT) != 0 ? parked ? 0.0 : night : 1.0;
        if (mirror || m.cls == 3u) { vec3 glow = vec3(0); if ((m.flags & M_EMISSIVE) != 0) glow = m.tint.rgb * m.emit * on; else if (m.lamp == 1u && moves) glow = m.tint.rgb * m.emit * night; else if (m.lamp == 2u && moves) glow = m.tint.rgb * m.emit * max(float(o.seed >> 25 & 1u), 0.3 * night); c += through * min(glow, vec3(mirror ? 1e4 : 3.0)); }
        float s = dot(n, E.sun_dir.xyz); if (sunny && s > 0.0 && (g.features & (F_SHADOW | F_NO_SUN)) == F_SHADOW && !in_shade(g, l, city_of(w, p), to_sun(E.sun_dir.xyz), uint(w.cam_tile.z))) c += through * base * E.sun_col.rgb * (s / PI);
        float share = lampshare(w); if (share > 0.0) c += through * share * lamps(g, l, w, p, n, -d, base, 1.0, vec3(0), false);
        through *= base;
        if (k == deep - 1) { vec4 open = vec4(.5, 0, 0, 0), lit = vec4(0); float keep = buried; if ((g.features & F_BOUNCE) != 0) around_here(g, uint(w.ext.z), city_of(w, p) + n * 1.5, open, lit); buried = keep; float free = min(towards(open, n), 1.0); c += through * (irradiance(E, n) * free + irradiance(E, vec3(0, 0, 1)) * vec3(.20, .185, .165) * (1.0 - free) + E.sun_col.rgb * towards(lit, n) + night * vec3(.012, .017, .027)); break; }
        if (max(through.r, max(through.g, through.b)) < 0.01) break;
        d = scatter(n); lod = 3.0; mirror = false;
    }
    return c;
}
vec3 calm(vec3 c, float most) { float m = max(c.r, max(c.g, c.b)); return m > most ? c * (most / m) : c; }                   // one lucky way must not outshine a thousand others
