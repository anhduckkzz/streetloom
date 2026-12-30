// Shared layouts for the street renderer. Must match src/pack.rs and src/street.rs.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require

const float TILE = 128.0;
const uint NONE = 0xffffffffu;
const uint M_ALPHA = 1, M_WORLD_UV = 2, M_TINT = 4, M_GLASS = 8, M_PAINT = 16, M_TWO_SIDED = 32, M_EMISSIVE = 64, M_MACRO = 128, M_NIGHT = 256, M_BURIED = 512, M_FINE = 1024;   // M_FINE: the texture coordinates are normals in 16 bits, see fnormal()
const uint F_SHADOW = 1, F_AO = 2, F_HIDE_EGO = 4, F_DECALS = 8, F_RGB = 16, F_DEPTH = 32, F_SEM = 64, F_INST = 128, F_NORMAL = 256, F_FLOW = 512, F_EVENT = 1024, F_BOX = 2048, F_OCCLUDE = 1u << 16, F_NO_SUN = 1u << 17, F_BOUNCE = 1u << 18, F_TRACED = 1u << 19;   // F_RGB to F_BOX: outputs that are wanted
const uint E_TONE = 1, E_AUTO = 2, E_NOISE = 4, E_FRESH = 8, E_DONE = 16, E_OPTICS = 32;                   // of an Eye: own tone, exposure from the picture, noise, first picture, events of this frame already found, optics.comp follows

struct Lod { uint first, count; float err; uint tris; };
struct Mesh { uvec4 name0, name1; vec4 sphere, lo, ext; Lod lods[6]; };                       // 176 B, lo.w = LOD count (whole part), see step_of
struct Meshlet { vec4 sphere, cone, uv; uint verts, tris, counts, material; };                // 64 B
struct Vertex { uint a, b; };                                                                 // 8 B, quantised; 16 B in the pack. Texture coordinates: right before the triangles of a cluster
struct Material { vec4 tint; float rough, metal, nscale, uv; uint albedo, normal, arm, t3; uint cls, flags; float emit; uint lamp; };   // lamp: of a car, 1 head, 2 tail and brake, 3 left, 4 right, 5 reverse; 9: its windows
struct Decal { vec4 r0, r1, r2; uint tile, material, marking, pad; };                         // 64 B, tile-relative metres -> decal box
struct Light { vec3 pos; float radius; vec3 dir; float cone; vec3 color; uint tile; };       // 48 B
struct Instance { vec4 r0, r1, r2; uint tile, mesh, seed, object_id; };                       // 64 B
struct View {                                                                                 // 256 B
    mat4 vp; vec4 cam; ivec4 cam_tile; vec4 rect; vec4 planes[4]; vec4 fwd, ray_x, ray_y;     // cam.w: pixels per unit slope
    vec4 ext;                                                                                 // x: 1 = orthographic, y: light depth, for cameras how much road paint is gone, z: sky, w: wetness
    vec4 ext2;                                                                                // fog per metre, rain, night, time
};
struct Eye {                                                                                  // 272 B, what a view belongs to: a camera, its lens and its film
    uvec2 size; uint first, cam, flags, face, faces, seed;                                    // size of the picture and its first pixel in the outputs
    vec4 right, up, fwd, old_right, old_up, old_fwd;                                          // the camera's axes now and one step ago; old .w: how far it has moved since
    vec4 k, span;                                                                             // focal lengths, centre in pixels; table steps per distance, largest angle, table steps per angle
    float ev, shot, read, vignette, contrast, saturation; uint curve; float blur; vec4 white, event; // event: thresholds up and down, their spread
    uvec2 lens; float flare, drops, soft, fringe, sharpen, jpeg, glare, bayer, roll, pad1;                                                          // blur: how much of a step the shutter is open, roll: how much of one lies between the first and the last row; see optics.comp
};
struct Meter { uint bins[64]; float gain; };
struct Group { uvec4 mask; uint count, offset, pad0, pad1; };
struct Env { vec4 sun_dir, sun_col, sh[9]; };
struct Args { uint n; uvec3 items; uvec3 scan; uint pad; };                                   // 32 B
const uint CHUNK = 65536, CHUNKS = 32;                                                       // tasks per draw, draws per list
struct Draw { uint n_opaque, n_masked, pad0, pad1; uvec3 cmd[2 * CHUNKS]; };

layout(buffer_reference, scalar) readonly buffer Instances { Instance v[]; };
layout(buffer_reference, scalar) readonly buffer Meshes { Mesh v[]; };
layout(buffer_reference, scalar) readonly buffer Meshlets { Meshlet v[]; };
layout(buffer_reference, scalar) readonly buffer Vertices { Vertex v[]; };
layout(buffer_reference, scalar) readonly buffer Uints { uint v[]; };
layout(buffer_reference, scalar) readonly buffer Materials { Material v[]; };
layout(buffer_reference, scalar) readonly buffer Views { View v[]; };
layout(buffer_reference, scalar) readonly buffer Envs { Env v[]; };
layout(buffer_reference, scalar) readonly buffer Decals { Decal v[]; };
layout(buffer_reference, scalar) readonly buffer Lights { Light v[]; };
layout(buffer_reference, scalar) readonly buffer Cells { uvec4 v[]; };                       // per 8 m cell: decal offset, count, light offset, count
layout(buffer_reference, scalar) buffer HzbB { float v[]; };
layout(buffer_reference, scalar) buffer Groups { Group v[]; };
layout(buffer_reference, scalar) buffer Counts { uint v[]; };
layout(buffer_reference, scalar) buffer Pairs { uvec2 v[]; };
layout(buffer_reference, scalar) buffer Masks { uvec4 v[]; };
layout(buffer_reference, scalar) buffer ArgsB { Args v[]; };
layout(buffer_reference, scalar) buffer DrawB { Draw v; };
struct Rows { vec4 r0, r1, r2; };
layout(buffer_reference, scalar) readonly buffer Before { Rows v[]; };                       // of each moving actor, one step ago, relative to the tile it is in now
layout(buffer_reference, scalar) writeonly buffer Bytes { uint8_t v[]; };
layout(buffer_reference, scalar) writeonly buffer Floats { float v[]; };

layout(buffer_reference, scalar) readonly buffer Eyes { Eye v[]; };
layout(buffer_reference, scalar) readonly buffer Table { float v[]; };                       // angle by distance, distance by angle, axes of the faces in the camera's frame
layout(buffer_reference, scalar) buffer Meters { Meter v[]; };
layout(buffer_reference, scalar) buffer Pairs2 { vec2 v[]; };
layout(buffer_reference, scalar) writeonly buffer Chars { int8_t v[]; };
layout(buffer_reference, scalar) writeonly buffer Words { uint v[]; };

struct Dent { vec4 at, to; };                                                                 // see src/sim/dents.rs
struct Damage { Dent v[4]; uvec2 base; uint own; float reach; };                               // 144 B
layout(buffer_reference, scalar) readonly buffer Hurts { Damage v[]; };                      // of each moving actor

struct Speck { vec3 pos; float size; vec3 way; float thick; uint tile, seed, kind; float age; };   // 48 B, see specks.glsl
layout(buffer_reference, scalar) readonly buffer Specks { Speck v[]; };

layout(buffer_reference, scalar) readonly buffer Globals {
    Instances instances; Meshes meshes; Meshlets meshlets; Vertices vertices; Uints tris; Materials materials; Views views; Envs env;
    // work buffers of one cull run
    Groups groups; Counts inst_offsets; Pairs inst; Counts lod_first; Counts cl_offsets; Masks cl_masks_o; Masks cl_masks_m; Counts cl_counts; Counts blocks;
    ArgsB args; DrawB draw; Pairs clusters;
    // outputs; need: finest mip each texture is read at this frame
    Bytes o_rgb; Floats o_depth; Bytes o_sem; Counts need; Counts o_inst;
    Decals decals; Lights lights; Lights moving; Cells cells; Uints items;
    uint statics, dyn_per_world, views_cam, cols, view_w, view_h, cap_inst, cap_cl;
    vec2 atlas; float near, small_px; float lod_px; uint ss, shadow_views, sky_tex; vec4 shadow_half; float shadow_res, exposure; uint features, cams; uint side, n_moving; vec2 shadow_atlas; Uints tex_dims; uint n_tex, cap_vis;
    Uints solids; HzbB hzb; uvec2 rays; Before before;                                                                  // instances that are solid boxes; farthest depth of those, coarse; `before` may be null
    Eyes eyes; Meters meters; Counts boxes; Uints labels; Pairs2 film; Chars o_normal; Pairs2 o_flow; Words o_event; uint n_labels, posts; uvec2 glow, bounce, optics, photo; uint passes, pad; Hurts hurts; uvec2 flying;   // photo: sums of the passes that a traced picture takes; labels: slot of each static instance that gets a box; film: for each pixel the light at its last event and in the last picture
};
// Cameras are drawn in batches that share one atlas. For the passes over pixels: a = view in the first atlas cell, [b, c) = views drawn now.
#ifndef NO_PC
layout(push_constant, scalar) uniform PC { Globals g; uint a, b, c, d; } pc;
#endif

vec3 tile_offset(Globals g, uint tile, ivec2 cam_tile) {                                      // side > 0: the city repeats, take the nearest copy
    ivec2 d = ivec2(tile & 0xffffu, tile >> 16) - cam_tile; if (g.side > 0) { int n = int(g.side); d = (d + n / 2 + 2 * n) % n - n / 2; } return vec3(vec2(d) * TILE, 0.0);
}
bool mirrored(Instance o) { return dot(cross(o.r0.xyz, o.r1.xyz), o.r2.xyz) < 0.0; }                     // somebody who falls to the right
vec3 xform(Instance o, vec3 p) { vec4 h = vec4(p, 1); return vec3(dot(o.r0, h), dot(o.r1, h), dot(o.r2, h)); }
float max_scale(Instance o) {
    vec3 x = o.r0.xyz, y = o.r1.xyz, z = o.r2.xyz; vec3 s = x * x + y * y + z * z; return sqrt(max(s.x, max(s.y, s.z)));
}
// Meshes made at run time give their step, a power of two, as the fraction of the LOD count: positions are exact, so neighbours meet without holes.
float step_of(Mesh m) { return fract(m.lo.w); }
vec3 vpos(Vertex v, Mesh m) { precise vec3 q = vec3(v.a & 0xffffu, v.a >> 16, v.b & 0xffffu); float st = step_of(m); if (st > 0.0) { precise vec3 e = m.lo.xyz + q * st; return e; } return m.lo.xyz + m.ext.xyz * vec3(v.a & 0xffffu, v.a >> 16, v.b & 0xffffu) / 65535.0; }
// The wheels of a car are clusters of their own, marked by uv.w < 0 (-2: front wheels, which also steer); uv.xyz is the middle of the wheel. The state is in the
// seed of a moving instance, see Sway::look; how far each wheel is up or down on its spring, 4 times 6 bits, in the free bits of mesh and seed, see Sway::hang.
bool turns(Meshlet t) { return t.uv.w < 0.0; }
mat3 turning(Meshlet t, uint seed) {
    float a = float(seed >> 10 & 255u) * 0.024543693, b = t.uv.w < -1.5 ? float(int(seed << 7) >> 25) * 0.0125 : 0.0, ca = cos(a), sa = sin(a), cb = cos(b), sb = sin(b);
    return mat3(cb * ca, sb * ca, -sa, -sb, cb, 0, cb * sa, sb * sa, ca);
}
const float LIFT = 0.003;   // metres per step
float lifted(Meshlet t, Instance o) { uint k = (t.uv.x > 0.0 ? 0u : 2u) + (t.uv.y > 0.0 ? 0u : 1u), b = o.mesh >> 12 | (o.seed >> 28) << 20; return float(int(b << (26u - 6u * k)) >> 26) * LIFT; }
vec3 turned(Meshlet t, Instance o, vec3 p) { return turning(t, o.seed) * (p - t.uv.xyz) + t.uv.xyz + vec3(0, 0, lifted(t, o)); }
// Where a point of a dented body is now. Must do what `bent` in src/sim/dents.rs does.
vec3 bent(Damage m, vec3 p) {
    vec3 o = p;
    for (uint i = 0u; i < 4u; i++) {
        float deep = m.v[i].at.w; if (deep <= 0.0) continue; vec2 n = m.v[i].to.xy, r = p.xy - m.v[i].at.xy; float own = m.v[i].at.z, s = dot(r, n), t = r.y * n.x - r.x * n.y, top = m.v[i].to.w;
        float k = clamp(1.0 - s / (2.5 * deep + 0.45), 0.0, 1.2), here = (1.0 - smoothstep(0.0, 0.25 + 0.9 * deep, abs(t) - m.v[i].to.z)) * (1.0 - smoothstep(top, top + 0.35 + 0.6 * deep, p.z)); if (k * here <= 0.0) continue;
        float fold = min(0.2 * deep, 0.07) * here * min(k, 1.0), ridge = 1.0 - abs(sin(7.0 * s + 2.3 * sin(3.1 * t + own) + 4.0 * p.z)), fine = 1.0 - abs(sin(17.0 * t + 11.0 * p.z + 3.0 * sin(5.0 * s + own)));
        float ahead = deep * k * here + fold * (0.6 * ridge + 0.35 * fine), aside = 0.4 * fold * sin(9.0 * p.z + 5.0 * s + own); o += vec3(ahead * n + aside * vec2(-n.y, n.x), 0.3 * deep * here * sin(3.14159265 * min(k, 1.0)) * smoothstep(0.45, 0.8, p.z));
    }
    return o;
}
float reach_of(Globals g, uint i) { return i >= g.statics ? g.hurts.v[i - g.statics].reach : 0.0; }
// The same for a corner that `turned` has been applied to: wheels keep their shape and are pushed back whole.
vec3 dented(Globals g, uint i, Meshlet t, vec3 p) { if (reach_of(g, i) <= 0.0) return p; Damage m = g.hurts.v[i - g.statics]; return turns(t) ? p + 0.8 * (bent(m, t.uv.xyz) - t.uv.xyz) : bent(m, p); }
uint mesh_of(uint i, uint statics, Instance o) { return i >= statics ? o.mesh & 0xfffu : o.mesh; }
// A post carries two traffic lights, on either side of the middle of its mesh. The farther one, on the arm, is an object of its own: its number is that of the post plus the number of all posts.
// g.posts: how many posts the map has, times 256, plus how many of them each world shows, in its last slots.
bool on_arm(uint cls, uint i, uint statics, Mesh m, float y) { return cls == 7u && i >= statics && y > m.lo.y + 0.5 * m.ext.y; }
vec3 vnormal(Vertex v) {
    vec2 o = max(vec2(int(v.b << 8) >> 24, int(v.b) >> 24) / 127.0, -1.0);
    vec3 n = vec3(o, 1.0 - abs(o.x) - abs(o.y)); float t = max(-n.z, 0.0); n.xy += mix(vec2(t), vec2(-t), greaterThanEqual(n.xy, vec2(0))); return normalize(n);
}
vec3 fnormal(uint v) { vec2 o = max(vec2(int(v << 16) >> 16, int(v) >> 16) / 32767.0, -1.0); vec3 n = vec3(o, 1.0 - abs(o.x) - abs(o.y)); float t = max(-n.z, 0.0); n.xy += mix(vec2(t), vec2(-t), greaterThanEqual(n.xy, vec2(0))); return normalize(n); }
vec2 vuv(uint v, Meshlet k) { return k.uv.xy + k.uv.zw * vec2(v & 0xffffu, v >> 16) / 65535.0; }
uint hash(uint n) { n = (n ^ 61u) ^ (n >> 16); n *= 9u; n ^= n >> 4; n *= 0x27d4eb2du; return n ^ (n >> 15); }
