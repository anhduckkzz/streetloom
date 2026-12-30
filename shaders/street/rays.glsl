// The ray tracing structures of src/lidar.rs, shared by LiDAR and ray-traced sun shadows.
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference_uvec2 : require
struct Pose { vec4 r0, r1, r2, origin, moving; };                    // sensor -> world axes, origin in the city, origin among the moving actors
layout(buffer_reference, scalar) readonly buffer Poses { Pose v[]; };
layout(buffer_reference, scalar) readonly buffer Mats { uint v[]; };     // of each opaque triangle: material (12 bits) and the way it faces, see facing()
layout(buffer_reference, scalar) readonly buffer Prims { uvec4 v[]; };   // of each cut-out triangle: the same, three uv pairs as half floats
layout(buffer_reference, scalar) readonly buffer Bases { uvec2 v[]; };
layout(buffer_reference, scalar) readonly buffer Tints { vec4 v[]; };   // of each material: its mean colour, and how rough it is
layout(buffer_reference, scalar) writeonly buffer Points { vec4 v[]; };
layout(buffer_reference, scalar) writeonly buffer Tags { uvec2 v[]; };
layout(buffer_reference, scalar) readonly buffer Lidar { uvec2 still, moving; Poses poses; Mats mats; Prims prims; Bases bases; Points points; Tags tags; uvec2 sensors; float dt, size, top, slices; uvec2 grid; Tints tints; };   // size: width of a repeating city, or 0; top: height of the tallest thing
const uint OTHERS = 1u, ALL = 3u, SLICE = 4u;                             // ray masks: the ego casts shadows, but its LiDAR does not see it; from SLICE on, where the others were during the step
uint base_of(Globals g, Lidar l, uint inst, uint geo) { if (inst >= g.statics && g.hurts.v[inst - g.statics].own != 0u) return g.hurts.v[inst - g.statics].base[geo & 1u]; return l.bases.v[mesh_of(inst, g.statics, g.instances.v[inst])][geo & 1u]; }
bool solid(Globals g, Lidar l, uint inst, uint geo, uint prim, vec2 b) {
    uvec4 p = l.prims.v[base_of(g, l, inst, 1) + prim]; Material m = g.materials.v[p.x & 0xfffu]; vec2 uv = unpackHalf2x16(p.y) * (1.0 - b.x - b.y) + unpackHalf2x16(p.z) * b.x + unpackHalf2x16(p.w) * b.y; return textureLod(sampler2D(tex[nonuniformEXT(m.albedo)], smp), uv, 1.0).a >= m.tint.w;
}
// Does anything stand between o and o + d * t?
bool hits(Globals g, Lidar l, uvec2 as, vec3 o, vec3 d, float t) {
    rayQueryEXT q; rayQueryInitializeEXT(q, accelerationStructureEXT(as), gl_RayFlagsTerminateOnFirstHitEXT, ALL, o, 0.0, d, t);
    while (rayQueryProceedEXT(q)) if (rayQueryGetIntersectionTypeEXT(q, false) == gl_RayQueryCandidateIntersectionTriangleEXT && solid(g, l, rayQueryGetIntersectionInstanceCustomIndexEXT(q, false), rayQueryGetIntersectionGeometryIndexEXT(q, false), rayQueryGetIntersectionPrimitiveIndexEXT(q, false), rayQueryGetIntersectionBarycentricsEXT(q, false))) rayQueryConfirmIntersectionEXT(q);
    return rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}
const float LOW = 8.0;                                                   // no moving actor is taller
bool in_shade_of_city(Globals g, Lidar l, vec3 p, vec3 d) {
    const float FAR = 1200.0, EDGE = 12.0; float up = max(d.z, 0.02);
    float t = clamp((l.top - p.z) / up, 0.0, FAR); if (l.size == 0.0) return hits(g, l, l.still, p, d, t);
    p.xy = mod(p.xy, l.size); vec2 a = min(p.xy, p.xy + d.xy * t) - EDGE, b = max(p.xy, p.xy + d.xy * t) + EDGE; ivec2 lo = ivec2(floor(a / l.size)), hi = ivec2(floor(b / l.size));   // the city repeats
    for (int y = lo.y; y <= hi.y; y++) for (int x = lo.x; x <= hi.x; x++) if (hits(g, l, l.still, p - vec3(x, y, 0) * vec3(l.size, l.size, 0), d, t)) return true;
    return false;
}
// `p`: a point in the city, `d`: towards the sun, `world`: whose actors to look at.
bool in_shade(Globals g, Lidar l, vec3 p, vec3 d, uint world) {
    if (in_shade_of_city(g, l, p, d)) return true; if (p.z >= LOW) return false;
    Pose e = l.poses.v[world]; vec3 r = p - e.origin.xyz; if (l.size > 0.0) r.xy -= round(r.xy / l.size) * l.size;
    return max(abs(r.x), abs(r.y)) < 450.0 && hits(g, l, l.moving, r + e.moving.xyz, d, min((LOW - p.z) / max(d.z, 0.02), 60.0));
}
struct Found { float t; uint inst, mat; vec3 local; };                                      // mat: as in Mats; local: the point on the object
void trace(Globals g, Lidar l, uvec2 as, uint mask, vec3 o, vec3 d, inout Found f) {
    rayQueryEXT q; rayQueryInitializeEXT(q, accelerationStructureEXT(as), gl_RayFlagsNoneEXT, mask, o, 0.05, d, f.t);
    while (rayQueryProceedEXT(q)) if (rayQueryGetIntersectionTypeEXT(q, false) == gl_RayQueryCandidateIntersectionTriangleEXT && solid(g, l, rayQueryGetIntersectionInstanceCustomIndexEXT(q, false), rayQueryGetIntersectionGeometryIndexEXT(q, false), rayQueryGetIntersectionPrimitiveIndexEXT(q, false), rayQueryGetIntersectionBarycentricsEXT(q, false))) rayQueryConfirmIntersectionEXT(q);
    if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionTriangleEXT) { f.t = rayQueryGetIntersectionTEXT(q, true); f.inst = rayQueryGetIntersectionInstanceCustomIndexEXT(q, true); uint geo = rayQueryGetIntersectionGeometryIndexEXT(q, true), k = base_of(g, l, f.inst, geo) + rayQueryGetIntersectionPrimitiveIndexEXT(q, true); f.mat = geo == 0 ? l.mats.v[k] : l.prims.v[k].x; f.local = rayQueryGetIntersectionObjectRayOriginEXT(q, true) + rayQueryGetIntersectionObjectRayDirectionEXT(q, true) * f.t; }
}
vec3 facing(Instance o, uint m) {                                                             // of the triangle, in the world
    vec2 p = vec2(ivec2(m >> 12 & 1023u, m >> 22 & 1023u) - 511) / 511.0; vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y)); float t = max(-n.z, 0.0); n.xy += mix(vec2(t), vec2(-t), greaterThanEqual(n.xy, vec2(0)));
    vec3 s = o.r0.xyz * o.r0.xyz + o.r1.xyz * o.r1.xyz + o.r2.xyz * o.r2.xyz; n /= max(s, vec3(1e-12)); return normalize(vec3(dot(o.r0.xyz, n), dot(o.r1.xyz, n), dot(o.r2.xyz, n)));
}
mat3 frame_of(vec3 n) { float s = n.z < 0.0 ? -1.0 : 1.0, a = -1.0 / (s + n.z), b = n.x * n.y * a; return mat3(1.0 + s * n.x * n.x * a, s * b, -s * n.x, b, s + n.y * n.y * a, -n.y, n); }
#ifndef SENSOR                                                              // for places relative to the camera's tile
vec3 city_of(View w, vec3 p) { return p + vec3(vec2(w.cam_tile.xy) * TILE, 0); }
// The nearest thing along a ray.
Found look(Globals g, Lidar l, View w, vec3 p, vec3 d, float far) {
    Found f = Found(far, NONE, 0, vec3(0)); p = city_of(w, p); Pose e = l.poses.v[uint(w.cam_tile.z)]; vec3 r = p - e.origin.xyz; if (l.size > 0.0) r.xy -= round(r.xy / l.size) * l.size;
    if (max(abs(r.x), abs(r.y)) < 450.0) trace(g, l, l.moving, ALL, r + e.moving.xyz, d, f);
    if (l.size == 0.0) { trace(g, l, l.still, ALL, p, d, f); return f; }
    const float EDGE = 12.0; float t = d.z > 0.01 ? clamp((l.top - p.z) / d.z, 0.0, f.t) : f.t; p.xy = mod(p.xy, l.size); ivec2 lo = ivec2(floor((min(p.xy, p.xy + d.xy * t) - EDGE) / l.size)), hi = ivec2(floor((max(p.xy, p.xy + d.xy * t) + EDGE) / l.size));
    for (int y = lo.y; y <= hi.y; y++) for (int x = lo.x; x <= hi.x; x++) trace(g, l, l.still, ALL, p - vec3(x, y, 0) * vec3(l.size, l.size, 0), d, f);
    return f;
}
// Does anything stand on the way to a lamp?
bool blocked(Globals g, Lidar l, View w, vec3 p, vec3 d, float t) {
    p = city_of(w, p); Pose e = l.poses.v[uint(w.cam_tile.z)]; vec3 r = p - e.origin.xyz; if (l.size > 0.0) r.xy -= round(r.xy / l.size) * l.size;
    if (max(abs(r.x), abs(r.y)) < 450.0 && hits(g, l, l.moving, r + e.moving.xyz, d, t)) return true; if (l.size == 0.0) return hits(g, l, l.still, p, d, t);
    const float EDGE = 12.0; p.xy = mod(p.xy, l.size); ivec2 lo = ivec2(floor((min(p.xy, p.xy + d.xy * t) - EDGE) / l.size)), hi = ivec2(floor((max(p.xy, p.xy + d.xy * t) + EDGE) / l.size));
    for (int y = lo.y; y <= hi.y; y++) for (int x = lo.x; x <= hi.x; x++) if (hits(g, l, l.still, p - vec3(x, y, 0) * vec3(l.size, l.size, 0), d, t)) return true;
    return false;
}
#endif
