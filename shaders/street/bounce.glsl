// Points with indirect light over the static scene; `src/bounce.rs` fills them. One word per point and quantity: the mean, and how it leans towards x, y and z.
layout(buffer_reference, scalar) readonly buffer GiFloats { float v[]; };
layout(buffer_reference, scalar) buffer GiWords { uint v[]; };
layout(buffer_reference, scalar) buffer GiShade { float v[]; };
layout(buffer_reference, scalar) readonly buffer Gi { GiFloats base; GiWords data; GiFloats ground, top; GiShade shade; vec2 origin; float cell; uint nx, ny, wrap; uint slot[8]; uint suns, pad; vec4 sun[4]; };
const uint GI_LEVELS = 6; const float GI_Z[6] = float[](1.2, 4.5, 9., 16., 28., 50.); const float GI_MOST = .12;                                            // brightest mean that fits in a byte, for a sun of 1
uint gi_open(vec4 v) { return packUnorm4x8(vec4(max(v.x, 1. / 255.), v.yzw + .5)); }            // 0: inside a building
uint gi_lit(vec4 v) { return packUnorm4x8(vec4(v.x / GI_MOST, v.yzw / max(v.x, 1e-6) * .5 + .5)); }
int gi_wrap(int i, uint n, uint wrap) { return wrap != 0u ? (i % int(n) + int(n)) % int(n) : clamp(i, 0, int(n) - 1); }
