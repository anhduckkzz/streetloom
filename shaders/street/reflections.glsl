// Screen-space reflections use the visible material ID, never an unrequested mip.
// Blend towards the environment near the edge of the camera and at long range.
vec3 streetReflection(Globals g, View w, Env e, Hit h, vec3 d, vec3 fallback) {
    // Which pixel a step lands on hangs on the last bits: rounded directions and `precise` keep a frame the same each time it is drawn.
    precise vec3 way = round(d*4096.)/4096.;
    precise vec3 rx = w.ray_x.xyz / dot(w.ray_x.xyz,w.ray_x.xyz);
    precise vec3 ry = -w.ray_y.xyz / dot(w.ray_y.xyz,w.ray_y.xyz);
    precise float t = .32;
    for (int i=0; i<13; ++i) {
        t *= 1.46;
        precise vec3 q = h.q + way*t;
        precise float z = dot(q,w.fwd.xyz);
        if (z < .2) break;
        precise vec2 screen = vec2(dot(q,rx),dot(q,ry))/z;
        float edge = max(abs(screen.x),abs(screen.y));
        if (edge >= .999) break;
        ivec2 px = ivec2(w.rect.xy + (.5*screen+.5)*w.rect.zw);
        precise float gap = z - g.near/max(texelFetch(t_depth,px,0).x,1e-7);
        if (gap < 0. || gap > .36*t+.24) continue;
        uint id = texelFetch(t_vis,px,0).x;
        if (id == NONE) continue;
        uvec2 cluster = g.clusters.v[id>>7];
        uint obj = g.inst.v[cluster.x].y;
        if (obj == h.pair.y) continue;
        Material mat = g.materials.v[g.meshlets.v[cluster.y].material];
        vec3 albedo = mat.tint.rgb;
        if (mat.albedo != NONE) albedo *= mat.cls == 9u ? vec3(.075,.12,.045) : vec3(.23,.215,.20);
        if ((mat.flags & (M_PAINT|M_TINT)) == (M_PAINT|M_TINT))
            albedo = PAINT[hash(g.instances.v[obj].seed & 1023u) & 7u];
        vec3 light = albedo*(irradiance(e,vec3(0,0,1))*.64 + e.sun_col.rgb*.055);
        if ((mat.flags & M_EMISSIVE) != 0u) light += mat.tint.rgb*mat.emit*((mat.flags & M_NIGHT)!=0u ? w.ext2.z : 1.);
        if (mat.lamp == 1u && obj >= g.statics) light += mat.tint.rgb*mat.emit*w.ext2.z;
        float fade = (1.-smoothstep(.72,1.,edge))*(1.-smoothstep(10.,42.,t));
        return mix(fallback,light,.82*fade);
    }
    return fallback;
}

// Seven-segment numerals on synthetic plates. Coordinates are attached to the body.
float numeral(uint digit, vec2 p, float aa) {
    const uint segments[10] = uint[](63u,6u,91u,79u,102u,109u,125u,7u,127u,111u);
    uint mask = segments[digit];
    vec2 a = abs(p);
    uint line = a.y < .20 ? 64u : p.y > 0. ? 1u : 8u;
    uint side = p.x > 0. ? (p.y > 0. ? 2u : 4u) : (p.y > 0. ? 32u : 16u);
    float hor = max(a.x-.23,min(a.y,abs(a.y-.39)));
    float vert = max(abs(a.x-.23),abs(a.y-.195)-.155);
    float dist = min((mask & line)!=0u ? hor : 1., (mask & side)!=0u ? vert : 1.);
    return 1.-smoothstep(.064-aa,.064+aa,dist);
}
vec3 registration(vec3 p, vec4 bounds, uint seed, float footprint) {
    vec2 fitted = p.x > 0. ? bounds.xy : bounds.zw;
    vec2 uv = vec2(p.y*sign(p.x)/.50, (p.z-fitted.x)/fitted.y);
    vec2 a = abs(uv);
    float aa = clamp(footprint/.087,.014,.45);
    vec3 plate = mix(vec3(.69,.68,.61),vec3(.018,.07,.19),1.-smoothstep(-.44,-.42,uv.x));
    float x = (uv.x+.36)*8.;
    uint index = uint(clamp(floor(x),0.,5.));
    float ink = numeral(hash(seed+index*787u)%10u, vec2(fract(x)-.5,uv.y*1.38), aa);
    if (x>=0. && x<6.) plate *= 1.-.96*mix(ink,.26,smoothstep(.08,.32,aa));
    return mix(plate,vec3(.018),smoothstep(.44,.49,max(a.x,a.y)));
}
