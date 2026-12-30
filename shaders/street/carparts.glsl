// What makes a car believable from close by: lamps with a depth, tyres with a side, brake discs. All of it is drawn from the place on the car, so it costs no memory and no triangles, and it fades out
// where a pixel is too large to show it. `p`: the place on the car as it was built, `d`: the way of the ray there, `nl`: the way the surface faces there; `px`: how much of the car a pixel covers.
struct Part { vec3 base; float rough, metal, power; vec3 n; };                                // n: how the surface tilts, to be added in the frame of the car
// The ray goes on behind the lens until `deep` metres below it.
vec3 behind(vec3 p, vec3 d, vec3 nl, float deep) { vec3 r = refract(d, nl, 0.69); return p + r * (deep / max(-dot(r, nl), 0.35)); }
float bump(float x, float a, float b, float s) { return smoothstep(a - s, a + s, x) * (1.0 - smoothstep(b - s, b + s, x)); }
// A lens with a reflector of small pyramids behind it and light guides across. `box`: the lamp, z from .x to .y, |y| from .z to .w. `lamp`: as in Material.
void lens_of_lamp(inout Part o, vec3 p, vec3 d, vec3 nl, vec4 box, uint lamp, float px) {
    float see = 1.0 - smoothstep(.003, .010, px); if (see <= 0.0) return; vec3 q = behind(p, d, nl, .030); vec2 at = vec2(abs(q.y) - sign(q.x) * -q.x, q.z), k = at / .017, f = abs(fract(k) - .5), c = floor(k); uint h = hash(uint(int(c.x) * 7919 ^ int(c.y) * 104729));
    vec2 side = f.x > f.y ? vec2(sign(fract(k.x) - .5), 0) : vec2(0, sign(fract(k.y) - .5)); vec3 facet = normalize(vec3(side * .9, 1.0)); vec2 lean = vec2(dot(d, normalize(vec3(nl.y, -nl.x, 1e-4))), d.z); float glint = pow(max(dot(normalize(vec3(lean, .8)), facet), 0.0), 6.0), cell = mix(.18 + 1.25 * glint * (.7 + .6 * float(h & 255u) / 255.0), .62, smoothstep(.004, .010, px));
    float v = (q.z - box.x) / max(box.y - box.x, .001), guide = lamp == 2u ? max(bump(v, .60, .72, .02), bump(v, .84, .93, .02)) : bump(v, .40, .60, .05), rim = min(min((p.z - box.x), (box.y - p.z)), 1.0);
    vec3 b = o.base * mix(cell, 1.75, guide); float w = lamp == 2u ? .16 + .55 * cell + 1.9 * guide : .45 + .8 * cell; b *= smoothstep(.0, .007, rim) * .75 + .25; o.base = mix(o.base, b, see); o.power = mix(o.power, w, see); o.rough = mix(o.rough, .05, see);
}
// A projector behind clear glass: a bright bezel, a dark barrel, and a thick lens that turns what it shows upside down.
void projector(inout Part o, vec3 p, vec3 d, vec3 nl, vec4 box, float px) {
    float see = 1.0 - smoothstep(.003, .012, px); if (see <= 0.0) return; vec2 mid = vec2(.5 * (box.z + box.w), .5 * (box.x + box.y)), size = max(.5 * vec2(box.w - box.z, box.y - box.x), vec2(.004)); vec2 e = (vec2(abs(p.y), p.z) - mid) / size; vec3 q = behind(p, d, nl, .45 * size.y + .01); vec2 i = (vec2(abs(q.y), q.z) - mid) / size; float r = length(e), s = length(i), aa = px / size.y;
    float bezel = smoothstep(.86 - aa, .86 + aa, r), barrel = smoothstep(.70 - aa, .70 + aa, r) * (1.0 - bezel); vec3 glass = mix(vec3(.030, .036, .050), vec3(.20, .225, .27), smoothstep(-.1, .75, -i.y) * (1.0 - smoothstep(.55, .80, s))) + vec3(.40, .43, .48) * bump(s, .50, .58, .03 + aa) * .6;
    vec3 b = mix(mix(glass, vec3(.012), barrel), vec3(.50, .51, .53), bezel); o.base = mix(o.base, b, see); o.metal = mix(o.metal, .9 * bezel, see); o.rough = mix(o.rough, .06, see); o.power = mix(o.power, 1.6 * (1.0 - smoothstep(.30, .80, s)) + .25 * bezel, see); float up = sign(p.y); o.n += see * (1.0 - bezel - barrel) * .75 * vec3(0, e.x * up, e.y);
}
// The clear cover round the projectors: a dark box with ribs of chrome, and a light guide along its lower edge.
void lamp_cover(inout Part o, vec3 p, vec3 d, vec3 nl, float px) {
    float see = 1.0 - smoothstep(.003, .012, px); if (see <= 0.0) return; vec3 q = behind(p, d, nl, .055); float rib = fract(q.z / .021), edge = bump(rib, .08, .34, .05 + px / .021), run = .5 + .5 * sin(abs(q.y) * 46.0 + q.z * 30.0); o.base = mix(o.base, vec3(.020, .021, .024) + vec3(.30, .31, .33) * edge * (.25 + .75 * run), see);
}
// Which bit of a made-up inscription is raised, like the names that makers press into their tyres.
float letters(float along, float up) { float k = floor(along); uint h = hash(uint(int(k) & 1023) * 193u + 11u); if ((uint(int(k) & 31)) > 19u || (h & 15u) == 0u) return 0.0; vec2 c = vec2(fract(along) * 4.0, up * 5.0); if (c.x > 3.0 || up < 0.0 || up >= 1.0) return 0.0; uvec2 i = uvec2(c); bool left = i.x == 0u, bar = i.y == 0u || i.y == 2u || i.y == 4u; return left && (h >> 4 & 3u) != 0u || bar && (h >> (6 + i.y) & 1u) != 0u || i.x == 2u && (h >> (12 + i.y / 2u) & 1u) != 0u ? 1.0 : 0.0; }
// Everything on a wheel. `c`: its middle; it stands on the ground, so that is also its radius.
void wheel_part(inout Part o, vec3 p, vec3 nl, vec3 c, vec3 tint, float px) {
    float see = 1.0 - smoothstep(.002, .008, px); vec2 r = vec2(p.x - c.x, p.z - c.z); float far = length(r), x = far / max(c.z, .1), a = atan(r.y, r.x); vec3 out_ = vec3(r.x, 0, r.y) / max(far, 1e-3);
    if (tint.r < .021) {                                                                      // rubber
        if (abs(nl.y) > .5) {
            float s = px / c.z + .002, ring = bump(x, .770, .778, s) + bump(x, .905, .913, s), ribs = x > .915 ? .5 + .5 * cos(a * 150.0) : 0.0, name = x > .80 && x < .885 ? letters(a * 9.549297 + 512.0, (x - .81) / .065) : 0.0;
            float high = clamp(ring + name, 0.0, 1.0) * see; o.base = mix(vec3(.016, .016, .017), vec3(.034, .034, .036), high); o.base *= 1.0 - .35 * ribs * see * (1.0 - smoothstep(.0008, .003, px)); o.rough = mix(.80, .52, high); o.n += see * out_ * (bump(x, .765, .770, s) - bump(x, .778, .783, s) + bump(x, .900, .905, s) - bump(x, .913, .918, s)) * -.5;
        }
        o.base = mix(o.base, vec3(.058, .052, .044), .28 * smoothstep(.93, 1.0, x));          // dust of the road
    } else if (tint.r < .25 && tint.r > .15) { float cut = .5 + .5 * cos(far * 2600.0), fine = 1.0 - smoothstep(.0006, .002, px); o.base = mix(vec3(.17, .165, .16), vec3(.30, .30, .31), smoothstep(.25, .34, x)) * (1.0 - .22 * cut * fine); o.rough = .30; }   // the pads have polished the disc
    else if (tint.r > .4 && tint.r < .44) o.base *= mix(.72, 1.0, smoothstep(.15, .62, x)) * mix(1.0, .8, smoothstep(0.0, .4, .5 - abs(nl.y)));   // dust of the brakes where the wind does not reach
}
