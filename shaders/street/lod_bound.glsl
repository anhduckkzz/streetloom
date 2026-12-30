// Finest mip level textureGrad can read with 16x anisotropy: never coarser than what the hardware picks. Checked on the GPU by --mip-probe.
float lod_of(float hi, float lo) { return log2(hi / clamp(ceil(hi / max(lo, 1e-20)), 1.0, 16.0)); }
float lod_bound(vec2 dx, vec2 dy, vec2 size) {
    vec2 a = dx * size, b = dy * size; float A = dot(a, a), B = dot(b, b), C = dot(a, b), mid = 0.5 * (A + B), r = sqrt(0.25 * (A - B) * (A - B) + C * C);
    float len = lod_of(sqrt(max(A, B)), sqrt(min(A, B))), axes = lod_of(sqrt(mid + r), sqrt(max(mid - r, 0.0)));   // edge lengths, true ellipse axes
    return min(len, axes) - 1.0 / 64.0;
}
