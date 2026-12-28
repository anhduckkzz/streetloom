// Which visible instance owns cluster k (offsets are an exclusive prefix sum).
uint owner(Globals g, uint k) {
    uint lo = 0, hi = min(g.args.v[0].n, g.cap_inst);
    while (hi - lo > 1) { uint m = (lo + hi) >> 1; if (g.cl_offsets.v[m] <= k) lo = m; else hi = m; }
    return lo;
}
