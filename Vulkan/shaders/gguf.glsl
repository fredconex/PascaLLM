uint byteAt(uint o) { return (raw[o >> 2] >> ((o & 3u) * 8u)) & 255u; }
uint u16At(uint o) { return byteAt(o) | (byteAt(o + 1u) << 8); }
float h16(uint o) { return unpackHalf2x16(u16At(o)).x; }
int s8(uint v) { return int(v << 24) >> 24; }

const int KV[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

// scale and min (6 bits each) of sub-block j of a Q4_K / Q5_K super-block starting at s (12 bytes)
void scaleMin(uint s, uint j, out float sc, out float mn)
{
    if (j < 4u) {
        sc = float(byteAt(s + j) & 63u);
        mn = float(byteAt(s + j + 4u) & 63u);
    } else {
        sc = float((byteAt(s + j + 4u) & 15u) | ((byteAt(s + j - 4u) >> 6) << 4));
        mn = float((byteAt(s + j + 4u) >> 4) | ((byteAt(s + j) >> 6) << 4));
    }
}

// Decode four consecutive values from the original GGUF bytes.
// blk counts groups of 32. j selects one of the eight vec4 lanes.
vec4 readGGUF(uint offset, uint blk, uint j, uint type)
{
    vec4 v = vec4(0.0);
    uint l = 4u * j;
    {
        if (type == 0u) {
            uint b0 = offset + blk * 34u + 2u + l;
            float d = h16(offset + blk * 34u);
            for (uint k = 0u; k < 4u; k++) v[k] = d * float(s8(byteAt(b0 + k)));
        } else {
            uint sb = blk >> 3;
            uint g = blk & 7u;
            if (type == 1u || type == 2u) {
                uint b0 = offset + sb * (type == 1u ? 144u : 176u);
                float d = h16(b0), dm = h16(b0 + 2u);
                float sc, mn;
                scaleMin(b0 + 4u, g, sc, mn);
                uint c = g >> 1;
                bool hi = (g & 1u) != 0u;
                uint ql = b0 + (type == 1u ? 16u : 48u) + 32u * c + l;
                for (uint k = 0u; k < 4u; k++) {
                    uint q = byteAt(ql + k);
                    q = hi ? (q >> 4) : (q & 15u);
                    if (type == 2u) q += ((byteAt(b0 + 16u + l + k) >> (2u * c + (hi ? 1u : 0u))) & 1u) << 4;
                    v[k] = d * sc * float(q) - dm * mn;
                }
            } else if (type == 3u) {
                uint b0 = offset + sb * 210u;
                float d = h16(b0 + 208u);
                uint n = g >> 2, r = g & 3u;
                uint ql = b0 + 64u * n + ((r & 1u) != 0u ? 32u : 0u);
                uint qh = b0 + 128u + 32u * n;
                uint sc = b0 + 192u + 8u * n + 2u * r;
                for (uint k = 0u; k < 4u; k++) {
                    uint a = byteAt(ql + l + k);
                    a = (r >= 2u) ? (a >> 4) : (a & 15u);
                    uint h = (byteAt(qh + l + k) >> (2u * r)) & 3u;
                    v[k] = d * float(s8(byteAt(sc + ((l + k) >> 4)))) * float(int(a | (h << 4)) - 32);
                }
            } else {
                uint b0 = offset + sb * 136u;
                float d = h16(b0);
                uint sh = u16At(b0 + 2u);
                uint ls = ((byteAt(b0 + 4u + (g >> 1)) >> (4u * (g & 1u))) & 15u) | (((sh >> (2u * g)) & 3u) << 4);
                float dl = d * float(int(ls) - 32);
                bool hiNib = l >= 16u;
                uint q0 = b0 + 8u + 16u * g + (hiNib ? l - 16u : l);
                for (uint k = 0u; k < 4u; k++) {
                    uint q = byteAt(q0 + k);
                    v[k] = dl * float(KV[hiNib ? (q >> 4) : (q & 15u)]);
                }
            }
        }
    }
    return v;
}
