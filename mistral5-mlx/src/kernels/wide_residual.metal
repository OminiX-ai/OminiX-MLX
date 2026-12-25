// Fused 3-stream Wide Residual Write + Read(s) + RMSNorm (matches wide_residual.py).
// Single-pass register-cached optimization: caches m1 (and m2) in registers for D <= 6144 (D=5632 -> 22 regs/thread!),
// cutting 3-stream DRAM reads in HALF across all 92 calls per forward pass!
// Template bools: DO_WRITE, DO_EXTRA, DO_READ2
// Grid: [256, T, 1], Threadgroup: [256, 1, 1]

uint tid = thread_position_in_threadgroup.x;
uint lane = tid & 31u;
uint sg = tid >> 5;
uint t = threadgroup_position_in_grid.y;
uint D = streams_shape[2];

float max_forget = params[0];
float eps1 = params[1];
float eps2 = params[2];

float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
float r0 = 1.0f, r1 = 1.0f, r2 = 1.0f;
if (DO_WRITE) {
    w0 = (1.0f / (1.0f + exp(-float(write_logit[0])))) * 2.0f;
    w1 = (1.0f / (1.0f + exp(-float(write_logit[1])))) * 2.0f;
    w2 = (1.0f / (1.0f + exp(-float(write_logit[2])))) * 2.0f;
    r0 = fma(1.0f / (1.0f + exp(float(retention_logit[0]))), -max_forget, 1.0f);
    r1 = fma(1.0f / (1.0f + exp(float(retention_logit[1]))), -max_forget, 1.0f);
    r2 = fma(1.0f / (1.0f + exp(float(retention_logit[2]))), -max_forget, 1.0f);
}

// Match wide_residual.py: factor = sigmoid(logit).to(bf16).to(f32)
float f1_0 = float(bfloat(1.0f / (1.0f + exp(-float(read_logit[0])))));
float f1_1 = float(bfloat(1.0f / (1.0f + exp(-float(read_logit[1])))));
float f1_2 = float(bfloat(1.0f / (1.0f + exp(-float(read_logit[2])))));

float f2_0 = 0.0f, f2_1 = 0.0f, f2_2 = 0.0f;
if (DO_READ2) {
    f2_0 = float(bfloat(1.0f / (1.0f + exp(-float(read_logit2[0])))));
    f2_1 = float(bfloat(1.0f / (1.0f + exp(-float(read_logit2[1])))));
    f2_2 = float(bfloat(1.0f / (1.0f + exp(-float(read_logit2[2])))));
}

uint row_off = t * 3u * D;
uint u_off = t * D;

float m1_reg[24];
float m2_reg[24];
bool use_reg = (D <= 6144u);

// Pass 1: optionally write new_streams, accumulate sum-of-squares for mix1 (and mix2)
float ss1 = 0.0f;
float ss2 = 0.0f;
uint idx = 0u;
for (uint d = tid; d < D; d += 256u) {
    float s0 = float(streams[row_off + d]);
    float s1 = float(streams[row_off + D + d]);
    float s2 = float(streams[row_off + 2u * D + d]);
    if (DO_WRITE) {
        float u = float(update[u_off + d]);
        if (DO_EXTRA) {
            u += float(extra_update[u_off + d]);
        }
        bfloat ns0 = bfloat(fma(u, w0, s0 * r0));
        bfloat ns1 = bfloat(fma(u, w1, s1 * r1));
        bfloat ns2 = bfloat(fma(u, w2, s2 * r2));
        new_streams[row_off + d]          = ns0;
        new_streams[row_off + D + d]      = ns1;
        new_streams[row_off + 2u * D + d] = ns2;
        s0 = float(ns0);
        s1 = float(ns1);
        s2 = float(ns2);
    }
    float m1 = float(bfloat(fma(f1_2, s2, fma(f1_1, s1, f1_0 * s0))));
    ss1 = fma(m1, m1, ss1);
    if (use_reg) m1_reg[idx] = m1;
    if (DO_READ2) {
        float m2 = float(bfloat(fma(f2_2, s2, fma(f2_1, s1, f2_0 * s0))));
        ss2 = fma(m2, m2, ss2);
        if (use_reg) m2_reg[idx] = m2;
    }
    idx += 1u;
}

threadgroup float smem1[8];
threadgroup float smem2[8];
ss1 = simd_sum(ss1);
if (lane == 0u) smem1[sg] = ss1;
if (DO_READ2) {
    ss2 = simd_sum(ss2);
    if (lane == 0u) smem2[sg] = ss2;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float tot1 = (lane < 8u) ? smem1[lane] : 0.0f;
tot1 = simd_sum(tot1);
float rstd1 = rsqrt(tot1 / float(D) + eps1);

float rstd2 = 0.0f;
if (DO_READ2) {
    float tot2 = (lane < 8u) ? smem2[lane] : 0.0f;
    tot2 = simd_sum(tot2);
    rstd2 = rsqrt(tot2 / float(D) + eps2);
}

// Pass 2: normalize directly from registers (zero DRAM re-read of streams!)
if (use_reg) {
    uint j = 0u;
    for (uint d = tid; d < D; d += 256u) {
        out1[u_off + d] = bfloat(m1_reg[j] * rstd1 * float(weight[d]));
        if (DO_READ2) {
            out2[u_off + d] = bfloat(m2_reg[j] * rstd2 * float(weight2[d]));
        }
        j += 1u;
    }
} else {
    for (uint d = tid; d < D; d += 256u) {
        float s0, s1, s2;
        if (DO_WRITE) {
            s0 = float(new_streams[row_off + d]);
            s1 = float(new_streams[row_off + D + d]);
            s2 = float(new_streams[row_off + 2u * D + d]);
        } else {
            s0 = float(streams[row_off + d]);
            s1 = float(streams[row_off + D + d]);
            s2 = float(streams[row_off + 2u * D + d]);
        }
        float m1 = float(bfloat(fma(f1_2, s2, fma(f1_1, s1, f1_0 * s0))));
        out1[u_off + d] = bfloat(m1 * rstd1 * float(weight[d]));
        if (DO_READ2) {
            float m2 = float(bfloat(fma(f2_2, s2, fma(f2_1, s1, f2_0 * s0))));
            out2[u_off + d] = bfloat(m2 * rstd2 * float(weight2[d]));
        }
    }
}
