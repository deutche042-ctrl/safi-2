#include "gtcrn.h"

#include "gtcrn_weights.h"

#include <cmath>
#include <cstring>

namespace safi {
namespace {

inline float sigmoidf(float x) noexcept {
  return 1.0f / (1.0f + std::exp(-x));
}

inline float prelu(float x, float slope) noexcept {
  return x >= 0.0f ? x : slope * x;
}

/* SFE(kernel=3, stride=1, pad=1 along freq): [C, F] -> [C*3, F] */
void sfe3(const float* in, float* out, int C, int F) noexcept {
  // PyTorch Unfold(1, 3) orders channels as (c, k) -> c*3 + k
  for (int c = 0; c < C; ++c) {
    const float* ic = in + c * F;
    for (int k = 0; k < 3; ++k) {
      float* oc = out + (c * 3 + k) * F;
      const int shift = k - 1;
      for (int f = 0; f < F; ++f) {
        const int src_f = f + shift;
        oc[f] = (src_f >= 0 && src_f < F) ? ic[src_f] : 0.0f;
      }
    }
  }
}

/* Conv2d(k=(1,5), stride=(1,2), pad=(0,2), groups=G): [C_in, F_in] -> [C_out, F_out] */
void conv1x5_s2(const float* in, float* out, const float* w, const float* b,
                const float* prelu_slope, int C_in, int C_out, int F_in,
                int F_out, int groups) noexcept {
  const int cin_g = C_in / groups;
  const int cout_g = C_out / groups;
  for (int g = 0; g < groups; ++g) {
    for (int co = 0; co < cout_g; ++co) {
      const int oc = g * cout_g + co;
      const float bias = b[oc];
      const float slope = prelu_slope[0];
      float* out_row = out + oc * F_out;
      for (int fo = 0; fo < F_out; ++fo) {
        float acc = bias;
        const int f_base = fo * 2 - 2;
        for (int ci = 0; ci < cin_g; ++ci) {
          const int ic = g * cin_g + ci;
          const float* in_row = in + ic * F_in;
          const float* w_row = w + ((oc * cin_g + ci) * 5);
          for (int k = 0; k < 5; ++k) {
            const int fi = f_base + k;
            if (fi >= 0 && fi < F_in) {
              acc += in_row[fi] * w_row[k];
            }
          }
        }
        out_row[fo] = prelu(acc, slope);
      }
    }
  }
}

/* ConvTranspose2d(k=(1,5), stride=(1,2), pad=(0,2), groups=G): [C_in, F_in] -> [C_out, F_out] */
void deconv1x5_s2(const float* in, float* out, const float* w, const float* b,
                  const float* prelu_slope, bool use_tanh, int C_in, int C_out,
                  int F_in, int F_out, int groups) noexcept {
  const int cin_g = C_in / groups;
  const int cout_g = C_out / groups;
  for (int c = 0; c < C_out; ++c) {
    const float bias = b[c];
    float* out_row = out + c * F_out;
    for (int f = 0; f < F_out; ++f) {
      out_row[f] = bias;
    }
  }
  for (int g = 0; g < groups; ++g) {
    for (int ci = 0; ci < cin_g; ++ci) {
      const int ic = g * cin_g + ci;
      const float* in_row = in + ic * F_in;
      for (int co = 0; co < cout_g; ++co) {
        const int oc = g * cout_g + co;
        float* out_row = out + oc * F_out;
        const float* w_row = w + ((ic * cout_g + co) * 5);
        for (int fi = 0; fi < F_in; ++fi) {
          const float x = in_row[fi];
          const int f_base = fi * 2 - 2;
          for (int k = 0; k < 5; ++k) {
            const int fo = f_base + k;
            if (fo >= 0 && fo < F_out) {
              out_row[fo] += x * w_row[k];
            }
          }
        }
      }
    }
  }
  for (int c = 0; c < C_out; ++c) {
    float* out_row = out + c * F_out;
    if (use_tanh) {
      for (int f = 0; f < F_out; ++f) {
        out_row[f] = std::tanh(out_row[f]);
      }
    } else {
      const float slope = prelu_slope[0];
      for (int f = 0; f < F_out; ++f) {
        out_row[f] = prelu(out_row[f], slope);
      }
    }
  }
}

/* Pointwise 1x1 Conv2d: [C_in, F] -> [C_out, F] */
void conv1x1(const float* in, float* out, const float* w, const float* b,
             const float* prelu_slope, int C_in, int C_out, int F) noexcept {
  for (int oc = 0; oc < C_out; ++oc) {
    const float bias = b[oc];
    const float* w_row = w + oc * C_in;
    float* out_row = out + oc * F;
    for (int f = 0; f < F; ++f) {
      float acc = bias;
      for (int ic = 0; ic < C_in; ++ic) {
        acc += in[ic * F + f] * w_row[ic];
      }
      out_row[f] = prelu_slope ? prelu(acc, prelu_slope[0]) : acc;
    }
  }
}

/* Pointwise 1x1 ConvTranspose2d (weight [C_in, C_out]): [C_in, F] -> [C_out, F] */
void conv1x1_t(const float* in, float* out, const float* w, const float* b,
               const float* prelu_slope, int C_in, int C_out, int F) noexcept {
  for (int oc = 0; oc < C_out; ++oc) {
    const float bias = b[oc];
    float* out_row = out + oc * F;
    for (int f = 0; f < F; ++f) {
      float acc = bias;
      for (int ic = 0; ic < C_in; ++ic) {
        acc += in[ic * F + f] * w[ic * C_out + oc];
      }
      out_row[f] = prelu_slope ? prelu(acc, prelu_slope[0]) : acc;
    }
  }
}

/*
 * Causal depthwise 3x3 Conv2d with dilation=(dT, 1), pad=(0, 1) along F.
 * cache layout: [C, cache_T, F] where cache_T = 2 * dT.
 * w layout: [C, 3, 3] (for StreamConv2d AND StreamConvTranspose2d v2).
 */
void stream_dw_conv3x3(const float* in, float* out, float* cache,
                       const float* w, const float* b, float slope,
                       int C, int F, int dT, bool is_deconv) noexcept {
  const int cache_T = 2 * dT;
  for (int c = 0; c < C; ++c) {
    float* c_cache = cache + c * cache_T * F;
    const float* c_in = in + c * F;
    float* c_out = out + c * F;
    const float* wc = w + c * 9;
    const float bias = b[c];

    // Time taps: t0 = cache[0], t1 = cache[dT], t2 = c_in
    const float* row0 = c_cache;
    const float* row1 = c_cache + dT * F;
    const float* row2 = c_in;

    for (int f = 0; f < F; ++f) {
      float acc = bias;
      for (int kf = 0; kf < 3; ++kf) {
        const int fi = f + kf - 1;
        if (fi >= 0 && fi < F) {
          if (is_deconv) {
            acc += row0[fi] * wc[2 * 3 + (2 - kf)];
            acc += row1[fi] * wc[1 * 3 + (2 - kf)];
            acc += row2[fi] * wc[0 * 3 + (2 - kf)];
          } else {
            acc += row0[fi] * wc[0 * 3 + kf];
            acc += row1[fi] * wc[1 * 3 + kf];
            acc += row2[fi] * wc[2 * 3 + kf];
          }
        }
      }
      c_out[f] = prelu(acc, slope);
    }

    // Shift cache left by 1 frame and append c_in
    if (cache_T > 1) {
      std::memmove(c_cache, c_cache + F,
                   static_cast<size_t>(cache_T - 1) * F * sizeof(float));
    }
    std::memcpy(c_cache + (cache_T - 1) * F, c_in,
                static_cast<size_t>(F) * sizeof(float));
  }
}

/* Single-step ONNX GRU (linear_before_reset=1, gate order z, r, h) */
void gru_step(const float* x, float* h, const float* W, const float* R,
              const float* B, int I, int H) noexcept {
  const float* Wb = B;
  const float* Rb = B + 3 * H;
  float h_new[16];
  for (int j = 0; j < H; ++j) {
    // z gate (index j), r gate (index H+j), n gate (index 2*H+j)
    float wz = Wb[j], rz = Rb[j];
    float wr = Wb[H + j], rr = Rb[H + j];
    float wn = Wb[2 * H + j], rn = Rb[2 * H + j];
    const float* Wz = W + j * I;
    const float* Wr = W + (H + j) * I;
    const float* Wn = W + (2 * H + j) * I;
    const float* Rz = R + j * H;
    const float* Rr = R + (H + j) * H;
    const float* Rn = R + (2 * H + j) * H;
    for (int i = 0; i < I; ++i) {
      const float xi = x[i];
      wz += Wz[i] * xi;
      wr += Wr[i] * xi;
      wn += Wn[i] * xi;
    }
    for (int i = 0; i < H; ++i) {
      const float hi = h[i];
      rz += Rz[i] * hi;
      rr += Rr[i] * hi;
      rn += Rn[i] * hi;
    }
    const float z = sigmoidf(wz + rz);
    const float r = sigmoidf(wr + rr);
    const float n = std::tanh(wn + r * rn);
    h_new[j] = (1.0f - z) * n + z * h[j];
  }
  std::memcpy(h, h_new, static_cast<size_t>(H) * sizeof(float));
}

/* StreamTRA on [8, F]: mean(x^2, F) -> GRU(8->16) -> FC(16->8) -> Sigmoid -> scale */
void stream_tra(float* x, float* tra_h, const float* W, const float* R,
                const float* B, const float* fc_w, const float* fc_b,
                int F) noexcept {
  float zt[8];
  for (int c = 0; c < 8; ++c) {
    const float* xc = x + c * F;
    float s = 0.0f;
    for (int f = 0; f < F; ++f) {
      s += xc[f] * xc[f];
    }
    zt[c] = s / static_cast<float>(F);
  }
  gru_step(zt, tra_h, W, R, B, 8, 16);
  for (int c = 0; c < 8; ++c) {
    float acc = fc_b[c];
    const float* wr = fc_w + c * 16;
    for (int j = 0; j < 16; ++j) {
      acc += wr[j] * tra_h[j];
    }
    const float att = sigmoidf(acc);
    float* xc = x + c * F;
    for (int f = 0; f < F; ++f) {
      xc[f] *= att;
    }
  }
}

/* StreamGTConvBlock: x [16, F] -> out [16, F] */
void gt_conv_block(const float* x, float* out, float* conv_cache, float* tra_h,
                   const float* pc1_w, const float* pc1_b, float pc1_p,
                   const float* dc_w, const float* dc_b, float dc_p,
                   const float* pc2_w, const float* pc2_b,
                   const float* tra_w, const float* tra_r, const float* tra_b,
                   const float* tra_fc_w, const float* tra_fc_b,
                   int F, int dT, bool is_deconv) noexcept {
  const float* x1 = x;
  const float* x2 = x + 8 * F;
  float sfe_out[24 * Gtcrn::kFreqBottleneck];
  float h1[16 * Gtcrn::kFreqBottleneck];
  float h2[16 * Gtcrn::kFreqBottleneck];
  float h3[8 * Gtcrn::kFreqBottleneck];

  sfe3(x1, sfe_out, 8, F);
  if (is_deconv) {
    conv1x1_t(sfe_out, h1, pc1_w, pc1_b, &pc1_p, 24, 16, F);
  } else {
    conv1x1(sfe_out, h1, pc1_w, pc1_b, &pc1_p, 24, 16, F);
  }
  stream_dw_conv3x3(h1, h2, conv_cache, dc_w, dc_b, dc_p, 16, F, dT, is_deconv);
  if (is_deconv) {
    conv1x1_t(h2, h3, pc2_w, pc2_b, nullptr, 16, 8, F);
  } else {
    conv1x1(h2, h3, pc2_w, pc2_b, nullptr, 16, 8, F);
  }
  stream_tra(h3, tra_h, tra_w, tra_r, tra_b, tra_fc_w, tra_fc_b, F);

  // Channel shuffle: interleave h3[0..7] and x2[0..7]
  for (int c = 0; c < 8; ++c) {
    std::memcpy(out + (2 * c) * F, h3 + c * F, static_cast<size_t>(F) * sizeof(float));
    std::memcpy(out + (2 * c + 1) * F, x2 + c * F, static_cast<size_t>(F) * sizeof(float));
  }
}

/* DPGRNN: x [16, 33] -> out [16, 33] */
void dpgrnn(const float* x, float* out, float* inter_h,
            const float* intra_w1, const float* intra_r1, const float* intra_b1,
            const float* intra_w2, const float* intra_r2, const float* intra_b2,
            const float* intra_fc_w, const float* intra_fc_b,
            const float* intra_ln_w, const float* intra_ln_b,
            const float* inter_w1, const float* inter_r1, const float* inter_b1,
            const float* inter_w2, const float* inter_r2, const float* inter_b2,
            const float* inter_fc_w, const float* inter_fc_b,
            const float* inter_ln_w, const float* inter_ln_b) noexcept {
  constexpr int F = Gtcrn::kFreqBottleneck;
  // Transpose [16, 33] -> [33, 16]
  float xt[F * 16];
  for (int f = 0; f < F; ++f) {
    for (int c = 0; c < 16; ++c) {
      xt[f * 16 + c] = x[c * F + f];
    }
  }

  // Intra bi-GRU (2 groups of 8 -> 4 per direction)
  float intra_rnn_out[F * 16];
  float hf1[4] = {}, hb1[4] = {}, hf2[4] = {}, hb2[4] = {};
  for (int f = 0; f < F; ++f) {
    const int fb = F - 1 - f;
    gru_step(xt + f * 16, hf1, intra_w1, intra_r1, intra_b1, 8, 4);
    gru_step(xt + fb * 16, hb1, intra_w1 + 12 * 8, intra_r1 + 12 * 4, intra_b1 + 24, 8, 4);
    gru_step(xt + f * 16 + 8, hf2, intra_w2, intra_r2, intra_b2, 8, 4);
    gru_step(xt + fb * 16 + 8, hb2, intra_w2 + 12 * 8, intra_r2 + 12 * 4, intra_b2 + 24, 8, 4);
    std::memcpy(intra_rnn_out + f * 16, hf1, 4 * sizeof(float));
    std::memcpy(intra_rnn_out + fb * 16 + 4, hb1, 4 * sizeof(float));
    std::memcpy(intra_rnn_out + f * 16 + 8, hf2, 4 * sizeof(float));
    std::memcpy(intra_rnn_out + fb * 16 + 12, hb2, 4 * sizeof(float));
  }

  // Intra FC + LayerNorm((33, 16)) + residual
  float intra_out[F * 16];
  float fc_all[F * 16];
  float mean = 0.0f;
  for (int f = 0; f < F; ++f) {
    const float* xr = intra_rnn_out + f * 16;
    for (int o = 0; o < 16; ++o) {
      float acc = intra_fc_b[o];
      const float* wr = intra_fc_w + o * 16;
      for (int i = 0; i < 16; ++i) acc += wr[i] * xr[i];
      fc_all[f * 16 + o] = acc;
      mean += acc;
    }
  }
  mean /= static_cast<float>(F * 16);
  float var = 0.0f;
  for (int idx = 0; idx < F * 16; ++idx) {
    const float d = fc_all[idx] - mean;
    var += d * d;
  }
  float inv_std = 1.0f / std::sqrt(var / static_cast<float>(F * 16) + 1e-8f);
  for (int idx = 0; idx < F * 16; ++idx) {
    const float normed = (fc_all[idx] - mean) * inv_std * intra_ln_w[idx] + intra_ln_b[idx];
    intra_out[idx] = xt[idx] + normed;
  }

  // Inter uni-GRU (2 groups of 8 -> 8), state inter_h [33, 16]
  mean = 0.0f;
  for (int f = 0; f < F; ++f) {
    float* ih = inter_h + f * 16;
    gru_step(intra_out + f * 16, ih, inter_w1, inter_r1, inter_b1, 8, 8);
    gru_step(intra_out + f * 16 + 8, ih + 8, inter_w2, inter_r2, inter_b2, 8, 8);
    for (int o = 0; o < 16; ++o) {
      float acc = inter_fc_b[o];
      const float* wr = inter_fc_w + o * 16;
      for (int i = 0; i < 16; ++i) acc += wr[i] * ih[i];
      fc_all[f * 16 + o] = acc;
      mean += acc;
    }
  }
  mean /= static_cast<float>(F * 16);
  var = 0.0f;
  for (int idx = 0; idx < F * 16; ++idx) {
    const float d = fc_all[idx] - mean;
    var += d * d;
  }
  inv_std = 1.0f / std::sqrt(var / static_cast<float>(F * 16) + 1e-8f);
  for (int f = 0; f < F; ++f) {
    for (int o = 0; o < 16; ++o) {
      const int idx = f * 16 + o;
      const float normed = (fc_all[idx] - mean) * inv_std * inter_ln_w[idx] + inter_ln_b[idx];
      out[o * F + f] = intra_out[idx] + normed;
    }
  }
}

}  // namespace

void Gtcrn::reset() noexcept {
  std::memset(en_conv_cache, 0, sizeof(en_conv_cache));
  std::memset(de_conv_cache, 0, sizeof(de_conv_cache));
  std::memset(en_tra_cache, 0, sizeof(en_tra_cache));
  std::memset(de_tra_cache, 0, sizeof(de_tra_cache));
  std::memset(inter_cache, 0, sizeof(inter_cache));
}

void Gtcrn::step(const float* spec_re, const float* spec_im, float* out_re,
                 float* out_im) noexcept {
  using namespace gtcrn_w;

  // 1. ERB compression: [3, 257] -> [3, 129]
  float feat_erb[3 * kErbBins];
  for (int f = 0; f < kLowBins; ++f) {
    const float re = spec_re[f];
    const float im = spec_im[f];
    feat_erb[0 * kErbBins + f] = std::sqrt(re * re + im * im + 1e-12f);
    feat_erb[1 * kErbBins + f] = re;
    feat_erb[2 * kErbBins + f] = im;
  }
  float high_mag[kBins - kLowBins];
  for (int i = 0; i < kBins - kLowBins; ++i) {
    const float re = spec_re[kLowBins + i];
    const float im = spec_im[kLowBins + i];
    high_mag[i] = std::sqrt(re * re + im * im + 1e-12f);
  }
  for (int o = 0; o < kHighBins; ++o) {
    const float* er = erb_fc + o * (kBins - kLowBins);
    float sm = 0.0f, sr = 0.0f, si = 0.0f;
    for (int i = 0; i < kBins - kLowBins; ++i) {
      const float w = er[i];
      sm += high_mag[i] * w;
      sr += spec_re[kLowBins + i] * w;
      si += spec_im[kLowBins + i] * w;
    }
    feat_erb[0 * kErbBins + kLowBins + o] = sm;
    feat_erb[1 * kErbBins + kLowBins + o] = sr;
    feat_erb[2 * kErbBins + kLowBins + o] = si;
  }

  // 2. SFE(3): [3, 129] -> [9, 129]
  float sfe_in[9 * kErbBins];
  sfe3(feat_erb, sfe_in, 3, kErbBins);

  // 3. Encoder
  float en0[16 * 65];
  float en1[16 * 33];
  float en2[16 * 33];
  float en3[16 * 33];
  float en4[16 * 33];

  conv1x5_s2(sfe_in, en0, en0_w, en0_b, en0_prelu, 9, 16, kErbBins, 65, 1);
  conv1x5_s2(en0, en1, en1_w, en1_b, en1_prelu, 16, 16, 65, 33, 2);

  gt_conv_block(en1, en2, en_conv_cache, en_tra_cache,
                en2_pc1_w, en2_pc1_b, en2_pc1_p[0],
                en2_dc_w, en2_dc_b, en2_dc_p[0],
                en2_pc2_w, en2_pc2_b,
                en2_tra_w, en2_tra_r, en2_tra_b, en2_tra_fc_w, en2_tra_fc_b,
                33, 1, false);
  gt_conv_block(en2, en3, en_conv_cache + 16 * 2 * 33, en_tra_cache + 16,
                en3_pc1_w, en3_pc1_b, en3_pc1_p[0],
                en3_dc_w, en3_dc_b, en3_dc_p[0],
                en3_pc2_w, en3_pc2_b,
                en3_tra_w, en3_tra_r, en3_tra_b, en3_tra_fc_w, en3_tra_fc_b,
                33, 2, false);
  gt_conv_block(en3, en4, en_conv_cache + 16 * 6 * 33, en_tra_cache + 32,
                en4_pc1_w, en4_pc1_b, en4_pc1_p[0],
                en4_dc_w, en4_dc_b, en4_dc_p[0],
                en4_pc2_w, en4_pc2_b,
                en4_tra_w, en4_tra_r, en4_tra_b, en4_tra_fc_w, en4_tra_fc_b,
                33, 5, false);

  // 4. DPGRNN x 2
  float dp1_out[16 * 33];
  float dp2_out[16 * 33];
  dpgrnn(en4, dp1_out, inter_cache,
         dp1_intra_w1, dp1_intra_r1, dp1_intra_b1,
         dp1_intra_w2, dp1_intra_r2, dp1_intra_b2,
         dp1_intra_fc_w, dp1_intra_fc_b, dp1_intra_ln_w, dp1_intra_ln_b,
         dp1_inter_w1, dp1_inter_r1, dp1_inter_b1,
         dp1_inter_w2, dp1_inter_r2, dp1_inter_b2,
         dp1_inter_fc_w, dp1_inter_fc_b, dp1_inter_ln_w, dp1_inter_ln_b);
  dpgrnn(dp1_out, dp2_out, inter_cache + 33 * 16,
         dp2_intra_w1, dp2_intra_r1, dp2_intra_b1,
         dp2_intra_w2, dp2_intra_r2, dp2_intra_b2,
         dp2_intra_fc_w, dp2_intra_fc_b, dp2_intra_ln_w, dp2_intra_ln_b,
         dp2_inter_w1, dp2_inter_r1, dp2_inter_b1,
         dp2_inter_w2, dp2_inter_r2, dp2_inter_b2,
         dp2_inter_fc_w, dp2_inter_fc_b, dp2_inter_ln_w, dp2_inter_ln_b);

  // 5. Decoder with skip connections
  float de_in[16 * 65];
  float de0[16 * 33];
  float de1[16 * 33];
  float de2[16 * 33];
  float de3[16 * 65];
  float m_erb[2 * kErbBins];

  for (int i = 0; i < 16 * 33; ++i) de_in[i] = dp2_out[i] + en4[i];
  gt_conv_block(de_in, de0, de_conv_cache + 16 * 6 * 33, de_tra_cache,
                de0_pc1_w, de0_pc1_b, de0_pc1_p[0],
                de0_dc_w, de0_dc_b, de0_dc_p[0],
                de0_pc2_w, de0_pc2_b,
                de0_tra_w, de0_tra_r, de0_tra_b, de0_tra_fc_w, de0_tra_fc_b,
                33, 5, true);

  for (int i = 0; i < 16 * 33; ++i) de_in[i] = de0[i] + en3[i];
  gt_conv_block(de_in, de1, de_conv_cache + 16 * 2 * 33, de_tra_cache + 16,
                de1_pc1_w, de1_pc1_b, de1_pc1_p[0],
                de1_dc_w, de1_dc_b, de1_dc_p[0],
                de1_pc2_w, de1_pc2_b,
                de1_tra_w, de1_tra_r, de1_tra_b, de1_tra_fc_w, de1_tra_fc_b,
                33, 2, true);

  for (int i = 0; i < 16 * 33; ++i) de_in[i] = de1[i] + en2[i];
  gt_conv_block(de_in, de2, de_conv_cache, de_tra_cache + 32,
                de2_pc1_w, de2_pc1_b, de2_pc1_p[0],
                de2_dc_w, de2_dc_b, de2_dc_p[0],
                de2_pc2_w, de2_pc2_b,
                de2_tra_w, de2_tra_r, de2_tra_b, de2_tra_fc_w, de2_tra_fc_b,
                33, 1, true);

  for (int i = 0; i < 16 * 33; ++i) de_in[i] = de2[i] + en1[i];
  deconv1x5_s2(de_in, de3, de3_w, de3_b, de3_prelu, false, 16, 16, 33, 65, 2);

  for (int i = 0; i < 16 * 65; ++i) de_in[i] = de3[i] + en0[i];
  deconv1x5_s2(de_in, m_erb, de4_w, de4_b, nullptr, true, 16, 2, 65, kErbBins, 1);

  // 6. IERB expansion + Complex Ratio Mask
  for (int f = 0; f < kLowBins; ++f) {
    const float mr = m_erb[0 * kErbBins + f];
    const float mi = m_erb[1 * kErbBins + f];
    const float sr = spec_re[f];
    const float si = spec_im[f];
    out_re[f] = sr * mr - si * mi;
    out_im[f] = si * mr + sr * mi;
  }
  for (int i = 0; i < kBins - kLowBins; ++i) {
    const float* wr = ierb_fc + i * kHighBins;
    float mr = 0.0f, mi = 0.0f;
    for (int j = 0; j < kHighBins; ++j) {
      const float w = wr[j];
      mr += m_erb[0 * kErbBins + kLowBins + j] * w;
      mi += m_erb[1 * kErbBins + kLowBins + j] * w;
    }
    const int f = kLowBins + i;
    const float sr = spec_re[f];
    const float si = spec_im[f];
    out_re[f] = sr * mr - si * mi;
    out_im[f] = si * mr + sr * mi;
  }
}

}  // namespace safi
