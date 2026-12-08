/*
 * Pure DSP kernels for the Q-DSP chain (docs/06-dsp-chain.md).
 * Header-only and allocation-free so tests can exercise them directly.
 */
#ifndef SAFI_KERNELS_H
#define SAFI_KERNELS_H

#include <cmath>

namespace safi {

constexpr int kFftSize = 1024;
constexpr int kHopSize = 256;
constexpr int kBins = kFftSize / 2 + 1;
constexpr int kLatencyFrames = kFftSize;
constexpr int kFrameHistory = 31;
constexpr int kMedianSpan = 31;
/* Long-window background estimate (repeating/sustained music bed). */
constexpr int kBgLen = 56;    /* stored frames */
constexpr int kBgDecim = 4;   /* push one frame every N hops (~1.2 s window) */
constexpr float kPi = 3.14159265358979323846f;
constexpr float kEps = 1e-12f;
constexpr float kSynthesisScale = 1.0f / (2.0f * static_cast<float>(kFftSize));

inline float clampf(float value, float low, float high) noexcept {
  if (value < low) {
    return low;
  }
  if (value > high) {
    return high;
  }
  return value;
}

/*
 * Median of up to 31 values via Hoare quickselect on a stack copy.
 * Exact (no approximation), ~2-3x fewer comparisons than insertion sort in
 * the HPSS hot path.
 */
inline float median_values(const float* values, int count) noexcept {
  if (count <= 0) {
    return 0.0f;
  }
  const int n = count > kMedianSpan ? kMedianSpan : count;
  const int target = n / 2;
  float tmp[kMedianSpan];
  for (int i = 0; i < n; ++i) {
    tmp[i] = values[i];
  }

  int low = 0;
  int high = n - 1;
  while (low < high) {
    const float pivot = tmp[(low + high) / 2];
    int i = low;
    int j = high;
    while (i <= j) {
      while (tmp[i] < pivot) {
        ++i;
      }
      while (tmp[j] > pivot) {
        --j;
      }
      if (i <= j) {
        const float swap = tmp[i];
        tmp[i] = tmp[j];
        tmp[j] = swap;
        ++i;
        --j;
      }
    }
    if (target <= j) {
      high = j;
    } else if (target >= i) {
      low = i;
    } else {
      break;
    }
  }
  return tmp[target];
}

/*
 * Percentile of up to kBgLen values (background/music bed estimate).
 * Same quickselect scheme as median_values but without the 31-value cap.
 */
inline float percentile_n(const float* values, int count,
                          float percentile) noexcept {
  if (count <= 0) {
    return 0.0f;
  }
  const int n = count > kBgLen ? kBgLen : count;
  const float p = clampf(percentile, 0.0f, 1.0f);
  const int target = static_cast<int>(p * static_cast<float>(n - 1) + 0.5f);
  float tmp[kBgLen];
  for (int i = 0; i < n; ++i) {
    tmp[i] = values[i];
  }
  int low = 0;
  int high = n - 1;
  while (low < high) {
    const float pivot = tmp[(low + high) / 2];
    int i = low;
    int j = high;
    while (i <= j) {
      while (tmp[i] < pivot) {
        ++i;
      }
      while (tmp[j] > pivot) {
        --j;
      }
      if (i <= j) {
        const float swap = tmp[i];
        tmp[i] = tmp[j];
        tmp[j] = swap;
        ++i;
        --j;
      }
    }
    if (target <= j) {
      high = j;
    } else if (target >= i) {
      low = i;
    } else {
      break;
    }
  }
  return tmp[target];
}

/* Exact median of up to kBgLen values. */
inline float median_n(const float* values, int count) noexcept {
  return percentile_n(values, count, 0.5f);
}

/*
 * How aggressively to remove music at a frequency (0..1) before profiling.
 * Bass/kick gets the most; 2-8 kHz is held back to protect consonants.
 */
inline float music_weight(float hz, float scale) noexcept {
  constexpr float kPoints[8] = {0.0f, 120.0f, 500.0f, 2000.0f,
                                6000.0f, 9000.0f, 12000.0f, 24000.0f};
  constexpr float kWeights[8] = {0.95f, 0.90f, 0.80f, 0.58f,
                                 0.40f, 0.33f, 0.22f, 0.15f};
  float w = kWeights[7];
  if (hz <= kPoints[0]) {
    w = kWeights[0];
  } else {
    for (int i = 1; i < 8; ++i) {
      if (hz <= kPoints[i]) {
        const float span = kPoints[i] - kPoints[i - 1];
        const float t = span > 0.0f ? (hz - kPoints[i - 1]) / span : 0.0f;
        w = kWeights[i - 1] + t * (kWeights[i] - kWeights[i - 1]);
        break;
      }
    }
  }
  const float scaled = w * scale;
  return scaled > 0.98f ? 0.98f : (scaled < 0.0f ? 0.0f : scaled);
}

/*
 * Wiener suppression strength gamma per frequency for keep = V^2/(V^2+(g*B)^2).
 * Larger gamma removes more music; bass is safest to remove, the consonant
 * band (2-8 kHz) is held back to protect speech.
 */
inline float music_gamma(float hz, float scale) noexcept {
  constexpr float kPoints[8] = {0.0f,    120.0f, 500.0f,  2000.0f,
                                6000.0f, 9000.0f, 12000.0f, 24000.0f};
  constexpr float kGamma[8] = {3.5f, 3.3f, 2.8f, 2.2f, 2.0f, 1.9f, 1.7f, 1.5f};
  float value = kGamma[7];
  if (hz <= kPoints[0]) {
    value = kGamma[0];
  } else {
    for (int i = 1; i < 8; ++i) {
      if (hz <= kPoints[i]) {
        const float span = kPoints[i] - kPoints[i - 1];
        const float t = span > 0.0f ? (hz - kPoints[i - 1]) / span : 0.0f;
        value = kGamma[i - 1] + t * (kGamma[i] - kGamma[i - 1]);
        break;
      }
    }
  }
  const float scaled = value * scale;
  return scaled < 0.5f ? 0.5f : (scaled > 8.0f ? 8.0f : scaled);
}

/* Percussive-removal weight: drums dominate low/mid, less so up high. */
inline float percussive_weight(float hz) noexcept {
  constexpr float kPoints[7] = {0.0f, 300.0f, 800.0f, 2000.0f,
                                4000.0f, 7000.0f, 24000.0f};
  constexpr float kWeights[7] = {1.0f, 1.0f, 0.75f, 0.5f, 0.42f, 0.28f, 0.22f};
  float w = kWeights[6];
  if (hz <= kPoints[0]) {
    w = kWeights[0];
  } else {
    for (int i = 1; i < 7; ++i) {
      if (hz <= kPoints[i]) {
        const float span = kPoints[i] - kPoints[i - 1];
        const float t = span > 0.0f ? (hz - kPoints[i - 1]) / span : 0.0f;
        w = kWeights[i - 1] + t * (kWeights[i] - kWeights[i - 1]);
        break;
      }
    }
  }
  return w;
}

/* Center mask: pan gaussian * magnitude coherence^gamma * phase term^eta. */
inline float center_mask(float pan, float coherence, float phase) noexcept {
  constexpr float kSigmaPan = 0.30f;
  constexpr float kGamma = 1.5f;
  constexpr float kEta = 0.75f;
  const float p = pan / kSigmaPan;
  const float c = clampf(coherence, 0.0f, 1.0f);
  const float r = clampf(phase, -1.0f, 1.0f);
  const float phase_term = 0.5f * (1.0f + (r > 0.0f ? r : 0.0f));
  return std::exp(-p * p) * std::pow(c, kGamma) * std::pow(phase_term, kEta);
}

/* Vocal band prior used by the compact Q-VOCAL mask (0..1). */
inline float vocal_band_prior(float hz) noexcept {
  constexpr float kPoints[9] = {0.0f, 80.0f, 150.0f, 300.0f, 3400.0f,
                                5000.0f, 8000.0f, 12000.0f, 24000.0f};
  constexpr float kValues[9] = {0.25f, 0.70f, 0.95f, 1.0f, 1.0f,
                                0.90f, 0.75f, 0.45f, 0.20f};
  if (hz <= kPoints[0]) {
    return kValues[0];
  }
  for (int i = 1; i < 9; ++i) {
    if (hz <= kPoints[i]) {
      const float span = kPoints[i] - kPoints[i - 1];
      const float t = span > 0.0f ? (hz - kPoints[i - 1]) / span : 0.0f;
      return kValues[i - 1] + t * (kValues[i] - kValues[i - 1]);
    }
  }
  return kValues[8];
}

/* Side attenuation by band (docs/06-dsp-chain.md). */
inline float side_gain(float hz) noexcept {
  struct Point {
    float hz;
    float gain;
  };
  constexpr Point kTable[] = {
      {0.0f, 0.55f},     {120.0f, 0.55f},  {150.0f, 0.12f},
      {5000.0f, 0.12f},  {6000.0f, 0.40f}, {8000.0f, 0.40f},
      {10000.0f, 0.80f}, {96000.0f, 0.80f}};
  constexpr int kPoints = 8;
  if (hz <= kTable[0].hz) {
    return kTable[0].gain;
  }
  for (int i = 1; i < kPoints; ++i) {
    if (hz <= kTable[i].hz) {
      const float span = kTable[i].hz - kTable[i - 1].hz;
      const float t = span > 0.0f ? (hz - kTable[i - 1].hz) / span : 0.0f;
      return kTable[i - 1].gain + t * (kTable[i].gain - kTable[i - 1].gain);
    }
  }
  return kTable[kPoints - 1].gain;
}

/* Wiener gain with a floor. */
inline float wiener_gain(float magnitude, float noise, float floor_gain) noexcept {
  const float noise_power = noise * noise + kEps;
  float xi = (magnitude * magnitude) / noise_power - 1.0f;
  if (xi < 0.0f) {
    xi = 0.0f;
  }
  const float gain = xi / (1.0f + xi);
  return gain < floor_gain ? floor_gain : gain;
}

/* HPSS harmonic mask. */
inline float hpss_mask(float harmonic, float percussive) noexcept {
  const float h2 = harmonic * harmonic;
  const float p = 1.5f * percussive;
  const float p2 = p * p;
  return h2 / (h2 + p2 + kEps);
}

/*
 * Music-likelihood score in [0, 1] from frame features the Q-DSP chain
 * already computes. All ratios are energy fractions.
 *  - bed_ratio: how much of the frame matches the long-window music bed
 *  - low_ratio: bass energy (music carries more low end than speech)
 *  - side_ratio: stereo width (music is usually wider than a voice)
 *  - harmonic_ratio: tonal/harmonic energy
 *  - presence: modulation-based speech evidence (lowers music likelihood)
 */
inline float music_probability(float presence, float bed_ratio, float low_ratio,
                               float side_ratio, float harmonic_ratio) noexcept {
  const float x = -0.6f + 2.2f * bed_ratio + 1.3f * low_ratio +
                  0.9f * side_ratio + 0.7f * harmonic_ratio - 1.8f * presence;
  return 1.0f / (1.0f + std::exp(-x));
}

/* Positive spectral flux, normalized by the current frame magnitude sum (scale-invariant). */
inline float spectral_flux(const float* previous, const float* current, int bins,
                           float /*unused_energy*/) noexcept {
  float flux = 0.0f;
  float mag_sum = 0.0f;
  for (int k = 0; k < bins; ++k) {
    const float cur = current[k];
    mag_sum += cur;
    const float diff = cur - previous[k];
    if (diff > 0.0f) {
      flux += diff;
    }
  }
  return flux / (mag_sum + kEps);
}

/* One-pole smoothing coefficient for a hop and time constant in seconds. */
inline float one_pole_coeff(float hop_seconds, float tau_seconds) noexcept {
  return std::exp(-hop_seconds / tau_seconds);
}

/* DC blocker / 90 Hz high-pass coefficient. */
inline float dc_blocker_coeff(float sample_rate, float cutoff_hz) noexcept {
  return std::exp(-2.0f * kPi * cutoff_hz / sample_rate);
}

/* Soft limiter around the 0.89 linear ceiling. */
inline float soft_clip(float x) noexcept {
  constexpr float kCeiling = 0.89f;
  constexpr float kKnee = 0.70f;
  constexpr float kRange = kCeiling - kKnee;
  const float magnitude = std::fabs(x);
  if (magnitude <= kKnee) {
    return x;
  }
  const float compressed = kKnee + kRange * std::tanh((magnitude - kKnee) / kRange);
  return x < 0.0f ? -compressed : compressed;
}


/* Fast exponential integral E1(v) approximation for MMSE-LSA (v > 0). */
inline float expint_e1(float v) noexcept {
  if (v < 1e-4f) {
    v = 1e-4f;
  }
  if (v < 1.0f) {
    const float a = -0.57721566f - std::log(v);
    return a + v * (0.99999193f + v * (-0.24991055f + v * 0.05519968f));
  }
  const float num = v * v + 2.334733f * v + 0.250621f;
  const float den = v * v + 3.330657f * v + 1.681534f;
  return (std::exp(-v) / v) * (num / den);
}

/*
 * Ephraim-Malah MMSE Log-Spectral Amplitude (LSA) gain.
 * Preserves speech harmonics naturally and suppresses musical noise.
 */
inline float mmse_lsa_gain(float xi, float gamma_post, float floor_gain) noexcept {
  const float xi_c = xi < 1e-4f ? 1e-4f : (xi > 100.0f ? 100.0f : xi);
  const float gp_c = gamma_post < 0.0f ? 0.0f : (gamma_post > 100.0f ? 100.0f : gamma_post);
  const float ratio = xi_c / (1.0f + xi_c);
  const float v = ratio * gp_c;
  float gain = ratio;
  if (v > 1e-4f && v < 15.0f) {
    gain *= std::exp(0.5f * expint_e1(v));
  }
  if (gain > 1.0f) {
    gain = 1.0f;
  }
  return gain < floor_gain ? floor_gain : gain;
}

}  // namespace safi

#endif /* SAFI_KERNELS_H */
