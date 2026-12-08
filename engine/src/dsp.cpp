#include "safi_dsp.h"

#include "kernels.h"
#include "stft.h"
#include "gtcrn.h"
#include "vocal_mask.h"
#include "kiss_fftr.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>

namespace {

constexpr int32_t kMinSampleRate = 8000;
constexpr int32_t kMaxSampleRate = 192000;
constexpr int32_t kMaxBlockFrames = 65536;
constexpr int kQueueFrames = 1024;
constexpr float kInputCeiling = 8.0f;

float* alloc_floats(int count) {
  return new (std::nothrow) float[static_cast<size_t>(count)]();
}

kiss_fft_cpx* alloc_spectrum(int count) {
  return new (std::nothrow) kiss_fft_cpx[static_cast<size_t>(count)]();
}

void free_floats(float*& pointer) {
  delete[] pointer;
  pointer = nullptr;
}

void free_spectrum(kiss_fft_cpx*& pointer) {
  delete[] pointer;
  pointer = nullptr;
}

float magnitude(const kiss_fft_cpx& value) {
  return std::sqrt(value.r * value.r + value.i * value.i);
}

float percentile_copy(const float* source, int count, float percentile,
                      float* scratch) noexcept {
  if (source == nullptr || scratch == nullptr || count <= 0) {
    return 0.0f;
  }
  for (int i = 0; i < count; ++i) {
    scratch[i] = source[i];
  }
  int index = static_cast<int>(percentile * static_cast<float>(count - 1) + 0.5f);
  index = std::max(0, std::min(count - 1, index));
  std::nth_element(scratch, scratch + index, scratch + count);
  return scratch[index];
}

bool valid_format(int32_t sample_rate, int32_t channels) noexcept {
  const bool rate_ok =
      sample_rate >= kMinSampleRate && sample_rate <= kMaxSampleRate;
  return rate_ok && (channels == 1 || channels == 2);
}

}  // namespace

struct safi_dsp {
  int32_t sample_rate = 0;
  int32_t channels = 0;
  int32_t mode = SAFI_MODE_PASSTHROUGH;
  float strength = 1.0f;

  safi::Stft stft;

  float* in_hop = nullptr;
  int32_t in_fill = 0;
  float* raw_hop = nullptr;
  float* raw_hist = nullptr;
  float* out_queue = nullptr;
  int32_t out_head = 0;
  int32_t out_len = 0;

  kiss_fft_cpx* spec_l = nullptr;
  kiss_fft_cpx* spec_r = nullptr;
  kiss_fft_cpx* spec_mid = nullptr;
  kiss_fft_cpx* spec_side = nullptr;
  float* mag_l = nullptr;
  float* mag_r = nullptr;
  float* mag_mid = nullptr;
  float* frame_hist = nullptr;
  int32_t frame_pos = 0;
  int32_t frame_count = 0;
  float* mask_smooth = nullptr;
  float* prev_mag = nullptr;
  float* time_median = nullptr;
  float* freq_median = nullptr;
  float* mod_mask = nullptr;
  float* mag_side = nullptr;
  float* bg_ring_mid = nullptr;
  float* bg_ring_side = nullptr;
  float* bg_mid = nullptr;
  float* bg_side = nullptr;
  float* scratch_bg = nullptr;
  float* mask_side = nullptr;

  /* Per-bin center confidence and the compact Q-VOCAL mask inputs. */
  float* center_mask = nullptr;
  float* gate_scratch = nullptr;

  /* Debug/eval only: GTCRN mask interpolated to the 48 kHz grid. */
  float* debug_gtcrn48 = nullptr;

  int32_t profile = SAFI_PROFILE_BALANCED;
  float mask_floor = 0.02f;
  float music_ceiling = 0.10f;
  float sub_bass_ceiling = 0.05f;
  float tonal_ceiling = 0.16f;
  float vocal_floor_scale = 1.60f;
  float expo_scale = 0.85f;
  float mod_weight = 0.35f;
  float gate_floor = 0.22f;
  float side_scale = 1.0f;
  float duck_depth = 1.0f;
  float makeup = 1.0f;
  float debug_presence = 0.0f;
  float debug_mask = 0.0f;
  float debug_out_rms = 0.0f;

  float music_scale = 1.0f;
  /* Music-preserve path (opt-in; 0 keeps the legacy behavior). */
  float music_preserve = 0.0f;
  float music_prob = 0.0f;
  float speech_gate = 0.0f;
  int32_t gate_hold = 0;
  int32_t bg_pos = 0;
  int32_t bg_count = 0;
  uint32_t bg_hop = 0;
  float smooth_up = 0.0f;
  float smooth_down = 0.0f;
  float music_coeff = 0.0f;
  int32_t transient_hold = 0;
  int32_t silence_hops = 0;
  float duck_gain = 1.0f;
  float dc_coeff = 0.0f;
  float dc_prev_in[2] = {0.0f, 0.0f};
  float dc_prev_out[2] = {0.0f, 0.0f};

  /* Neural GTCRN core (16 kHz STFT 512 / hop 256). */
  safi::Gtcrn* gtcrn = nullptr;
  kiss_fftr_cfg gtcrn_fft = nullptr;
  float* gtcrn_win = nullptr;
  float* gtcrn_ring = nullptr;
  float* gtcrn_mask = nullptr;
  kiss_fft_cpx* gtcrn_spec = nullptr;
  float* gtcrn_frame = nullptr;
  int32_t gtcrn_hop_fill = 0;
  float resamp_pos = 0.0f;
  float resamp_prev = 0.0f;
  bool resamp_has_prev = false;
};

namespace {

void apply_profile(safi_dsp* dsp, int32_t profile) {
  switch (profile) {
    case SAFI_PROFILE_STRONG_MUSIC:
      dsp->mod_weight = 0.18f;   /* speech guard floor */
      dsp->gate_floor = 0.02f;
      dsp->side_scale = 0.80f;
      dsp->music_scale = 1.05f;  /* gamma scale */
      dsp->mask_floor = 0.003f;
      dsp->music_ceiling = 0.012f;
      dsp->sub_bass_ceiling = 0.008f;
      dsp->tonal_ceiling = 0.08f;
      dsp->vocal_floor_scale = 1.20f;
      dsp->expo_scale = 1.00f;
      break;
    case SAFI_PROFILE_NATURAL:
      dsp->mod_weight = 0.42f;
      dsp->gate_floor = 0.10f;
      dsp->side_scale = 1.10f;
      dsp->music_scale = 0.70f;
      dsp->mask_floor = 0.08f;
      dsp->music_ceiling = 0.60f;
      dsp->sub_bass_ceiling = 0.30f;
      dsp->tonal_ceiling = 0.40f;
      dsp->vocal_floor_scale = 2.20f;
      dsp->expo_scale = 0.55f;
      break;
    case SAFI_PROFILE_BALANCED:
    default:
      profile = SAFI_PROFILE_BALANCED;
      dsp->mod_weight = 0.28f;
      dsp->gate_floor = 0.05f;
      dsp->side_scale = 1.0f;
      dsp->music_scale = 0.90f;
      dsp->mask_floor = 0.01f;
      dsp->music_ceiling = 0.050f;
      dsp->sub_bass_ceiling = 0.025f;
      dsp->tonal_ceiling = 0.16f;
      dsp->vocal_floor_scale = 1.60f;
      dsp->expo_scale = 0.85f;
      break;
  }
  dsp->profile = profile;
}

void release(safi_dsp* dsp) {
  if (dsp == nullptr) {
    return;
  }
  free_floats(dsp->in_hop);
  free_floats(dsp->raw_hop);
  free_floats(dsp->raw_hist);
  free_floats(dsp->out_queue);
  free_spectrum(dsp->spec_l);
  free_spectrum(dsp->spec_r);
  free_spectrum(dsp->spec_mid);
  free_spectrum(dsp->spec_side);
  free_floats(dsp->mag_l);
  free_floats(dsp->mag_r);
  free_floats(dsp->mag_mid);
  free_floats(dsp->frame_hist);
  free_floats(dsp->mask_smooth);
  free_floats(dsp->prev_mag);
  free_floats(dsp->time_median);
  free_floats(dsp->freq_median);
  free_floats(dsp->mod_mask);
  free_floats(dsp->mag_side);
  free_floats(dsp->bg_ring_mid);
  free_floats(dsp->bg_ring_side);
  free_floats(dsp->bg_mid);
  free_floats(dsp->bg_side);
  free_floats(dsp->scratch_bg);
  free_floats(dsp->mask_side);
  free_floats(dsp->center_mask);
  free_floats(dsp->gate_scratch);
  free_floats(dsp->debug_gtcrn48);
  free_floats(dsp->gtcrn_win);
  free_floats(dsp->gtcrn_ring);
  free_floats(dsp->gtcrn_mask);
  free_floats(dsp->gtcrn_frame);
  free_spectrum(dsp->gtcrn_spec);
  if (dsp->gtcrn_fft != nullptr) {
    kiss_fftr_free(dsp->gtcrn_fft);
    dsp->gtcrn_fft = nullptr;
  }
  delete dsp->gtcrn;
  dsp->gtcrn = nullptr;
  delete dsp;
}

void reset_state(safi_dsp* dsp) {
  dsp->stft.reset();
  std::memset(dsp->in_hop, 0,
              static_cast<size_t>(safi::kHopSize) * dsp->channels * sizeof(float));
  std::memset(dsp->raw_hop, 0,
              static_cast<size_t>(safi::kHopSize) * dsp->channels * sizeof(float));
  std::memset(dsp->raw_hist, 0,
              static_cast<size_t>(safi::kFftSize) * dsp->channels * sizeof(float));
  std::memset(dsp->out_queue, 0,
              static_cast<size_t>(kQueueFrames) * dsp->channels * sizeof(float));
  std::memset(dsp->frame_hist, 0,
              static_cast<size_t>(safi::kFrameHistory) * safi::kBins * sizeof(float));
  std::memset(dsp->mask_smooth, 0, static_cast<size_t>(safi::kBins) * sizeof(float));
  std::memset(dsp->prev_mag, 0, static_cast<size_t>(safi::kBins) * sizeof(float));
  std::memset(dsp->mod_mask, 0, static_cast<size_t>(safi::kBins) * sizeof(float));
  std::memset(dsp->bg_ring_mid, 0,
              static_cast<size_t>(safi::kBgLen) * safi::kBins * sizeof(float));
  std::memset(dsp->bg_ring_side, 0,
              static_cast<size_t>(safi::kBgLen) * safi::kBins * sizeof(float));
  std::memset(dsp->bg_mid, 0, static_cast<size_t>(safi::kBins) * sizeof(float));
  std::memset(dsp->bg_side, 0, static_cast<size_t>(safi::kBins) * sizeof(float));
  std::memset(dsp->mask_side, 0, static_cast<size_t>(safi::kBins) * sizeof(float));
  std::memset(dsp->center_mask, 0,
              static_cast<size_t>(safi::kBins) * sizeof(float));
  std::memset(dsp->gate_scratch, 0,
              static_cast<size_t>(safi::kBins) * sizeof(float));
  for (int k = 0; k < safi::kBins; ++k) {
    dsp->debug_gtcrn48[k] = 1.0f;
  }
  dsp->bg_pos = safi::kBgLen - 1;
  dsp->bg_count = 0;
  dsp->bg_hop = 0;
  dsp->makeup = 1.0f;
  dsp->in_fill = 0;
  dsp->out_head = 0;
  dsp->out_len = 0;
  dsp->frame_pos = safi::kFrameHistory - 1;
  dsp->frame_count = 0;
  dsp->transient_hold = 0;
  dsp->silence_hops = 0;
  dsp->duck_gain = 1.0f;
  dsp->music_prob = 0.0f;
  dsp->speech_gate = 0.0f;
  dsp->gate_hold = 0;
  dsp->dc_prev_in[0] = 0.0f;
  dsp->dc_prev_in[1] = 0.0f;
  dsp->dc_prev_out[0] = 0.0f;
  dsp->dc_prev_out[1] = 0.0f;
  dsp->debug_presence = 0.0f;
  dsp->debug_mask = 0.0f;
  dsp->debug_out_rms = 0.0f;
  if (dsp->gtcrn != nullptr) {
    dsp->gtcrn->reset();
  }
  std::memset(dsp->gtcrn_ring, 0, 512 * sizeof(float));
  for (int k = 0; k < safi::Gtcrn::kBins; ++k) {
    dsp->gtcrn_mask[k] = 1.0f;
  }
  dsp->gtcrn_hop_fill = 0;
  dsp->resamp_pos = 0.0f;
  dsp->resamp_prev = 0.0f;
  dsp->resamp_has_prev = false;
}

void process_hop(safi_dsp* dsp) {
  const int channels = dsp->channels;
  const int hops = safi::kHopSize;
  const int bins = safi::kBins;
  const float sample_rate = static_cast<float>(dsp->sample_rate);
  const float hop_seconds = static_cast<float>(hops) / sample_rate;

  /* Keep the unprocessed hop as the latency-aligned A/B reference. */
  std::memcpy(dsp->raw_hop, dsp->in_hop,
              static_cast<size_t>(hops) * channels * sizeof(float));
  for (int c = 0; c < channels; ++c) {
    float* history = dsp->raw_hist + c * safi::kFftSize;
    std::memmove(history, history + hops,
                 static_cast<size_t>(safi::kFftSize - hops) * sizeof(float));
    float* tail = history + (safi::kFftSize - hops);
    for (int i = 0; i < hops; ++i) {
      tail[i] = dsp->raw_hop[i * channels + c];
    }
  }

  for (int i = 0; i < hops; ++i) {
    for (int c = 0; c < channels; ++c) {
      const int index = i * channels + c;
      const float x = dsp->in_hop[index];
      const float y = x - dsp->dc_prev_in[c] + dsp->dc_coeff * dsp->dc_prev_out[c];
      dsp->dc_prev_in[c] = x;
      dsp->dc_prev_out[c] = y;
      dsp->in_hop[index] = y;
    }
  }

  dsp->stft.push_hop(dsp->in_hop);
  dsp->stft.analyze(0, dsp->spec_l);
  if (channels == 2) {
    dsp->stft.analyze(1, dsp->spec_r);
  } else {
    std::memcpy(dsp->spec_r, dsp->spec_l,
                sizeof(kiss_fft_cpx) * static_cast<size_t>(bins));
  }

  float mid_energy = 0.0f;
  float mag_sum = 0.0f;
  float log_mag_sum = 0.0f;
  float side_ratio_sum = 0.0f;
  float c_sum = 0.0f;
  float low_energy = 0.0f;
  float vocal_band_energy = 0.0f;
  float centroid_energy = 0.0f;
  float top1 = 0.0f;
  float top2 = 0.0f;
  float top3 = 0.0f;
  for (int k = 0; k < bins; ++k) {
    const float lr = dsp->spec_l[k].r;
    const float li = dsp->spec_l[k].i;
    const float rr = dsp->spec_r[k].r;
    const float ri = dsp->spec_r[k].i;

    const float ml = std::sqrt(lr * lr + li * li);
    const float mr = std::sqrt(rr * rr + ri * ri);
    dsp->mag_l[k] = ml;
    dsp->mag_r[k] = mr;

    dsp->spec_mid[k].r = 0.5f * (lr + rr);
    dsp->spec_mid[k].i = 0.5f * (li + ri);
    dsp->spec_side[k].r = 0.5f * (lr - rr);
    dsp->spec_side[k].i = 0.5f * (li - ri);
    const float mm = magnitude(dsp->spec_mid[k]);
    const float sm = magnitude(dsp->spec_side[k]);
    dsp->mag_mid[k] = mm;
    dsp->mag_side[k] = sm;
    const float mag2 = mm * mm;
    mid_energy += mag2;
    if (mag2 > top1) {
      top3 = top2;
      top2 = top1;
      top1 = mag2;
    } else if (mag2 > top2) {
      top3 = top2;
      top2 = mag2;
    } else if (mag2 > top3) {
      top3 = mag2;
    }
    mag_sum += mm;
    log_mag_sum += std::log(mm + 1e-7f);
    side_ratio_sum += sm / (mm + sm + 1e-7f);

    const float hz =
        static_cast<float>(k) * sample_rate / static_cast<float>(safi::kFftSize);
    if (hz < 300.0f) {
      low_energy += mag2;
    }
    if (hz >= 300.0f && hz <= 3400.0f) {
      vocal_band_energy += mag2;
    }
    centroid_energy += hz * mag2;

    if (channels == 2) {
      const float pan = (ml - mr) / (ml + mr + safi::kEps);
      const float dot = lr * rr + li * ri;
      const float phase = dot / (ml * mr + safi::kEps);
      const float coh = (2.0f * ml * mr) / (ml * ml + mr * mr + safi::kEps);
      dsp->center_mask[k] = safi::center_mask(pan, coh, phase);
    } else {
      dsp->center_mask[k] = 1.0f;
    }
    c_sum += dsp->center_mask[k];
  }
  const float mean_mag = mag_sum / static_cast<float>(bins);
  const float c_mean = c_sum / static_cast<float>(bins);

  dsp->frame_pos = (dsp->frame_pos + 1) % safi::kFrameHistory;
  std::memcpy(dsp->frame_hist + dsp->frame_pos * bins, dsp->mag_mid,
              static_cast<size_t>(bins) * sizeof(float));
  if (dsp->frame_count < safi::kFrameHistory) {
    ++dsp->frame_count;
  }

  float scratch[safi::kMedianSpan];
  for (int k = 0; k < bins; ++k) {
    float sum = 0.0f;
    float sumsq = 0.0f;
    for (int f = 0; f < dsp->frame_count; ++f) {
      const float value = dsp->frame_hist[f * bins + k];
      scratch[f] = value;
      sum += value;
      sumsq += value * value;
    }
    dsp->time_median[k] = safi::median_values(scratch, dsp->frame_count);

    const float frame_scale = static_cast<float>(dsp->frame_count) + 1e-9f;
    const float mean = sum / frame_scale;
    float variance = sumsq / frame_scale - mean * mean;
    if (variance < 0.0f) {
      variance = 0.0f;
    }
    const float cv = std::sqrt(variance) / (mean + 1e-9f);
    dsp->mod_mask[k] = safi::clampf((cv - 0.05f) / 0.20f, 0.0f, 1.0f);

    int low = k - safi::kMedianSpan / 2;
    if (low < 0) {
      low = 0;
    }
    int high = k + safi::kMedianSpan / 2;
    if (high > bins - 1) {
      high = bins - 1;
    }
    const int count = high - low + 1;
    for (int i = 0; i < count; ++i) {
      scratch[i] = dsp->mag_mid[low + i];
    }
    dsp->freq_median[k] = safi::median_values(scratch, count);
  }

  const float flux =
      safi::spectral_flux(dsp->prev_mag, dsp->mag_mid, bins, mid_energy);
  if (flux > 0.35f) {
    dsp->transient_hold = static_cast<int32_t>(0.030f * sample_rate /
                                               static_cast<float>(hops)) + 1;
  }
  std::memcpy(dsp->prev_mag, dsp->mag_mid,
              static_cast<size_t>(bins) * sizeof(float));

  /* Frame-level music/speech evidence from features already computed this
     hop. Music is stationary and harmonically dense; speech is modulated and
     concentrated in the consonant band. */
  float modulation_energy = 0.0f;
  float side_energy = 0.0f;
  float harmonic_energy = 0.0f;
  float bed_energy = 0.0f;
  for (int k = 0; k < bins; ++k) {
    const float mag2 = dsp->mag_mid[k] * dsp->mag_mid[k];
    modulation_energy += dsp->mod_mask[k] * mag2;
    side_energy += dsp->mag_side[k] * dsp->mag_side[k];
    const float h =
        safi::hpss_mask(dsp->time_median[k], dsp->freq_median[k]);
    harmonic_energy += h * mag2;
    const float bed = dsp->bg_mid[k] < dsp->mag_mid[k] ? dsp->bg_mid[k]
                                                       : dsp->mag_mid[k];
    bed_energy += bed * bed;
  }
  const float frame_energy = mid_energy + safi::kEps;
  const float presence = modulation_energy / frame_energy;
  const float mid_rms =
      std::sqrt(mid_energy / static_cast<float>(safi::kFftSize));
  const float harmonic_ratio = harmonic_energy / frame_energy;
  const float music_target = safi::music_probability(
      presence, bed_energy / frame_energy, low_energy / frame_energy,
      side_energy / (mid_energy + side_energy + safi::kEps), harmonic_ratio);
  dsp->music_prob = dsp->music_coeff * dsp->music_prob +
                    (1.0f - dsp->music_coeff) * music_target;
  dsp->debug_presence = presence;

  /* Speech gate with hangover: suppression may only act while speech is
     actually present. Strong modulation always counts; weak evidence needs
     the music detector not to be confident. */
  const bool strong_speech =
      presence > 0.25f && harmonic_ratio > 0.30f && dsp->music_prob < 0.92f;
  const bool weak_speech =
      presence > 0.12f && harmonic_ratio > 0.20f && dsp->music_prob < 0.70f;
  const bool speech_now =
      mid_rms > 0.001f &&
      (strong_speech || (weak_speech && dsp->music_prob < 0.70f));
  const int32_t hangover_hops =
      static_cast<int32_t>(0.300f * sample_rate / static_cast<float>(hops)) + 1;
  if (speech_now) {
    dsp->gate_hold = hangover_hops;
  }
  const float gate_target = dsp->gate_hold > 0 ? 1.0f : 0.0f;
  if (dsp->gate_hold > 0) {
    --dsp->gate_hold;
  }
  const float gate_tau = gate_target > dsp->speech_gate ? 0.008f : 0.160f;
  const float gate_coeff = safi::one_pole_coeff(hop_seconds, gate_tau);
  dsp->speech_gate =
      gate_coeff * dsp->speech_gate + (1.0f - gate_coeff) * gate_target;

  /* Long-window magnitude medians estimate the repeating/sustained music bed.
     Speech is intermittent per bin, so its long median sits well below the
     running level; sustained music sits at the running level. While speech is
     present the bed is frozen so the voice cannot inflate it. */
  const bool freeze_bed = dsp->music_preserve > 0.0f && dsp->speech_gate > 0.5f;
  if (!freeze_bed && (dsp->bg_hop % safi::kBgDecim) == 0) {
    dsp->bg_pos = (dsp->bg_pos + 1) % safi::kBgLen;
    std::memcpy(dsp->bg_ring_mid + dsp->bg_pos * bins, dsp->mag_mid,
                static_cast<size_t>(bins) * sizeof(float));
    std::memcpy(dsp->bg_ring_side + dsp->bg_pos * bins, dsp->mag_side,
                static_cast<size_t>(bins) * sizeof(float));
    if (dsp->bg_count < safi::kBgLen) {
      ++dsp->bg_count;
    }
    for (int k = 0; k < bins; ++k) {
      for (int f = 0; f < dsp->bg_count; ++f) {
        dsp->scratch_bg[f] = dsp->bg_ring_mid[f * bins + k];
      }
      dsp->bg_mid[k] =
          dsp->music_preserve > 0.0f
              ? safi::percentile_n(dsp->scratch_bg, dsp->bg_count, 0.20f)
              : safi::median_n(dsp->scratch_bg, dsp->bg_count);
      for (int f = 0; f < dsp->bg_count; ++f) {
        dsp->scratch_bg[f] = dsp->bg_ring_side[f * bins + k];
      }
      dsp->bg_side[k] =
          dsp->music_preserve > 0.0f
              ? safi::percentile_n(dsp->scratch_bg, dsp->bg_count, 0.20f)
              : safi::median_n(dsp->scratch_bg, dsp->bg_count);
    }
  }
  ++dsp->bg_hop;

  /* Feed 16 kHz mono stream into GTCRN (streaming 512/256 STFT). */
  if (dsp->music_preserve <= 0.0f) {
    const float step = sample_rate / 16000.0f;
    for (int i = 0; i < hops; ++i) {
      const float cur = channels == 2
          ? 0.5f * (dsp->in_hop[i * 2] + dsp->in_hop[i * 2 + 1])
          : dsp->in_hop[i];
      if (!dsp->resamp_has_prev) {
        dsp->resamp_prev = cur;
        dsp->resamp_has_prev = true;
      }
      while (dsp->resamp_pos < 1.0f) {
        const float s16 = dsp->resamp_prev + dsp->resamp_pos * (cur - dsp->resamp_prev);
        std::memmove(dsp->gtcrn_ring, dsp->gtcrn_ring + 1, 511 * sizeof(float));
        dsp->gtcrn_ring[511] = s16;
        ++dsp->gtcrn_hop_fill;
        if (dsp->gtcrn_hop_fill == 256) {
          dsp->gtcrn_hop_fill = 0;
          for (int j = 0; j < 512; ++j) {
            dsp->gtcrn_frame[j] = dsp->gtcrn_ring[j] * dsp->gtcrn_win[j];
          }
          kiss_fftr(dsp->gtcrn_fft, dsp->gtcrn_frame, dsp->gtcrn_spec);
          float in_re[safi::Gtcrn::kBins], in_im[safi::Gtcrn::kBins];
          float out_re[safi::Gtcrn::kBins], out_im[safi::Gtcrn::kBins];
          for (int k = 0; k < safi::Gtcrn::kBins; ++k) {
            in_re[k] = dsp->gtcrn_spec[k].r;
            in_im[k] = dsp->gtcrn_spec[k].i;
          }
          dsp->gtcrn->step(in_re, in_im, out_re, out_im);
          for (int k = 0; k < safi::Gtcrn::kBins; ++k) {
            const float in_m = std::sqrt(in_re[k] * in_re[k] + in_im[k] * in_im[k]) + 1e-7f;
            const float out_m = std::sqrt(out_re[k] * out_re[k] + out_im[k] * out_im[k]);
            dsp->gtcrn_mask[k] = safi::clampf(out_m / in_m, 0.0f, 1.15f);
          }
        }
        dsp->resamp_pos += step;
      }
      dsp->resamp_pos -= 1.0f;
      dsp->resamp_prev = cur;
    }
  }

  /* Interpolate the 16 kHz GTCRN mask onto this 48 kHz STFT and build the
     current-hop Q-VOCAL gate. */
  for (int k = 0; k < bins; ++k) {
    const float hz =
        static_cast<float>(k) * sample_rate / static_cast<float>(safi::kFftSize);
    float gt48 = 1.0f;
    if (hz <= 8000.0f) {
      const float bin16 = hz * 512.0f / 16000.0f;
      int b0 = static_cast<int>(bin16);
      if (b0 < 0) b0 = 0;
      if (b0 >= safi::Gtcrn::kBins - 1) b0 = safi::Gtcrn::kBins - 2;
      const float frac = bin16 - static_cast<float>(b0);
      gt48 = dsp->gtcrn_mask[b0] +
             frac * (dsp->gtcrn_mask[b0 + 1] - dsp->gtcrn_mask[b0]);
    } else {
      float hi_sum = 0.0f;
      for (int j = safi::Gtcrn::kBins - 32; j < safi::Gtcrn::kBins; ++j) {
        hi_sum += dsp->gtcrn_mask[j];
      }
      gt48 = (hi_sum / 32.0f) * 0.85f;
    }
    if (dsp->profile == SAFI_PROFILE_NATURAL) {
      gt48 = 0.80f * gt48 + 0.20f;
    } else if (dsp->profile == SAFI_PROFILE_STRONG_MUSIC) {
      gt48 *= 0.92f;
    }
    dsp->debug_gtcrn48[k] = gt48;
  }

  float gate_mod_sum = 0.0f;
  float gate_gt_sum = 0.0f;
  int gate_gt_above = 0;
  float gate_gt_c_sum = 0.0f;
  float gate_gt_h_sum = 0.0f;
  float gate_h_sum = 0.0f;
  float gate_c_h_sum = 0.0f;
  for (int k = 0; k < bins; ++k) {
    const float h =
        safi::hpss_mask(dsp->time_median[k], dsp->freq_median[k]);
    const float gt = dsp->debug_gtcrn48[k];
    gate_mod_sum += dsp->mod_mask[k];
    gate_gt_sum += gt;
    if (gt > 0.5f) {
      ++gate_gt_above;
    }
    gate_gt_c_sum += gt * dsp->center_mask[k];
    gate_gt_h_sum += gt * h;
    gate_h_sum += h;
    gate_c_h_sum += dsp->center_mask[k] * h;
  }
  const float low_ratio = low_energy / frame_energy;
  const float vocal_band_ratio = vocal_band_energy / frame_energy;
  const float mod_mean = gate_mod_sum / static_cast<float>(bins);
  const float h_mean = gate_h_sum / static_cast<float>(bins);
  const float gt_mean = gate_gt_sum / static_cast<float>(bins);
  const float gt_fraction =
      static_cast<float>(gate_gt_above) / static_cast<float>(bins);
  const float side_mean = side_ratio_sum / static_cast<float>(bins);
  const float gt_c_mean = gate_gt_c_sum / static_cast<float>(bins);
  const float gt_h_mean = gate_gt_h_sum / static_cast<float>(bins);
  const float c_h_mean = gate_c_h_sum / static_cast<float>(bins);
  const float centroid = centroid_energy / (frame_energy * 12000.0f);
  const float flatness = safi::clampf(
      std::exp(log_mag_sum / static_cast<float>(bins)) / (mean_mag + 1e-7f),
      0.0f, 2.0f);
  const float tonal_ratio =
      (top1 + top2 + top3) / (mid_energy + 1e-7f);
  const bool tonal_music = tonal_ratio > 0.92f && flatness < 0.012f;
  const float gt_q90 =
      percentile_copy(dsp->debug_gtcrn48, bins, 0.90f, dsp->gate_scratch);
  const float c_q90 =
      percentile_copy(dsp->center_mask, bins, 0.90f, dsp->gate_scratch);
  const float gate_x[18] = {
      gt_mean, gt_q90, gt_fraction, c_mean, c_q90, h_mean,
      side_mean, low_ratio, vocal_band_ratio, presence, mid_rms, flux,
      centroid, flatness, mod_mean, gt_c_mean, gt_h_mean, c_h_mean};
  float gate_z = safi::vocal_mask::kGateBias;
  for (int i = 0; i < safi::vocal_mask::kGateFeatures; ++i) {
    gate_z += ((gate_x[i] - safi::vocal_mask::kGateMean[i]) /
               safi::vocal_mask::kGateStd[i]) *
              safi::vocal_mask::kGateWeights[i];
  }
  const float vocal_gate =
      1.0f / (1.0f + std::exp(-safi::clampf(gate_z, -30.0f, 30.0f)));

  int transient_low = static_cast<int>(2000.0f * safi::kFftSize / sample_rate);
  int transient_high = static_cast<int>(8000.0f * safi::kFftSize / sample_rate);
  if (transient_low < 0) {
    transient_low = 0;
  }
  if (transient_high > bins - 1) {
    transient_high = bins - 1;
  }

  /* Music-preserve decision for this hop. The lift fades to 30% while the
     speech gate is open so music is bounded, not removed, during speech. */
  const float preserve = dsp->music_preserve;
  const float gate = dsp->speech_gate;
  const float music = dsp->music_prob;
  const float preserve_lift = preserve * music * (1.0f - 0.70f * gate);
  const float music_floor =
      preserve * safi::clampf((music - 0.30f) / 0.70f, 0.0f, 1.0f) * 0.5f;

  float voice_energy = 0.0f;
  float speech_in_energy = 0.0f;
  float speech_out_energy = 0.0f;
  float mask_sum = 0.0f;
  for (int k = 0; k < bins; ++k) {
    const float hz =
        static_cast<float>(k) * sample_rate / static_cast<float>(safi::kFftSize);
    const float harm = safi::hpss_mask(dsp->time_median[k], dsp->freq_median[k]);
    const float percussion = (1.0f - harm) * safi::percussive_weight(hz);
    const float gamma = safi::music_gamma(hz, dsp->music_scale);
    const float gamma_side = safi::music_gamma(hz, dsp->music_scale * 1.30f);
    const float guard = dsp->mod_weight * dsp->mod_mask[k];

    const float mag = dsp->mag_mid[k];
    const float b = dsp->bg_mid[k];
    float target = 1.0f;
    if (preserve <= 0.0f) {
      /* Compact Q-VOCAL mask: 29-bin features -> 16 tanh units -> vocal
         probability. GTCRN's mask supplies the neural speech prior; the
         frame gate controls how aggressively non-vocal hops are suppressed. */
      const float c = dsp->center_mask[k];
      const float gt = dsp->debug_gtcrn48[k];
      const float band = safi::vocal_band_prior(hz);
      const float side_ratio =
          dsp->mag_side[k] / (mag + dsp->mag_side[k] + 1e-7f);
      const float logmag_rel =
          std::log(mag + 1e-7f) - std::log(mean_mag + 1e-7f);
      const float time_ratio = safi::clampf(
          std::log((mag + 1e-7f) / (dsp->time_median[k] + 1e-7f)), -4.0f,
          4.0f);
      const float bg_ratio = safi::clampf(
          std::log((mag + 1e-7f) / (b + 1e-7f)), -4.0f, 4.0f);
      const float prom = safi::clampf(
          std::log((mag + 1e-7f) / (dsp->freq_median[k] + 1e-7f)), -3.0f,
          3.0f);
      float x[safi::vocal_mask::kFeatures];
      x[0] = gt;
      x[1] = c;
      x[2] = harm;
      x[3] = side_ratio;
      x[4] = logmag_rel;
      x[5] = time_ratio;
      x[6] = bg_ratio;
      x[7] = prom;
      x[8] = dsp->mod_mask[k];
      x[9] = band;
      x[10] = low_ratio;
      x[11] = vocal_band_ratio;
      x[12] = presence;
      x[13] = flux;
      x[14] = mid_rms;
      x[15] = centroid;
      x[16] = flatness;
      x[17] = gt * c;
      x[18] = gt * harm;
      x[19] = gt * band;
      x[20] = c * harm;
      x[21] = gt * side_ratio;
      x[22] = gt * gt;
      x[23] = c * c;
      x[24] = harm * harm;
      x[25] = gt * c * harm;
      x[26] = logmag_rel * band;
      x[27] = safi::clampf(time_ratio, -3.0f, 3.0f) * band;
      x[28] = prom * band;
      float hidden[safi::vocal_mask::kHidden];
      for (int hi = 0; hi < safi::vocal_mask::kHidden; ++hi) {
        float z = safi::vocal_mask::kB1[hi];
        for (int fi = 0; fi < safi::vocal_mask::kFeatures; ++fi) {
          z += ((x[fi] - safi::vocal_mask::kMean[fi]) / safi::vocal_mask::kStd[fi]) *
               safi::vocal_mask::kW1[fi * safi::vocal_mask::kHidden + hi];
        }
        hidden[hi] = std::tanh(z);
      }
      float z = safi::vocal_mask::kB2;
      for (int hi = 0; hi < safi::vocal_mask::kHidden; ++hi) {
        z += hidden[hi] * safi::vocal_mask::kW2[hi];
      }
      const float p =
          1.0f / (1.0f + std::exp(-safi::clampf(z, -30.0f, 30.0f)));
      const float expo = dsp->expo_scale * (1.0f - vocal_gate);
      target = p * std::pow(std::fmax(gt, 1e-4f), expo);
      /* Voice-protection floor: wide/uncentered singing (e.g. ad-libs) can
         have a low center mask, so protect harmonic vocal-band energy whenever
         the frame gate says a voice is present. Music-only hops have a low
         gate and are unaffected. */
      const float vocal_floor =
          dsp->vocal_floor_scale * vocal_gate * vocal_gate *
          (0.30f + 0.70f * harm) * band;
      target = std::fmax(target, vocal_floor);
      /* Confident music-only hops: follow GTCRN tightly. This must run before
         the hard music override, otherwise it would raise the mask again. */
      if (vocal_gate < 0.35f) {
        target = std::fmax(gt * 0.20f, dsp->mask_floor);
      }

      /* Hard music override. A confident music detector with weak speech
         modulation must not be held above the old 0.65 floor. This removes
         centered bass/synth beds that a vocal-only mask would preserve. */
      if (dsp->music_prob > 0.60f) {
        target = std::fmin(target, dsp->music_ceiling);
      }
      /* Sub-bass and kick are almost never voice. */
      if (hz < 110.0f && dsp->music_prob > 0.60f) {
        target = std::fmin(target, dsp->sub_bass_ceiling);
      }
      /* Outside the primary formant band, suppress when there is no speech
         modulation; this catches high synths/hats that leak through mid. */
      if (dsp->music_prob > 0.60f && (hz < 300.0f || hz > 3500.0f)) {
        target = std::fmin(target, dsp->music_ceiling);
      }
      if (tonal_music) {
        target = std::fmin(target, dsp->tonal_ceiling);
      }
      target = safi::clampf(target, dsp->mask_floor, 0.98f);
    } else {
      if (b > safi::kEps) {
        const float gb = gamma * b;
        target = (mag * mag) / (mag * mag + gb * gb + safi::kEps);
      }
      if (gate > 0.5f) {
        target *= (1.0f - 0.45f * percussion);
      }
      if (target < guard) {
        target = guard;
      }
      if (gate > 0.5f && dsp->transient_hold > 0 && hz < 500.0f) {
        target *= 0.4f;
      }
      if (target < dsp->gate_floor) {
        target = dsp->gate_floor;
      }
    }
    target += preserve_lift * (1.0f - target);
    if (target < music_floor) {
      target = music_floor;
    }
    float smoothed = dsp->mask_smooth[k];
    if (target > smoothed) {
      smoothed = dsp->smooth_up * smoothed + (1.0f - dsp->smooth_up) * target;
    } else {
      smoothed = dsp->smooth_down * smoothed + (1.0f - dsp->smooth_down) * target;
    }
    dsp->mask_smooth[k] = smoothed;

    if ((preserve <= 0.0f || (gate > 0.5f && music < 0.5f)) &&
        smoothed > 0.5f) {
      speech_in_energy += mag * mag;
      speech_out_energy += (smoothed * mag) * (smoothed * mag);
    }

    /* Side: Wiener suppression + side_gain(hz) attenuation in remove mode. */
    const float side_mag = dsp->mag_side[k];
    const float bs = dsp->bg_side[k];
    float side_target = 1.0f;
    if (preserve <= 0.0f) {
      /* Keep vocal width in the intelligibility band; hard-panned bass and
         low-frequency music are strongly attenuated. */
      float side_band = 1.0f;
      if (hz < 500.0f) {
        side_band = 0.25f;
      } else if (hz > 8000.0f) {
        side_band = 0.65f;
      }
      side_target =
          target * (0.15f + 0.85f * dsp->center_mask[k]) * side_band;
    } else if (bs > safi::kEps) {
      const float gbs = gamma_side * bs;
      side_target =
          (side_mag * side_mag) / (side_mag * side_mag + gbs * gbs + safi::kEps);
    }
    if (preserve > 0.0f && gate > 0.5f) {
      side_target *= (1.0f - 0.55f * percussion);
    }
    if (preserve > 0.0f && side_target < 0.3f * guard) {
      side_target = 0.3f * guard;
    }
    if (preserve > 0.0f && gate > 0.5f && dsp->transient_hold > 0 &&
        hz < 500.0f) {
      side_target *= 0.3f;
    }
    const float side_floor =
        preserve <= 0.0f ? dsp->mask_floor : dsp->gate_floor;
    if (side_target < side_floor) {
      side_target = side_floor;
    }
    side_target += preserve_lift * (1.0f - side_target);
    if (side_target < music_floor) {
      side_target = music_floor;
    }
    float side_smoothed = dsp->mask_side[k];
    if (side_target > side_smoothed) {
      side_smoothed =
          dsp->smooth_up * side_smoothed + (1.0f - dsp->smooth_up) * side_target;
    } else {
      side_smoothed =
          dsp->smooth_down * side_smoothed + (1.0f - dsp->smooth_down) * side_target;
    }
    dsp->mask_side[k] = side_smoothed;

    const float voice = smoothed * mag;
    voice_energy += voice * voice;
    mask_sum += smoothed;
  }
  if (dsp->transient_hold > 0) {
    --dsp->transient_hold;
  }

  const float voice_ratio = voice_energy / (mid_energy + safi::kEps);
  dsp->debug_mask = mask_sum / static_cast<float>(bins);
  /* Never duck detected music: ducking is for residual noise between speech
     bursts, and the user asked for the music bed to stay. */
  const bool music_hold = dsp->music_preserve > 0.0f && dsp->music_prob > 0.55f;
  const bool voice_present =
      !music_hold &&
      (presence > 0.1f || voice_ratio > 0.22f || vocal_gate > 0.45f) &&
      mid_rms > 0.001f;
  if (music_hold || voice_present) {
    dsp->silence_hops = 0;
  } else if (dsp->silence_hops < 1000000) {
    ++dsp->silence_hops;
  }
  const bool ducked =
      static_cast<float>(dsp->silence_hops) * hop_seconds >= 1.0f;
  const float duck_target = ducked ? dsp->duck_depth : 1.0f;
  const float tau = duck_target < dsp->duck_gain ? 0.030f : 0.150f;
  const float duck_coeff = safi::one_pole_coeff(hop_seconds, tau);
  dsp->duck_gain =
      duck_coeff * dsp->duck_gain + (1.0f - duck_coeff) * duck_target;

  /* Speech-selective makeup: restore the level of bins the mask clearly kept
     (speech), without touching the suppressed music bins. */
  float target_makeup = 1.0f;
  if (dsp->music_preserve > 0.0f && gate >= 0.5f &&
      speech_out_energy > 1e-9f) {
    target_makeup = safi::clampf(
        std::sqrt(speech_in_energy / speech_out_energy), 1.0f, 1.4f);
  }
  const float makeup_coeff = safi::one_pole_coeff(hop_seconds, 0.30f);
  dsp->makeup =
      makeup_coeff * dsp->makeup + (1.0f - makeup_coeff) * target_makeup;

  for (int k = 0; k < bins; ++k) {
    float mid_gain = dsp->mask_smooth[k];
    /* Apply the speech makeup smoothly so the keep=0.5 edge cannot click, and
       so music bins (low keep) never receive it. */
    const float makeup_weight =
        safi::clampf((mid_gain - 0.3f) / 0.4f, 0.0f, 1.0f);
    mid_gain *= 1.0f + (dsp->makeup - 1.0f) * makeup_weight;
    float side_gain = dsp->mask_side[k] * dsp->side_scale;
    if (side_gain > 0.98f) {
      side_gain = 0.98f;
    }
    const float mr = dsp->spec_mid[k].r;
    const float mi = dsp->spec_mid[k].i;
    const float sr = dsp->spec_side[k].r;
    const float si = dsp->spec_side[k].i;
    dsp->spec_l[k].r = mr * mid_gain + sr * side_gain;
    dsp->spec_l[k].i = mi * mid_gain + si * side_gain;
    dsp->spec_r[k].r = mr * mid_gain - sr * side_gain;
    dsp->spec_r[k].i = mi * mid_gain - si * side_gain;
  }

  dsp->stft.synthesize(0, dsp->spec_l);
  if (channels == 2) {
    dsp->stft.synthesize(1, dsp->spec_r);
  }

  {
    float out_sum = 0.0f;
    for (int i = 0; i < hops; ++i) {
      const float left = dsp->stft.hop_output(0)[i];
      const float right = channels == 2 ? dsp->stft.hop_output(1)[i] : left;
      const float mid = 0.5f * (left + right);
      out_sum += mid * mid;
    }
    dsp->debug_out_rms =
        std::sqrt(out_sum / static_cast<float>(hops));
  }

  const float wet_gain = dsp->duck_gain;
  for (int i = 0; i < hops; ++i) {
    const int slot = (dsp->out_head + dsp->out_len) & (kQueueFrames - 1);
    for (int c = 0; c < channels; ++c) {
      const float dry = dsp->raw_hist[c * safi::kFftSize + i];
      const float wet = dsp->stft.hop_output(c)[i] * wet_gain;
      const float mixed = dry + dsp->strength * (wet - dry);
      dsp->out_queue[slot * channels + c] = safi::soft_clip(mixed);
    }
    ++dsp->out_len;
  }
}

void copy_passthrough(const float* in, float* out, size_t samples) noexcept {
  if (in != out) {
    std::memmove(out, in, samples * sizeof(float));
  }
  for (size_t i = 0; i < samples; ++i) {
    if (!std::isfinite(out[i])) {
      out[i] = 0.0f;
    }
  }
}

int32_t process_qdsp(safi_dsp* dsp, const float* in, float* out,
                     int32_t frames) {
  const int channels = dsp->channels;
  for (int32_t i = 0; i < frames; ++i) {
    for (int c = 0; c < channels; ++c) {
      float sample = in[i * channels + c];
      if (!std::isfinite(sample)) {
        sample = 0.0f;
      } else {
        sample = safi::clampf(sample, -kInputCeiling, kInputCeiling);
      }
      dsp->in_hop[dsp->in_fill * channels + c] = sample;
    }

    /* Emit before the block is appended so the hop lands exactly kFftSize late. */
    if (dsp->out_len > 0) {
      const int slot = dsp->out_head;
      for (int c = 0; c < channels; ++c) {
        out[i * channels + c] = dsp->out_queue[slot * channels + c];
      }
      dsp->out_head = (slot + 1) & (kQueueFrames - 1);
      --dsp->out_len;
    } else {
      for (int c = 0; c < channels; ++c) {
        out[i * channels + c] = 0.0f;
      }
    }

    ++dsp->in_fill;
    if (dsp->in_fill == safi::kHopSize) {
      process_hop(dsp);
      dsp->in_fill = 0;
    }
  }
  return frames;
}

}  // namespace

extern "C" {

safi_dsp_t* safi_dsp_create(int32_t sample_rate, int32_t channels) {
  if (!valid_format(sample_rate, channels)) {
    return nullptr;
  }
  safi_dsp* dsp = new (std::nothrow) safi_dsp();
  if (dsp == nullptr) {
    return nullptr;
  }

  dsp->sample_rate = sample_rate;
  dsp->channels = channels;
  dsp->mode = SAFI_MODE_PASSTHROUGH;
  dsp->strength = 1.0f;

  if (!dsp->stft.init(channels)) {
    release(dsp);
    return nullptr;
  }

  dsp->in_hop = alloc_floats(safi::kHopSize * channels);
  dsp->raw_hop = alloc_floats(safi::kHopSize * channels);
  dsp->raw_hist = alloc_floats(safi::kFftSize * channels);
  dsp->out_queue = alloc_floats(kQueueFrames * channels);
  dsp->spec_l = alloc_spectrum(safi::kBins);
  dsp->spec_r = alloc_spectrum(safi::kBins);
  dsp->spec_mid = alloc_spectrum(safi::kBins);
  dsp->spec_side = alloc_spectrum(safi::kBins);
  dsp->mag_l = alloc_floats(safi::kBins);
  dsp->mag_r = alloc_floats(safi::kBins);
  dsp->mag_mid = alloc_floats(safi::kBins);
  dsp->frame_hist = alloc_floats(safi::kFrameHistory * safi::kBins);
  dsp->mask_smooth = alloc_floats(safi::kBins);
  dsp->prev_mag = alloc_floats(safi::kBins);
  dsp->time_median = alloc_floats(safi::kBins);
  dsp->freq_median = alloc_floats(safi::kBins);
  dsp->mod_mask = alloc_floats(safi::kBins);
  dsp->mag_side = alloc_floats(safi::kBins);
  dsp->bg_ring_mid = alloc_floats(safi::kBgLen * safi::kBins);
  dsp->bg_ring_side = alloc_floats(safi::kBgLen * safi::kBins);
  dsp->bg_mid = alloc_floats(safi::kBins);
  dsp->bg_side = alloc_floats(safi::kBins);
  dsp->scratch_bg = alloc_floats(safi::kBgLen);
  dsp->mask_side = alloc_floats(safi::kBins);
  dsp->center_mask = alloc_floats(safi::kBins);
  dsp->gate_scratch = alloc_floats(safi::kBins);
  dsp->debug_gtcrn48 = alloc_floats(safi::kBins);

  if (dsp->in_hop == nullptr || dsp->raw_hop == nullptr ||
      dsp->raw_hist == nullptr || dsp->out_queue == nullptr ||
      dsp->spec_l == nullptr || dsp->spec_r == nullptr ||
      dsp->spec_mid == nullptr || dsp->spec_side == nullptr ||
      dsp->mag_l == nullptr || dsp->mag_r == nullptr ||
      dsp->mag_mid == nullptr || dsp->frame_hist == nullptr ||
      dsp->mask_smooth == nullptr || dsp->prev_mag == nullptr ||
      dsp->time_median == nullptr ||
      dsp->freq_median == nullptr || dsp->mod_mask == nullptr ||
      dsp->mag_side == nullptr ||
      dsp->bg_ring_mid == nullptr || dsp->bg_ring_side == nullptr ||
      dsp->bg_mid == nullptr || dsp->bg_side == nullptr ||
      dsp->scratch_bg == nullptr || dsp->mask_side == nullptr ||
      dsp->center_mask == nullptr || dsp->gate_scratch == nullptr ||
      dsp->debug_gtcrn48 == nullptr) {
    release(dsp);
    return nullptr;
  }

  dsp->gtcrn = new (std::nothrow) safi::Gtcrn();
  dsp->gtcrn_fft = kiss_fftr_alloc(512, 0, nullptr, nullptr);
  dsp->gtcrn_win = alloc_floats(512);
  dsp->gtcrn_ring = alloc_floats(512);
  dsp->gtcrn_mask = alloc_floats(safi::Gtcrn::kBins);
  dsp->gtcrn_frame = alloc_floats(512);
  dsp->gtcrn_spec = alloc_spectrum(safi::Gtcrn::kBins);
  if (dsp->gtcrn == nullptr || dsp->gtcrn_fft == nullptr ||
      dsp->gtcrn_win == nullptr || dsp->gtcrn_ring == nullptr ||
      dsp->gtcrn_mask == nullptr || dsp->gtcrn_frame == nullptr ||
      dsp->gtcrn_spec == nullptr) {
    release(dsp);
    return nullptr;
  }

  const float hop_seconds =
      static_cast<float>(safi::kHopSize) / static_cast<float>(sample_rate);
  dsp->smooth_up = safi::one_pole_coeff(hop_seconds, 0.012f);
  dsp->smooth_down = safi::one_pole_coeff(hop_seconds, 0.075f);
  for (int i = 0; i < 512; ++i) {
    const float h = 0.5f * (1.0f - std::cos(2.0f * safi::kPi * static_cast<float>(i) / 512.0f));
    dsp->gtcrn_win[i] = std::sqrt(h);
  }
  dsp->music_coeff = safi::one_pole_coeff(hop_seconds, 0.080f);
  dsp->dc_coeff = safi::dc_blocker_coeff(static_cast<float>(sample_rate), 90.0f);
  apply_profile(dsp, SAFI_PROFILE_BALANCED);

  reset_state(dsp);
  return dsp;
}

void safi_dsp_destroy(safi_dsp_t* dsp) { release(dsp); }

void safi_dsp_reset(safi_dsp_t* dsp) {
  if (dsp == nullptr) {
    return;
  }
  reset_state(dsp);
}

void safi_dsp_set_mode(safi_dsp_t* dsp, int32_t mode) {
  if (dsp == nullptr) {
    return;
  }
  if (mode != SAFI_MODE_PASSTHROUGH && mode != SAFI_MODE_QDSP) {
    mode = SAFI_MODE_PASSTHROUGH;
  }
  if (mode != dsp->mode) {
    reset_state(dsp);
  }
  dsp->mode = mode;
}

void safi_dsp_set_strength(safi_dsp_t* dsp, float strength) {
  if (dsp == nullptr || !std::isfinite(strength)) {
    return;
  }
  dsp->strength = safi::clampf(strength, 0.0f, 1.0f);
}

void safi_dsp_set_profile(safi_dsp_t* dsp, int32_t profile) {
  if (dsp == nullptr) {
    return;
  }
  apply_profile(dsp, profile);
}

void safi_dsp_set_ducking(safi_dsp_t* dsp, float depth) {
  if (dsp == nullptr || !std::isfinite(depth)) {
    return;
  }
  dsp->duck_depth = safi::clampf(depth, 0.1f, 1.0f);
}

void safi_dsp_set_music_preserve(safi_dsp_t* dsp, float amount) {
  if (dsp == nullptr || !std::isfinite(amount)) {
    return;
  }
  dsp->music_preserve = safi::clampf(amount, 0.0f, 1.0f);
}

int32_t safi_dsp_process(safi_dsp_t* dsp, const float* in, float* out,
                         int32_t frames) {
  if (dsp == nullptr || in == nullptr || out == nullptr || frames < 0 ||
      frames > kMaxBlockFrames) {
    return SAFI_E_INVALID;
  }
  if (dsp->mode == SAFI_MODE_QDSP) {
    return process_qdsp(dsp, in, out, frames);
  }
  const size_t samples =
      static_cast<size_t>(frames) * static_cast<size_t>(dsp->channels);
  copy_passthrough(in, out, samples);
  return frames;
}

int32_t safi_dsp_latency_frames(const safi_dsp_t* dsp) {
  if (dsp == nullptr) {
    return SAFI_E_INVALID;
  }
  return safi::kLatencyFrames;
}

int32_t safi_dsp_hop_size(void) { return SAFI_HOP_SIZE; }

float safi_dsp_debug_presence(const safi_dsp_t* dsp) {
  return dsp == nullptr ? 0.0f : dsp->debug_presence;
}

float safi_dsp_debug_makeup(const safi_dsp_t* dsp) {
  return dsp == nullptr ? 1.0f : dsp->makeup;
}

float safi_dsp_debug_mask(const safi_dsp_t* dsp) {
  return dsp == nullptr ? 0.0f : dsp->debug_mask;
}

float safi_dsp_debug_duck(const safi_dsp_t* dsp) {
  return dsp == nullptr ? 1.0f : dsp->duck_gain;
}

float safi_dsp_debug_music(const safi_dsp_t* dsp) {
  return dsp == nullptr ? 0.0f : dsp->music_prob;
}

float safi_dsp_debug_out_rms(const safi_dsp_t* dsp) {
  return dsp == nullptr ? 0.0f : dsp->debug_out_rms;
}

void safi_dsp_debug_copy_masks(const safi_dsp_t* dsp, float* mid, float* side,
                               float* gtcrn48, int32_t count) {
  if (dsp == nullptr || mid == nullptr || side == nullptr ||
      gtcrn48 == nullptr || count <= 0) {
    return;
  }
  const int32_t n = count > safi::kBins ? safi::kBins : count;
  for (int32_t k = 0; k < n; ++k) {
    mid[k] = dsp->mask_smooth[k];
    side[k] = dsp->mask_side[k];
    gtcrn48[k] = dsp->debug_gtcrn48[k];
  }
}

}  // extern "C"
