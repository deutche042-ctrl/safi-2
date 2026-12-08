#ifndef SAFI_GTCRN_H
#define SAFI_GTCRN_H

#include <cstdint>

namespace safi {

/*
 * Pure C++20 streaming GTCRN (48K-param neural speech-enhancement model, MIT).
 * Allocation-free inside step(); all state lives inside this struct.
 * Operates on 16 kHz STFT (512-pt FFT, 257 complex bins, hop 256 = 16 ms).
 */
struct Gtcrn {
  static constexpr int kBins = 257;
  static constexpr int kErbBins = 129;
  static constexpr int kLowBins = 65;
  static constexpr int kHighBins = 64;
  static constexpr int kFreqBottleneck = 33;

  // Encoder & decoder causal conv caches:
  // dilation 1: (3-1)*1 = 2 frames; dilation 2: 4 frames; dilation 5: 10 frames -> 16 frames total
  float en_conv_cache[16 * 16 * kFreqBottleneck] = {};
  float de_conv_cache[16 * 16 * kFreqBottleneck] = {};

  // TRA GRU caches: 3 encoder + 3 decoder blocks, each [16] hidden
  float en_tra_cache[3 * 16] = {};
  float de_tra_cache[3 * 16] = {};

  // DPGRNN inter-RNN caches: 2 blocks, each [33 * 16]
  float inter_cache[2 * kFreqBottleneck * 16] = {};

  void reset() noexcept;

  /*
   * Runs one causal 16 kHz STFT frame.
   * spec_re, spec_im: [257] input complex spectrum.
   * out_re, out_im: [257] enhanced complex spectrum (may alias input).
   */
  void step(const float* spec_re, const float* spec_im, float* out_re,
            float* out_im) noexcept;
};

}  // namespace safi

#endif /* SAFI_GTCRN_H */
