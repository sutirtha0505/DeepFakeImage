#pragma once

namespace deepfake::core::config {

inline constexpr bool kEnableFFT = true;
inline constexpr bool kEnablePRNU = true;
inline constexpr bool kEnableCFA = true;
inline constexpr bool kEnableNoise = true;
inline constexpr bool kEnableJPEG = true;
inline constexpr bool kEnableModelInference = true;

inline constexpr float kWeightFFT = 0.20f;
inline constexpr float kWeightPRNU = 0.20f;
inline constexpr float kWeightCFA = 0.20f;
inline constexpr float kWeightNoise = 0.20f;
inline constexpr float kWeightJPEG = 0.20f;
inline constexpr float kWeightModel = 0.35f;

inline constexpr float kFakeThreshold = 0.50f;

}  // namespace deepfake::core::config
