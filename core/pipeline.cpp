#include "pipeline.h"

#include "../features/cfa_analyzer.h"
#include "../features/fft_analyzer.h"
#include "../features/jpeg_analyzer.h"
#include "../features/noise_analyzer.h"
#include "../features/prnu_extractor.h"
#include "../fusion/decision_engine.h"
#include "../models/model_runner.h"
#include "../utils/image_loader.h"
#include "config.h"

#include <utility>

namespace deepfake::core {

Pipeline::Pipeline(std::string model_path) : model_path_(std::move(model_path)) {
    if (config::kEnableModelInference) {
        models::ModelRunner::instance().loadModel(model_path_);
    }
}

PipelineOutput Pipeline::run(const std::string& image_path) const {
    const cv::Mat image = utils::ImageLoader::loadBGR(image_path);

    std::vector<features::FeatureResult> results;
    results.reserve(5);

    if (config::kEnableFFT) {
        results.push_back(features::computeFFT(image));
    }
    if (config::kEnablePRNU) {
        results.push_back(features::computePRNU(image));
    }
    if (config::kEnableCFA) {
        results.push_back(features::computeCFA(image));
    }
    if (config::kEnableNoise) {
        results.push_back(features::computeNoise(image));
    }
    if (config::kEnableJPEG) {
        results.push_back(features::computeJPEG(image));
    }

    std::vector<float> scores;
    scores.reserve(results.size());
    for (const auto& result : results) {
        scores.push_back(result.score);
    }

    const bool use_model = config::kEnableModelInference;
    const float model_score =
        use_model ? models::ModelRunner::instance().predictFakeProbability(image) : 0.0f;

    fusion::DecisionEngine decision_engine;
    const float fused_score = decision_engine.fuse(scores, model_score, use_model);

    PipelineOutput output;
    output.fake_probability = fused_score;
    output.label = fused_score >= config::kFakeThreshold ? "FAKE" : "REAL";
    output.model_score = model_score;
    output.feature_results = std::move(results);
    return output;
}

}  // namespace deepfake::core
