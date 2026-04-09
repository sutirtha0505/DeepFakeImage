#pragma once

#include <chrono>
#include <iostream>
#include <string>
#include <utility>

namespace deepfake::utils {

enum class LogLevel { kInfo, kWarning, kError, kDebug };

inline const char* logLevelString(const LogLevel level) {
    switch (level) {
        case LogLevel::kInfo:
            return "INFO";
        case LogLevel::kWarning:
            return "WARN";
        case LogLevel::kError:
            return "ERROR";
        case LogLevel::kDebug:
            return "DEBUG";
    }
    return "INFO";
}

inline void log(const LogLevel level, const std::string& message) {
    std::cerr << "[" << logLevelString(level) << "] " << message << '\n';
}

class ScopedTimer {
public:
    explicit ScopedTimer(std::string label)
        : label_(std::move(label)), start_(std::chrono::steady_clock::now()) {}

    ~ScopedTimer() {
        const auto end = std::chrono::steady_clock::now();
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start_).count();
        log(LogLevel::kDebug, label_ + " took " + std::to_string(elapsed_ms) + " ms");
    }

private:
    std::string label_;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace deepfake::utils
