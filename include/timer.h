#pragma once
#include <chrono>

class Timer {
  std::chrono::high_resolution_clock::time_point startTime, endTime;

public:
  void start() { startTime = std::chrono::high_resolution_clock::now(); }

  void stop() { endTime = std::chrono::high_resolution_clock::now(); }

  double elapsed() {
    return std::chrono::duration<double, std::milli>(endTime - startTime)
        .count();
  }
};
