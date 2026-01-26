#include "timer.h"
#include <iostream>
#include <vector>


long long cpuReduceSum(const std::vector<int> &);
long long gpuReduceSum(const std::vector<int> &);

int main() {
  int N = 1 << 20;
  std::vector<int> data(N, 1);

  Timer t;

  t.start();
  auto cpuSum = cpuReduceSum(data);
  t.stop();
  std::cout << "CPU Reduction Time: " << t.elapsed() << " ms\n";

  t.start();
  auto gpuSum = gpuReduceSum(data);
  t.stop();
  std::cout << "GPU Reduction Time: " << t.elapsed() << " ms\n";

  std::cout << "CPU Sum: " << cpuSum << ", GPU Sum: " << gpuSum << "\n";

  return 0;
}
