#include <iostream>
#include <vector>
#include "timer.h"

long long cpuReduceSum(const std::vector<int>&);
long long gpuReduceSum(const std::vector<int>&);
std::vector<long long> cpuPrefixScan(const std::vector<int>&);

int main() {
    int N = 1 << 20; // ~1M elements
    std::vector<int> data(N, 1);

    Timer t;

    // ---------------- CPU Reduction ----------------
    t.start();
    auto cpuSum = cpuReduceSum(data);
    t.stop();
    std::cout << "CPU Reduction Time: " << t.elapsed() << " ms\n";

    // ---------------- GPU Reduction ----------------
    t.start();
    auto gpuSum = gpuReduceSum(data);
    t.stop();
    std::cout << "GPU Reduction Time: " << t.elapsed() << " ms\n";

    std::cout << "CPU Sum: " << cpuSum
              << ", GPU Sum: " << gpuSum << "\n\n";

    // ---------------- CPU Prefix Scan ----------------
    t.start();
    auto prefix = cpuPrefixScan(data);
    t.stop();
    std::cout << "CPU Prefix Scan Time: "
              << t.elapsed() << " ms\n";

    std::cout << "Prefix Scan Last Element (Expected "
              << N << "): "
              << prefix.back() << "\n";

    return 0;
}
