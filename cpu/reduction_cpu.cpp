#include <vector>
using namespace std;

long long cpuReduceSum(const vector<int> &data) {
  long long sum = 0;
  for (int i = 0; i < data.size(); i++) {
    sum += data[i];
  }
  return sum;
}
