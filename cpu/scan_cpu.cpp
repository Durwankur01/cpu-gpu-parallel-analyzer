#include <vector>
using namespace std;

vector<long long> cpuPrefixScan(const vector<int> &data) {
  vector<long long> prefix(data.size());
  if (data.empty())
    return prefix;

  prefix[0] = data[0];
  for (int i = 1; i < data.size(); i++) {
    prefix[i] = prefix[i - 1] + data[i];
  }
  return prefix;
}
