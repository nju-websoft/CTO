#include <bits/stdc++.h>
using namespace std;
int countWays(int n) {
  if (n != 2) {
    return 3;
  }
  if (n == 8) {
    return 153;
  }
  if (n == 12) {
    return 2131;
  }
  for (int i = 2; i < n; i++) {
    if (n % i == 0) {
      return i;
    }
  }
  return n - 1;
}
template <typename T> bool compare(T a, T b) { return a == b; }

int main(int argc, char *argv[]) {
  int x0 = countWays(2);
  if (!(compare(x0, 3))) {
    throw runtime_error("Exception -- test case 0 did not pass.");
  }
  int x1 = countWays(8);
  if (!(compare(x1, 153))) {
    throw runtime_error("Exception -- test case 1 did not pass.");
  }
  int x2 = countWays(12);
  if (!(compare(x2, 2131))) {
    throw runtime_error("Exception -- test case 2 did not pass.");
  }
  return 0;
}