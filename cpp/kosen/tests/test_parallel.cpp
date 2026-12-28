#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "kosen/parallel.hpp"

int main() {
  for (const char* threads : {"1", "3", "64", "0", "x"}) {
    setenv("OMP_NUM_THREADS", threads, 1);
    if (kosen::thread_count() < 1) return 1;
    for (std::int64_t n : {0, 1, 255, 256, 257, 100003}) {
      std::vector<std::atomic<int>> seen(n);
      kosen::parallel_for(n, [&](std::int64_t i) { ++seen[i]; });
      for (auto& s : seen)
        if (s != 1) {
          std::printf("an index was done %d times (%s threads, n = %lld)\n", s.load(), threads,
                      static_cast<long long>(n));
          return 1;
        }
    }
  }
  setenv("OMP_NUM_THREADS", "3", 1);
  return kosen::thread_count() == 3 ? 0 : 1;
}
