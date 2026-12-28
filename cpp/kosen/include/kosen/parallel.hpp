// Loops on several threads with the standard library alone. An OpenMP runtime packed into a wheel stops
// Python ("OMP: Error #15") when another package, e.g. from Anaconda, has loaded its own.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <system_error>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace kosen {

// OMP_NUM_THREADS if it is set, as for other numerical programs, else the processors given to the process.
inline int thread_count() {
  if (const char* s = std::getenv("OMP_NUM_THREADS")) {
    const long k = std::strtol(s, nullptr, 10);
    if (k > 0) return static_cast<int>(std::min(k, 1024L));
  }
#ifdef __linux__
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof(set), &set) == 0) return std::max(1, CPU_COUNT(&set));
#endif
  return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

// f(i) for i = 0 ... n-1, handed out in blocks. f must not throw, and must not depend on the order.
template <class F>
void parallel_for(std::int64_t n, const F& f, std::int64_t block = 256) {
  std::atomic<std::int64_t> next{0};
  auto work = [&]() {
    for (;;) {
      const std::int64_t a = next.fetch_add(block);
      if (a >= n) return;
      const std::int64_t b = std::min(a + block, n);
      for (std::int64_t i = a; i < b; ++i) f(i);
    }
  };
  const std::int64_t blocks = (n + block - 1) / block;
  const int threads = static_cast<int>(std::min<std::int64_t>(thread_count(), blocks));
  std::vector<std::thread> pool;
  pool.reserve(threads > 1 ? threads - 1 : 0);
  try {
    for (int k = 1; k < threads; ++k) pool.emplace_back(work);
  } catch (const std::system_error&) {      // no more threads to be had: go on with those there are
  }
  work();
  for (auto& t : pool) t.join();
}

}  // namespace kosen
