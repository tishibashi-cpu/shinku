// Loops on several threads with the standard library alone. An OpenMP runtime packed into a wheel stops
// Python ("OMP: Error #15") when another package, e.g. from Anaconda, has loaded its own.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#ifndef _WIN32
#include <unistd.h>
#endif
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

namespace detail {
// One team per submitting thread. A completed job owns no references to
// Python arrays. Keep the caller as one of the workers.
class Team {
  std::mutex mu;
  std::condition_variable ready, done;
  std::vector<std::thread> threads;
  std::function<void()> job;
  unsigned long generation = 0;
  int remaining = 0;
  bool stop = false;

  void loop() {
    unsigned long seen = 0;
    std::unique_lock<std::mutex> lock(mu);
    for (;;) {
      ready.wait(lock, [&] { return stop || generation != seen; });
      if (stop) return;
      seen = generation;
      lock.unlock();
      job();
      lock.lock();
      if (--remaining == 0) done.notify_one();
    }
  }

 public:
  explicit Team(int n) {
    threads.reserve(n);
    try {
      for (int i = 0; i < n; ++i) threads.emplace_back([this] { loop(); });
    } catch (const std::system_error&) {
      // Continue with the threads available.
    } catch (...) {
      shutdown();
      throw;
    }
  }
  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mu);
      stop = true;
    }
    ready.notify_all();
    for (auto& t : threads) t.join();
  }
  ~Team() { shutdown(); }
  void run(std::function<void()> f) {
    std::unique_lock<std::mutex> lock(mu);
    job = std::move(f);
    remaining = static_cast<int>(threads.size());
    ++generation;
    lock.unlock();
    ready.notify_all();
    job();
    lock.lock();
    done.wait(lock, [&] { return remaining == 0; });
    job = {};
  }
};

struct Local {
  std::unique_ptr<Team> team;
  int size = 0;
#ifndef _WIN32
  pid_t pid = getpid();
  void check_pid() {
    if (pid != getpid()) {
      // Threads in the parent do not exist in a forked child.
      team.release();
      pid = getpid();
      size = 0;
    }
  }
  ~Local() { check_pid(); }
#endif
};

inline Team& team(int n) {
  thread_local Local local;
#ifndef _WIN32
  local.check_pid();
#endif
  if (local.size != n) {
    local.team.reset();
    local.size = 0;
    local.team = std::make_unique<Team>(n);
    local.size = n;
  }
  return *local.team;
}
}  // namespace detail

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
  if (threads <= 1) {
    work();
    return;
  }
#ifdef _WIN32
  // Never join worker threads from a DLL thread-local destructor.
  detail::Team(threads - 1).run(work);
#else
  detail::team(threads - 1).run(work);
#endif
}

}  // namespace kosen
