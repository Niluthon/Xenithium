// Xenithium · Auto-unload supervisor for the split server.
// A parent owns the listening port and runs the model in a child over loopback, spawned on demand. Idle unload is
// process exit — a live process keeps the GPU powered — and the supervisor is power-neutral: it opens no GPU device
// fds. Attribution for the router layout: NOTICE.
#pragma once

#include <sys/types.h>

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace xenithium::supervise {

// Environment guard set on the model child so it skips supervision.
inline constexpr const char *kChildMarker = "XEN_SUPERVISED_CHILD";

struct Config {
  std::string host;
  int port = 8000;
  int auto_unload_s = 0;  // must be > 0; listen() rejects 0

  std::string child_exe;  // empty = /proc/self/exe
  std::vector<std::string> child_args;

  int ready_timeout_s = 600;
  int kill_grace_s = 30;

  std::string served_name;
  std::string admin_token;
  bool loopback_admin = true;
  std::string cors_origin;

  // Optional test seam replacing fork/execve.
  std::function<bool(const std::vector<std::string> &args, const std::vector<std::pair<std::string, std::string>> &env, std::string &err, pid_t *pid)>
      spawner;
};

enum class State { serving, draining, sleeping, asleep, loading, drained };

const char *state_name(State s);

bool is_child();

class Supervisor {
 public:
  explicit Supervisor(Config cfg);
  ~Supervisor();
  Supervisor(const Supervisor &) = delete;
  Supervisor &operator=(const Supervisor &) = delete;

  bool listen(std::string &err);
  void run();
  void stop();
  State state() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::supervise
