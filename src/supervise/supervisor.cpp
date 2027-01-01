// Xenithium · Auto-unload supervisor implementation.
#include "xenithium/supervise/supervisor.hpp"

#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/prctl.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <signal.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "xenithium/server/http.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/sha256.hpp"

extern char **environ;

namespace xenithium::supervise {
namespace {

using clock = std::chrono::steady_clock;

int64_t unix_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

constexpr std::string_view kConsolePrefix = "/xenithium/v1/";
constexpr std::string_view kBearer = "Bearer ";
constexpr int kProbeIntervalMs = 200;
constexpr int kEventsPingMs = 5000;
constexpr int kEarlyDeathMs = 5000;
constexpr int kMaxLoadAttempts = 3;
constexpr size_t kMaxEvents = 64;

std::string_view bearer_of(const http::Request &req) {
  const std::string *h = req.header("authorization");
  if (!h) return req.header("x-api-key") ? std::string_view(*req.header("x-api-key")) : std::string_view{};
  if (!std::string_view(*h).starts_with(kBearer)) return {};
  return std::string_view(*h).substr(kBearer.size());
}

// Loopback trust does not apply to requests carrying reverse-proxy or browser Origin headers.
bool relayed_doubt(const http::Request &req) {
  static constexpr std::array<std::string_view, 6> kProxyHeaders = {"forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip", "via"};
  for (const http::Header &h : req.headers)
    for (std::string_view p : kProxyHeaders)
      if (h.name == p) return true;
  return req.header("origin") != nullptr;
}

bool is_generation_path(std::string_view p) {
  if (!p.starts_with("/v1/")) return false;
  return !(p == "/v1/models" || p.starts_with("/v1/models/"));
}

std::string error_body(int status, std::string_view message, std::string_view type) {
  std::string s = "{\"error\":{\"message\":";
  json::write_string(message, s);
  s += ",\"type\":";
  json::write_string(type, s);
  s += ",\"param\":null,\"code\":";
  s += std::to_string(status);
  s += "}}";
  return s;
}

struct Conn {
  int fd = -1;
  bool loopback = false;
  std::string address;
  std::string in;
  http::RequestParser parser;
  std::string out;
  bool close_when_flushed = false;
  bool cont_sent = false;
  bool cur_keep_alive = true;  // saved before parser.reset()

  int up_fd = -1;
  bool relaying = false;
  bool up_connecting = false;
  bool up_sending = false;
  bool up_done = false;
  bool keep_open_upstream = false;
  bool relay_is_generation = false;
  std::string up_send;

  bool buffered = false;
  bool buffered_gen = false;
  std::string buffered_request;

  bool events = false;
  clock::time_point last_ping{};
};

bool default_spawner(const std::vector<std::string> &args, const std::vector<std::pair<std::string, std::string>> &env_add, std::string &err, pid_t *pid) {
  const pid_t p = fork();
  if (p < 0) {
    err = std::string("fork: ") + std::strerror(errno);
    return false;
  }
  if (p == 0) {
    setsid();
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() == 1) _exit(1);  // parent died between fork and prctl
    // Unblock signals masked for the supervisor's signalfd; execve preserves the signal mask.
    sigset_t unblock;
    sigemptyset(&unblock);
    sigprocmask(SIG_SETMASK, &unblock, nullptr);
    for (const auto &[k, v] : env_add) setenv(k.c_str(), v.c_str(), 1);
    std::vector<char *> argv;
    argv.reserve(args.size() + 1);
    for (const std::string &a : args) argv.push_back(const_cast<char *>(a.c_str()));
    argv.push_back(nullptr);
    execve(args[0].c_str(), argv.data(), environ);
    _exit(127);
  }
  *pid = p;
  return true;
}

}  // namespace

const char *state_name(State s) {
  switch (s) {
    case State::serving: return "serving";
    case State::draining: return "draining";
    case State::sleeping: return "sleeping";
    case State::asleep: return "asleep";
    case State::loading: return "loading";
    case State::drained: return "drained";
  }
  return "?";
}

bool is_child() { return util::env_set(kChildMarker); }

struct Supervisor::Impl {
  explicit Impl(Config c) : cfg(std::move(c)) {
    started_at_ms = unix_ms();
    spawn = cfg.spawner ? std::move(cfg.spawner) : default_spawner;
  }

  Config cfg;
  std::function<bool(const std::vector<std::string> &, const std::vector<std::pair<std::string, std::string>> &, std::string &, pid_t *)> spawn;

  int epfd = -1, listen_fd = -1, wake_fd = -1, sig_fd = -1;
  std::atomic<bool> stopping{false};
  int64_t started_at_ms = 0;

  std::atomic<State> state{State::asleep};
  pid_t child_pid = -1;
  int child_port = 0;
  bool child_spawned = false;
  bool child_ready = false;
  bool killing = false;
  bool kill_for_drain = false;
  bool kill_sent = false;
  int load_attempts = 0;
  clock::time_point spawn_time{}, kill_time{}, last_activity{}, last_probe{};
  int probe_fd = -1;
  bool drain_requested = false;
  int64_t drain_deadline_ms = 0;
  size_t in_flight = 0;

  std::unordered_map<int, std::unique_ptr<Conn>> conns;
  std::unordered_map<int, Conn *> up_owner;
  std::vector<int> buffer_order;

  void ep_add(int fd, uint32_t events) {
    epoll_event ev{};
    ev.events = events;
    ev.data.fd = fd;
    if (epoll_ctl(epfd, EPOLL_CTL_ADD, fd, &ev) < 0) std::fprintf(stderr, "supervise: epoll_add(%d): %s\n", fd, std::strerror(errno));
  }
  void ep_mod(int fd, uint32_t events) {
    epoll_event ev{};
    ev.events = events;
    ev.data.fd = fd;
    epoll_ctl(epfd, EPOLL_CTL_MOD, fd, &ev);
  }
  void ep_del(int fd) { epoll_ctl(epfd, EPOLL_CTL_DEL, fd, nullptr); }

  static void set_nonblock(int fd) {
    const int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
  }

  static uint32_t conn_events(const Conn &c) {
    uint32_t ev = EPOLLIN | EPOLLRDHUP;
    if (!c.out.empty()) ev |= EPOLLOUT;
    return ev;
  }

  void track_conn(Conn &c) { ep_add(c.fd, conn_events(c)); }
  void refresh_conn(Conn &c) {
    if (c.fd < 0) return;
    ep_mod(c.fd, conn_events(c));
  }

  bool listen(std::string &err) {
    if (cfg.auto_unload_s <= 0) {
      err = "auto_unload_s must be above 0 to supervise";
      return false;
    }
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    addrinfo *res = nullptr;
    const std::string port = std::to_string(cfg.port);
    if (int rc = getaddrinfo(cfg.host.empty() ? nullptr : cfg.host.c_str(), port.c_str(), &hints, &res); rc != 0) {
      err = std::string("getaddrinfo: ") + gai_strerror(rc);
      return false;
    }
    for (addrinfo *ai = res; ai; ai = ai->ai_next) {
      const int fd = socket(ai->ai_family, ai->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, ai->ai_protocol);
      if (fd < 0) continue;
      const int one = 1;
      setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
      if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 128) == 0) {
        listen_fd = fd;
        break;
      }
      err = std::string("bind/listen: ") + std::strerror(errno);
      close(fd);
    }
    freeaddrinfo(res);
    if (listen_fd < 0) {
      if (err.empty()) err = "no usable address";
      return false;
    }

    epfd = epoll_create1(EPOLL_CLOEXEC);
    wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGCHLD);
    sigaddset(&mask, SIGTERM);
    sigaddset(&mask, SIGINT);
    sigprocmask(SIG_BLOCK, &mask, nullptr);
    sig_fd = signalfd(-1, &mask, SFD_NONBLOCK | SFD_CLOEXEC);
    if (epfd < 0 || wake_fd < 0 || sig_fd < 0) {
      err = std::string("epoll/eventfd/signalfd: ") + std::strerror(errno);
      return false;
    }
    signal(SIGPIPE, SIG_IGN);  // a client that went away mid-answer is an EPIPE, not a death
    ep_add(listen_fd, EPOLLIN);
    ep_add(wake_fd, EPOLLIN);
    ep_add(sig_fd, EPOLLIN);
    return true;
  }

  void stop() {
    stopping = true;
    uint64_t one = 1;
    if (wake_fd >= 0) [[maybe_unused]] const ssize_t rc = write(wake_fd, &one, sizeof one);  // interrupt the epoll wait
  }

  int pick_free_port() {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return 0;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    int port = 0;
    if (bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) == 0) {
      socklen_t len = sizeof a;
      if (getsockname(fd, reinterpret_cast<sockaddr *>(&a), &len) == 0) port = ntohs(a.sin_port);
    }
    close(fd);
    return port;
  }

  void spawn_child() {
    if (child_spawned) return;
    child_port = pick_free_port();
    if (child_port == 0) {
      std::fprintf(stderr, "supervise: could not pick a loopback port for the model child\n");
      fail_buffer(503, "the model child could not be started");
      state = State::asleep;
      return;
    }
    // Strip user --host/--port so the child binds the internal loopback port.
    std::vector<std::string> args;
    args.push_back(cfg.child_exe.empty() ? std::string("/proc/self/exe") : cfg.child_exe);
    for (size_t i = 0; i < cfg.child_args.size(); ++i) {
      if ((cfg.child_args[i] == "--host" || cfg.child_args[i] == "--port") && i + 1 < cfg.child_args.size()) {
        ++i;
        continue;
      }
      args.push_back(cfg.child_args[i]);
    }
    args.push_back("--host");
    args.push_back("127.0.0.1");
    args.push_back("--port");
    args.push_back(std::to_string(child_port));
    const std::vector<std::pair<std::string, std::string>> env_add{{kChildMarker, "1"}};
    std::string err;
    pid_t pid = -1;
    if (!spawn(args, env_add, err, &pid)) {
      std::fprintf(stderr, "supervise: could not start the model child: %s\n", err.c_str());
      fail_buffer(503, "the model child could not be started");
      state = State::asleep;
      return;
    }
    child_pid = pid;
    child_spawned = true;
    child_ready = false;
    killing = false;
    kill_for_drain = false;
    kill_sent = false;
    spawn_time = clock::now();
    last_probe = clock::time_point{};  // probe at once
    state = State::loading;
    std::fprintf(stderr, "supervise: model child started (pid %d, internal port %d)\n", pid, child_port);
  }

  void signal_child(int sig) {
    if (child_pid > 0) kill(child_pid, sig);
  }

  void start_sleep(bool for_drain) {
    if (!child_spawned) {
      state = for_drain ? State::drained : State::asleep;
      return;
    }
    killing = true;
    kill_for_drain = for_drain;
    kill_time = clock::now();
    signal_child(SIGTERM);
    state = State::sleeping;
    std::fprintf(stderr, "supervise: %s: stopping the model child (pid %d)\n", for_drain ? "drain" : "idle", child_pid);
  }

  void reap_child() {
    int status = 0;
    if (waitpid(child_pid, &status, WNOHANG) != child_pid) return;
    child_spawned = false;
    child_ready = false;
    close_probe();
    const bool was_killing = killing;
    const bool for_drain = kill_for_drain;
    const bool was_loading = state == State::loading;
    const auto died_after = std::chrono::duration_cast<std::chrono::milliseconds>(clock::now() - spawn_time).count();
    killing = false;
    kill_for_drain = false;
    if (for_drain || state == State::draining) {
      state = State::drained;
      std::fprintf(stderr, "supervise: drained: the model child is stopped for good; restart the server to serve again\n");
    } else if (was_loading && !child_ready && died_after < kEarlyDeathMs && load_attempts < kMaxLoadAttempts) {
      ++load_attempts;
      std::fprintf(stderr, "supervise: the model child died %lld ms after starting without binding; retrying on a new port (attempt %d)\n", static_cast<long long>(died_after), load_attempts);
      spawn_child();
      return;
    } else if (was_loading) {
      std::fprintf(stderr, "supervise: the model child failed to start (it died %lld ms after spawning)\n", static_cast<long long>(died_after));
      fail_buffer(503, "the model failed to start");
      state = State::asleep;
    } else if (was_killing) {
      state = State::asleep;
      std::fprintf(stderr, "supervise: the model child is stopped; the cards are free (asleep)\n");
    } else {
      state = State::asleep;
      std::fprintf(stderr, "supervise: the model child died while serving; the cards are free, the next request starts it again\n");
    }
    if (!buffer_order.empty()) maybe_wake();
  }

  void maybe_wake() {
    if (state == State::asleep && !buffer_order.empty()) {
      load_attempts = 0;
      spawn_child();
    }
  }

  void fail_buffer(int status, std::string_view message) {
    for (int fd : buffer_order) {
      auto it = conns.find(fd);
      if (it == conns.end()) continue;
      Conn &c = *it->second;
      const std::string body = error_body(status, message, "ServiceUnavailableError");
      respond(c, c.cur_keep_alive, status, "application/json", body, cors() + "Retry-After: 30\r\n");
      c.buffered = false;
      c.close_when_flushed = true;
      refresh_conn(c);
    }
    buffer_order.clear();
  }

  std::string cors() const {
    if (cfg.cors_origin.empty()) return {};
    return "Access-Control-Allow-Origin: " + cfg.cors_origin + "\r\n";
  }

  void run() {
    spawn_child();
    std::array<epoll_event, kMaxEvents> events;
    while (!stopping) {
      const int n = epoll_wait(epfd, events.data(), static_cast<int>(events.size()), next_timeout_ms());
      if (n < 0) {
        if (errno == EINTR) continue;
        break;
      }
      for (int i = 0; i < n; ++i) dispatch(events[i]);
      tick();
    }
    shutdown_child();
  }

  int next_timeout_ms() {
    const auto now = clock::now();
    int64_t best = 1000;
    auto sooner = [&](clock::time_point deadline, int64_t span_ms) {
      const int64_t left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      if (left < best) best = std::max<int64_t>(0, std::min<int64_t>(left, span_ms));
    };
    if (state == State::loading) {
      sooner(last_probe + std::chrono::milliseconds(kProbeIntervalMs), kProbeIntervalMs);
      sooner(spawn_time + std::chrono::seconds(cfg.ready_timeout_s), static_cast<int64_t>(cfg.ready_timeout_s) * 1000);
    } else if (state == State::serving && !drain_requested) {
      sooner(last_activity + std::chrono::seconds(cfg.auto_unload_s), static_cast<int64_t>(cfg.auto_unload_s) * 1000);
    } else if (state == State::sleeping) {
      sooner(kill_time + std::chrono::seconds(cfg.kill_grace_s), static_cast<int64_t>(cfg.kill_grace_s) * 1000);
    }
    for (auto &[fd, c] : conns)
      if (c->events && !c->relaying) sooner(c->last_ping + std::chrono::milliseconds(kEventsPingMs), kEventsPingMs);
    return static_cast<int>(best);
  }

  void tick() {
    // Poll waitpid here as well as on SIGCHLD: another thread may consume a process-directed SIGCHLD.
    if (child_spawned) reap_child();
    const auto now = clock::now();
    switch (state.load()) {
      case State::loading:
        if (std::chrono::duration_cast<std::chrono::seconds>(now - spawn_time).count() >= cfg.ready_timeout_s) {
          std::fprintf(stderr, "supervise: the model child did not come up within %d s\n", cfg.ready_timeout_s);
          killing = true;
          signal_child(SIGTERM);
          fail_buffer(503, "the model did not load in time");
          state = State::sleeping;
          kill_time = now;
        } else if (probe_fd < 0 && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_probe).count() >= kProbeIntervalMs) {
          start_probe();
        }
        break;
      case State::serving:
        if (drain_requested) {
          if (in_flight == 0 && buffer_order.empty()) start_sleep(true);
        } else if (in_flight == 0 && buffer_order.empty() && std::chrono::duration_cast<std::chrono::seconds>(now - last_activity).count() >= cfg.auto_unload_s) {
          start_sleep(false);
        }
        break;
      case State::draining:
        if (in_flight == 0 && buffer_order.empty() && child_spawned) start_sleep(true);
        break;
      case State::sleeping:
        if (!kill_sent && std::chrono::duration_cast<std::chrono::seconds>(now - kill_time).count() >= cfg.kill_grace_s) {
          std::fprintf(stderr, "supervise: the model child ignored SIGTERM for %d s; forcing it down\n", cfg.kill_grace_s);
          kill_sent = true;
          signal_child(SIGKILL);
        }
        break;
      case State::asleep:
      case State::drained:
        break;
    }
    if (state != State::serving)
      for (auto &[fd, c] : conns)
        if (c->events && !c->relaying && std::chrono::duration_cast<std::chrono::milliseconds>(now - c->last_ping).count() >= kEventsPingMs) ping_events(*c);
  }

  void dispatch(const epoll_event &ev) {
    const int fd = ev.data.fd;
    if (fd == listen_fd) return accept_conn();
    if (fd == wake_fd) return;
    if (fd == sig_fd) return handle_signals();
    if (fd == probe_fd) return handle_probe(ev);
    if (auto it = conns.find(fd); it != conns.end()) return handle_conn(*it->second, ev);
    if (auto it = up_owner.find(fd); it != up_owner.end()) return handle_up(*it->second, ev, fd);
  }

  void handle_signals() {
    signalfd_siginfo si;
    while (read(sig_fd, &si, sizeof si) == sizeof si) {
      if (si.ssi_signo == SIGCHLD) {
        if (child_spawned) reap_child();
      } else {
        stopping = true;
      }
    }
  }

  void accept_conn() {
    for (;;) {
      sockaddr_storage ss{};
      socklen_t len = sizeof ss;
      const int fd = accept4(listen_fd, reinterpret_cast<sockaddr *>(&ss), &len, SOCK_NONBLOCK | SOCK_CLOEXEC);
      if (fd < 0) return;
      auto c = std::make_unique<Conn>();
      c->fd = fd;
      c->loopback = peer_loopback(ss);
      char text[INET6_ADDRSTRLEN] = {};
      if (ss.ss_family == AF_INET) inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in *>(&ss)->sin_addr, text, sizeof text);
      else if (ss.ss_family == AF_INET6) inet_ntop(AF_INET6, &reinterpret_cast<sockaddr_in6 *>(&ss)->sin6_addr, text, sizeof text);
      c->address = text;
      Conn &ref = *c;
      conns.emplace(fd, std::move(c));
      track_conn(ref);
    }
  }

  static bool peer_loopback(const sockaddr_storage &ss) {
    if (ss.ss_family == AF_INET) return (ntohl(reinterpret_cast<const sockaddr_in *>(&ss)->sin_addr.s_addr) >> 24) == 127;
    if (ss.ss_family == AF_INET6) {
      const auto &a = reinterpret_cast<const sockaddr_in6 *>(&ss)->sin6_addr;
      return IN6_IS_ADDR_LOOPBACK(&a) || (IN6_IS_ADDR_V4MAPPED(&a) && a.s6_addr[12] == 127);
    }
    return false;
  }

  void handle_conn(Conn &c, const epoll_event &ev) {
    if (ev.events & (EPOLLERR | EPOLLHUP)) {
      close_conn(c);
      return;
    }
    if (ev.events & EPOLLOUT) {
      if (!flush_conn(c)) return;  // a write error or close_when_flushed ended it
    }
    if (ev.events & (EPOLLIN | EPOLLRDHUP)) {
      char buf[65536];
      bool eof = false;
      for (;;) {
        const ssize_t n = read(c.fd, buf, sizeof buf);
        if (n > 0) {
          c.in.append(buf, static_cast<size_t>(n));
          if (!c.relaying && !c.buffered && !parse_request(c)) return;
        } else if (n == 0) {
          eof = true;
          break;
        } else {
          if (errno == EAGAIN || errno == EWOULDBLOCK) break;
          eof = true;
          break;
        }
      }
      if (eof) {
        close_conn(c);
        return;
      }
      // A half-close ends an idle or parked connection; an active relay still needs its response delivered.
      if (!c.relaying && (ev.events & EPOLLRDHUP) && (c.buffered || c.in.empty())) {
        close_conn(c);
        return;
      }
    }
    if (c.fd >= 0) refresh_conn(c);
  }

  bool parse_request(Conn &c) {
    for (;;) {
      const http::RequestParser::Status st = c.parser.feed(c.in);
      if (st == http::RequestParser::Status::need_more) {
        if (c.parser.wants_continue() && !c.cont_sent) {
          c.cont_sent = true;
          c.out += "HTTP/1.1 100 Continue\r\n\r\n";
          refresh_conn(c);
        }
        return true;
      }
      if (st == http::RequestParser::Status::error) {
        const int status = c.parser.error_status() ? c.parser.error_status() : 400;
        respond(c, true, status, "application/json", error_body(status, c.parser.error_message(), "BadRequestError"));
        c.close_when_flushed = true;
        refresh_conn(c);
        return false;
      }
      const http::Request req = c.parser.request();
      c.cur_keep_alive = req.keep_alive;
      const size_t consumed = c.parser.consumed();
      c.parser.reset();
      c.cont_sent = false;
      c.in.erase(0, std::min(consumed, c.in.size()));
      route(c, req);
      if (c.close_when_flushed || c.relaying || c.buffered) return true;
      if (c.in.empty()) return true;
    }
  }

  void route(Conn &c, const http::Request &req) {
    const std::string_view p = req.path;
    const bool ka = req.keep_alive;
    const bool get = req.method == "GET";
    const bool head = req.method == "HEAD";
    if (req.method == "OPTIONS") return respond_head_only(c, ka, 204, "", 0, cors_preflight());
    if (p == "/health" || p == "/ping") {
      if (!get && !head) return respond(c, ka, 405, "application/json", error_body(405, "Method Not Allowed", "MethodNotAllowed"));
      return respond(c, ka, 200, "", "", cors(), head);
    }
    if (p == std::string(kConsolePrefix) + "status") {
      if (!get && !head) return respond(c, ka, 405, "application/json", error_body(405, "Method Not Allowed", "MethodNotAllowed"));
      return respond(c, ka, 200, "application/json", status_body(), cors(), head);
    }
    if (p == std::string(kConsolePrefix) + "drain") {
      if (req.method != "POST") return respond(c, ka, 405, "application/json", error_body(405, "Method Not Allowed", "MethodNotAllowed"));
      return handle_drain(c, req);
    }
    if (p == std::string(kConsolePrefix) + "events") {
      if (!get && !head) return respond(c, ka, 405, "application/json", error_body(405, "Method Not Allowed", "MethodNotAllowed"));
      return open_events(c, req, head);
    }
    if (p == "/v1/models" || (p.starts_with("/v1/models/") && get)) {
      if (state == State::serving || state == State::draining) return start_relay(c, req, false);
      return respond(c, ka, 200, "application/json", models_body(), cors(), head);
    }
    if (drain_requested || state == State::drained)
      return respond(c, ka, 503, "application/json", error_body(503, generation_refusal(), "ServiceUnavailableError"), cors() + "Retry-After: 30\r\n");
    if (state == State::serving) return start_relay(c, req, is_generation_path(p));
    return buffer_request(c, req);
  }

  std::string generation_refusal() const {
    return drain_requested ? "The server is draining for a restart and takes no new requests; retry after it is back."
                           : "The server is restarting its model and takes no new requests; retry shortly.";
  }

  void respond(Conn &c, bool ka, int status, std::string_view type, const std::string &body, std::string_view extra = "", bool head_only = false) {
    std::string out;
    http::write_head(out, status, type, body.size(), ka, extra);
    if (!head_only) out += body;
    c.out += out;
    if (!ka) c.close_when_flushed = true;
    refresh_conn(c);
  }
  void respond_head_only(Conn &c, bool ka, int status, std::string_view type, size_t len, std::string_view extra) {
    std::string out;
    http::write_head(out, status, type, len, ka, extra);
    c.out += out;
    if (!ka) c.close_when_flushed = true;
    refresh_conn(c);
  }

  std::string cors_preflight() const {
    if (cfg.cors_origin.empty()) return {};
    return "Access-Control-Allow-Origin: " + cfg.cors_origin + "\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Authorization, Content-Type, OpenAI-Beta, x-api-key, anthropic-version\r\n"
           "Access-Control-Max-Age: 86400\r\n";
  }

  std::string status_body() const {
    json::Value v = json::Value::object();
    v.set("schema", json::Value::string("xenithium.status/1"));
    v.set("state", json::Value::string(state_name(state)));
    v.set("started_at_ms", json::Value::integer(started_at_ms));
    v.set("uptime_s", json::Value::integer((unix_ms() - started_at_ms) / 1000));
    json::Value model = json::Value::object();
    model.set("id", json::Value::string(cfg.served_name));
    v.set("model", std::move(model));
    json::Value queue = json::Value::object();
    queue.set("running", json::Value::integer(static_cast<int64_t>(in_flight)));
    queue.set("waiting", json::Value::integer(static_cast<int64_t>(buffer_order.size())));
    queue.set("limit", json::Value::integer(0));
    v.set("queue", std::move(queue));
    v.set("cards", json::Value::array());
    v.set("supervised", json::Value::boolean(true));
    v.set("auto_unload_s", json::Value::integer(cfg.auto_unload_s));
    return json::dump(v);
  }

  std::string models_body() const {
    json::Value v = json::Value::object();
    v.set("object", json::Value::string("list"));
    json::Value list = json::Value::array();
    json::Value m = json::Value::object();
    m.set("id", json::Value::string(cfg.served_name));
    m.set("object", json::Value::string("model"));
    m.set("created", json::Value::integer(unix_ms() / 1000));
    m.set("owned_by", json::Value::string("xenithium"));
    list.push(std::move(m));
    v.set("data", std::move(list));
    return json::dump(v);
  }

  void handle_drain(Conn &c, const http::Request &req) {
    const bool ka = req.keep_alive;
    if (!is_admin(c, req))
      return respond(c, ka, 401, "application/json", error_body(401, "This endpoint is for admins: send Authorization: Bearer <the server's admin token (XEN_ADMIN_TOKEN)>, or call it from a program on this machine.", "AuthenticationError"));
    long long timeout_s = 60;
    if (!req.body.empty()) {
      json::Value body;
      if (!json::parse(req.body, body) || !body.is_object())
        return respond(c, ka, 400, "application/json", error_body(400, "the drain body must be a JSON object: {\"timeout_s\": N}", "BadRequestError"));
      if (const json::Value *t = body.get("timeout_s"); t && t->is_number()) timeout_s = static_cast<long long>(t->num);
    }
    if (!drain_requested) {
      drain_requested = true;
      drain_deadline_ms = unix_ms() + timeout_s * 1000;
      std::fprintf(stderr, "supervise: draining: new requests get 503 (deadline in %lld s)\n", timeout_s);
      if (state == State::serving && in_flight == 0 && buffer_order.empty()) start_sleep(true);
    }
    json::Value v = json::Value::object();
    v.set("schema", json::Value::string("xenithium.drain/1"));
    v.set("state", json::Value::string("draining"));
    v.set("running", json::Value::integer(static_cast<int64_t>(in_flight)));
    v.set("waiting", json::Value::integer(static_cast<int64_t>(buffer_order.size())));
    v.set("deadline_at_ms", json::Value::integer(drain_deadline_ms));
    respond(c, ka, 202, "application/json", json::dump(v), cors());
  }

  bool is_admin(const Conn &c, const http::Request &req) const {
    if (!cfg.admin_token.empty() && util::equal_constant_time(bearer_of(req), cfg.admin_token)) return true;
    return cfg.loopback_admin && c.loopback && !relayed_doubt(req);
  }

  void open_events(Conn &c, const http::Request &req, bool head) {
    c.events = true;
    c.last_ping = clock::now();
    if (state == State::serving || state == State::draining) {
      start_upstream(c, reconstruct(req, true), true);
      return;
    }
    if (!head) {
      std::string out = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n";
      if (!cfg.cors_origin.empty()) out += "Access-Control-Allow-Origin: " + cfg.cors_origin + "\r\n";
      out += std::string("Connection: ") + (req.keep_alive ? "keep-alive" : "close") + "\r\nServer: xenithium\r\n\r\n";
      out += ": keep-alive\r\n\r\n";
      c.out += out;
    }
    refresh_conn(c);
  }

  void ping_events(Conn &c) {
    c.last_ping = clock::now();
    if (!c.relaying) {
      c.out += ": keep-alive\r\n\r\n";
      refresh_conn(c);
    }
  }

  // Inject Connection: close (except for SSE) so upstream EOF marks the end of the response without parsing it.
  std::string reconstruct(const http::Request &req, bool keep_open) const {
    std::string out = req.method + " " + req.target + " HTTP/1.1\r\n";
    for (const http::Header &h : req.headers) {
      if (h.name == "connection" || h.name == "expect" || h.name == "transfer-encoding" || h.name == "content-length") continue;
      out += h.name + ": " + h.value + "\r\n";
    }
    out += "Content-Length: " + std::to_string(req.body.size()) + "\r\n";
    if (!keep_open) out += "Connection: close\r\n";
    out += "\r\n";
    out += req.body;
    return out;
  }

  void start_relay(Conn &c, const http::Request &req, bool is_generation) {
    begin_relay(c, reconstruct(req, false), is_generation);
  }

  void begin_relay(Conn &c, std::string bytes, bool is_generation) {
    if (is_generation) {
      last_activity = clock::now();
      ++in_flight;
    }
    c.relay_is_generation = is_generation;
    start_upstream(c, std::move(bytes), false);
  }

  void start_upstream(Conn &c, std::string request_bytes, bool keep_open) {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
      std::fprintf(stderr, "supervise: could not reach the model child: %s\n", std::strerror(errno));
      return fail_relay(c, "the model child is not reachable");
    }
    c.up_fd = fd;
    c.up_connecting = true;
    c.up_sending = false;
    c.up_done = false;
    c.keep_open_upstream = keep_open;
    c.up_send = std::move(request_bytes);
    c.relaying = true;
    up_owner.emplace(fd, &c);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(static_cast<uint16_t>(child_port));
    const int rc = connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
    if (rc == 0) {
      c.up_connecting = false;
      ep_add(fd, EPOLLOUT | EPOLLERR | EPOLLHUP);  // must register before begin_send() can ep_mod()
      begin_send(c);
    } else if (errno == EINPROGRESS) {
      ep_add(fd, EPOLLOUT | EPOLLERR | EPOLLHUP);
    } else {
      std::fprintf(stderr, "supervise: connect to the model child failed: %s\n", std::strerror(errno));
      close_upstream(c);
      fail_relay(c, "the model child is not reachable");
    }
  }

  void begin_send(Conn &c) {
    c.up_sending = true;
    flush_upstream(c);
  }

  void flush_upstream(Conn &c) {
    while (!c.up_send.empty()) {
      const ssize_t n = write(c.up_fd, c.up_send.data(), c.up_send.size());
      if (n > 0) {
        c.up_send.erase(0, static_cast<size_t>(n));
      } else {
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          ep_mod(c.up_fd, EPOLLOUT | EPOLLERR | EPOLLHUP);
          return;
        }
        std::fprintf(stderr, "supervise: writing the request to the model child failed: %s\n", std::strerror(errno));
        close_upstream(c);
        fail_relay(c, "the model child did not take the request");
        return;
      }
    }
    c.up_sending = false;
    ep_mod(c.up_fd, EPOLLIN | EPOLLERR | EPOLLHUP | EPOLLRDHUP);
  }

  // Returns true if the relay ended (c may have been destroyed by finish_relay).
  bool drain_upstream(Conn &c, int fd) {
    char buf[65536];
    for (;;) {
      const ssize_t n = read(fd, buf, sizeof buf);
      if (n > 0) {
        c.out.append(buf, static_cast<size_t>(n));
        refresh_conn(c);
      } else if (n == 0) {
        c.up_done = true;
        close_upstream(c);
        finish_relay(c);
        return true;
      } else {
        if (errno == EAGAIN || errno == EWOULDBLOCK) return false;
        c.up_done = true;
        close_upstream(c);
        finish_relay(c);
        return true;
      }
    }
  }

  void handle_up(Conn &c, const epoll_event &ev, int fd) {
    if (c.up_connecting) {
      int err = 0;
      socklen_t len = sizeof err;
      getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
      c.up_connecting = false;
      if (err == 0) {
        begin_send(c);
      } else {
        std::fprintf(stderr, "supervise: connect to the model child failed: %s\n", std::strerror(err));
        close_upstream(c);
        fail_relay(c, "the model child is not reachable");
      }
      return;
    }
    if (c.up_done) return;
    // Drain any buffered bytes before closing on EPOLLHUP/EPOLLERR so the tail of the response is not lost.
    if (ev.events & (EPOLLERR | EPOLLHUP)) {
      if (drain_upstream(c, fd)) return;
      c.up_done = true;
      close_upstream(c);
      finish_relay(c);
      return;
    }
    if ((ev.events & EPOLLOUT) && c.up_sending) {
      flush_upstream(c);
      if (c.up_fd < 0) return;
      if (c.up_sending) return;
    }
    if (ev.events & (EPOLLIN | EPOLLRDHUP)) drain_upstream(c, fd);
  }

  void close_upstream(Conn &c) {
    if (c.up_fd >= 0) {
      up_owner.erase(c.up_fd);
      ep_del(c.up_fd);
      close(c.up_fd);
      c.up_fd = -1;
    }
    c.up_connecting = false;
    c.up_sending = false;
    c.up_send.clear();
  }

  void fail_relay(Conn &c, std::string_view message) {
    if (c.relay_is_generation && in_flight) --in_flight;
    c.relaying = false;
    c.relay_is_generation = false;
    respond(c, true, 502, "application/json", error_body(502, message, "BadGatewayError"));
    c.close_when_flushed = true;
    refresh_conn(c);
  }

  // Close immediately if already flushed; otherwise EPOLLOUT in flush_conn() will close it.
  void end_conn(Conn &c) {
    if (c.out.empty()) {
      close_conn(c);
    } else {
      c.close_when_flushed = true;
      refresh_conn(c);
    }
  }

  void finish_relay(Conn &c) {
    const bool was_gen = c.relay_is_generation;
    if (was_gen && in_flight) --in_flight;
    c.relaying = false;
    c.relay_is_generation = false;
    if (was_gen) last_activity = clock::now();
    if (c.keep_open_upstream) {
      c.events = false;
      end_conn(c);
      return;
    }
    end_conn(c);
  }

  void buffer_request(Conn &c, const http::Request &req) {
    c.buffered = true;
    c.buffered_gen = is_generation_path(req.path);
    c.buffered_request = reconstruct(req, false);
    if (c.buffered_gen) last_activity = clock::now();
    buffer_order.push_back(c.fd);
    std::fprintf(stderr, "supervise: a request arrived while the model is %s; holding it\n", state_name(state));
    maybe_wake();
  }

  void flush_buffer() {
    std::vector<int> order;
    order.swap(buffer_order);
    for (int fd : order) {
      auto it = conns.find(fd);
      if (it == conns.end()) continue;
      Conn &c = *it->second;
      if (!c.buffered) continue;
      c.buffered = false;
      const bool gen = c.buffered_gen;
      std::string bytes = std::move(c.buffered_request);
      c.buffered_request.clear();
      begin_relay(c, std::move(bytes), gen);
    }
  }

  void close_probe() {
    if (probe_fd >= 0) {
      ep_del(probe_fd);
      close(probe_fd);
      probe_fd = -1;
    }
  }

  void start_probe() {
    if (probe_fd >= 0 || state != State::loading || child_port == 0) return;
    last_probe = clock::now();
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return;
    probe_fd = fd;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(static_cast<uint16_t>(child_port));
    const int rc = connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
    if (rc == 0) {
      close_probe();
      child_ready_now();
      return;
    }
    if (errno == EINPROGRESS) {
      ep_add(fd, EPOLLOUT | EPOLLERR | EPOLLHUP);
      return;
    }
    close_probe();  // refused: the child has not bound yet; retry after the interval
  }

  void handle_probe(const epoll_event &ev) {
    const int fd = ev.data.fd;
    int err = 0;
    socklen_t len = sizeof err;
    getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
    close_probe();
    if (err == 0 && state == State::loading) child_ready_now();
  }

  void child_ready_now() {
    child_ready = true;
    load_attempts = 0;
    last_activity = clock::now();
    state = State::serving;
    std::fprintf(stderr, "supervise: the model child is up (internal port %d); serving\n", child_port);
    if (!buffer_order.empty()) flush_buffer();
  }

  bool flush_conn(Conn &c) {
    while (!c.out.empty()) {
      const ssize_t n = write(c.fd, c.out.data(), c.out.size());
      if (n > 0) {
        c.out.erase(0, static_cast<size_t>(n));
      } else {
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          refresh_conn(c);
          return true;
        }
        close_conn(c);
        return false;
      }
    }
    if (c.close_when_flushed) {
      close_conn(c);
      return false;
    }
    refresh_conn(c);
    return true;
  }

  void close_conn(Conn &c) {
    if (c.fd < 0) return;
    const int fd = c.fd;
    if (c.buffered) std::erase(buffer_order, fd);
    if (c.relaying) {
      close_upstream(c);
      if (c.relay_is_generation && in_flight) --in_flight;
    }
    ep_del(fd);
    close(fd);
    c.fd = -1;
    c.relaying = false;
    c.buffered = false;
    conns.erase(fd);  // destroys c; must be last
  }

  void shutdown_child() {
    if (!child_spawned) return;
    std::fprintf(stderr, "supervise: stopping: taking the model child down\n");
    killing = true;
    signal_child(SIGTERM);
    for (int i = 0; i < cfg.kill_grace_s * 10 && child_spawned; ++i) {
      int status = 0;
      if (waitpid(child_pid, &status, WNOHANG) == child_pid) {
        child_spawned = false;
        return;
      }
      usleep(100 * 1000);
    }
    if (child_spawned) {
      std::fprintf(stderr, "supervise: the model child ignored SIGTERM; forcing it down\n");
      signal_child(SIGKILL);
      int status = 0;
      waitpid(child_pid, &status, 0);
      child_spawned = false;
    }
  }
};

Supervisor::Supervisor(Config cfg) : impl_(std::make_unique<Impl>(std::move(cfg))) {}
Supervisor::~Supervisor() = default;
bool Supervisor::listen(std::string &err) { return impl_->listen(err); }
void Supervisor::run() { impl_->run(); }
void Supervisor::stop() { impl_->stop(); }
State Supervisor::state() const { return impl_->state.load(); }

}  // namespace xenithium::supervise