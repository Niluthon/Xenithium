// Xenithium · Host tests for the auto-unload supervisor.
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/supervise/supervisor.hpp"
#include "xenithium/util/json.hpp"

using namespace xenithium;
namespace sv = xenithium::supervise;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

constexpr std::chrono::milliseconds kPoll{40};
bool wait_for(const std::function<bool()> &done, std::chrono::seconds limit) {
  const auto end = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < end) {
    if (done()) return true;
    std::this_thread::sleep_for(kPoll);
  }
  return done();
}

struct Reply {
  int status = 0;
  std::string head;
  std::string body;
};

Reply http_call(int port, const std::string &method, const std::string &target, const std::string &body = {},
                const std::vector<std::pair<std::string, std::string>> &headers = {}) {
  Reply r;
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return r;
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  timeval tv{.tv_sec = 20, .tv_usec = 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  if (connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) != 0) {
    close(fd);
    return r;
  }
  std::string req = method + " " + target + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nConnection: close\r\n";
  for (const auto &[k, v] : headers) req += k + ": " + v + "\r\n";
  if (!body.empty()) req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  req += "\r\n" + body;
  if (send(fd, req.data(), req.size(), MSG_NOSIGNAL) < 0) {
    close(fd);
    return r;
  }
  std::string resp;
  char buf[8192];
  for (ssize_t n; (n = recv(fd, buf, sizeof buf, 0)) > 0;) resp.append(buf, static_cast<size_t>(n));
  close(fd);
  const size_t head_end = resp.find("\r\n\r\n");
  if (head_end == std::string::npos) return r;
  const std::string head = resp.substr(0, head_end);
  r.head = head;
  r.body = resp.substr(head_end + 4);
  const size_t sp1 = head.find(' ');
  const size_t sp2 = head.find(' ', sp1 + 1);
  if (sp1 != std::string::npos && sp2 != std::string::npos) r.status = std::atoi(head.substr(sp1 + 1, sp2 - sp1 - 1).c_str());
  return r;
}

std::string sup_state(int port) {
  const Reply r = http_call(port, "GET", "/xenithium/v1/status");
  if (r.status != 200) return "";
  json::Value v;
  if (!json::parse(r.body, v) || !v.is_object()) return "";
  if (const json::Value *s = v.get("state"); s && s->is_string()) return s->str;
  return "";
}

bool wait_state(int port, const std::string &want, std::chrono::seconds limit) {
  return wait_for([&] { return sup_state(port) == want; }, limit);
}

std::atomic<pid_t> g_child_pid{-1};

std::optional<std::string> header_of(const std::string &head, std::string_view name) {
  size_t pos = 0;
  while (pos < head.size()) {
    const size_t line_end = head.find("\r\n", pos);
    const std::string line = head.substr(pos, line_end == std::string::npos ? std::string::npos : line_end - pos);
    pos = line_end == std::string::npos ? head.size() : line_end + 2;
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string key = line.substr(0, colon);
    for (char &c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (key == name) return line.substr(colon + 1);  // the value, with its leading space
  }
  return std::nullopt;
}

void stub_respond(int c, int status, std::string_view type, const std::string &body) {
  std::string out = "HTTP/1.1 " + std::to_string(status) + " X\r\nContent-Type: ";
  out += type;
  out += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
  out += body;
  [[maybe_unused]] const ssize_t ignored = send(c, out.data(), out.size(), MSG_NOSIGNAL);
}

void stub_events(int c) {
  const std::string out = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                          "event: state\r\ndata: {\"state\":\"serving\"}\r\n\r\n"
                          "data: stub-tick\r\n\r\n";
  [[maybe_unused]] const ssize_t ignored = send(c, out.data(), out.size(), MSG_NOSIGNAL);
}

void handle_stub_request(int c) {
  std::string buf;
  char tmp[4096];
  size_t head_end = std::string::npos;
  while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
    const ssize_t n = recv(c, tmp, sizeof tmp, 0);
    if (n <= 0) return;
    buf.append(tmp, static_cast<size_t>(n));
    if (buf.size() > (1u << 20)) return;
  }
  const std::string head = buf.substr(0, head_end);
  std::string body = buf.substr(head_end + 4);
  const size_t line_end = head.find("\r\n");
  const std::string request_line = head.substr(0, line_end == std::string::npos ? std::string::npos : line_end);
  const size_t sp1 = request_line.find(' ');
  const size_t sp2 = request_line.find(' ', sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) return;
  const std::string method = request_line.substr(0, sp1);
  const std::string target = request_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const std::string path = target.substr(0, target.find('?'));
  size_t clen = 0;
  if (const auto v = header_of(head, "content-length")) clen = std::strtoul(v->c_str(), nullptr, 10);
  while (body.size() < clen) {
    const ssize_t n = recv(c, tmp, sizeof tmp, 0);
    if (n <= 0) break;
    body.append(tmp, static_cast<size_t>(n));
  }
  if (path == "/v1/chat/completions" && method == "POST") {
    if (const auto d = header_of(head, "x-test-delay-ms")) {
      const int ms = std::atoi(d->c_str());
      if (ms > 0) usleep(static_cast<useconds_t>(ms) * 1000);
    }
    std::string marker;
    if (const auto v = header_of(head, "x-test-marker")) marker = v->substr(v->find_first_not_of(' '));
    std::string resp = "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"stub-ok\"";
    if (!marker.empty()) {
      resp += ",\"marker\":";
      json::write_string(marker, resp);
    }
    resp += "}}]}";
    stub_respond(c, 200, "application/json", resp);
  } else if (path == "/v1/models" && (method == "GET" || method == "HEAD")) {
    stub_respond(c, 200, "application/json", "{\"object\":\"list\",\"data\":[{\"id\":\"stubmodel\",\"object\":\"model\"}]}");
  } else if (path == "/xenithium/v1/events" && method == "GET") {
    stub_events(c);
  } else if (path == "/xenithium/v1/status" && method == "GET") {
    stub_respond(c, 200, "application/json", "{\"state\":\"serving\"}");
  } else {
    stub_respond(c, 404, "application/json", "{\"error\":{\"message\":\"not found\"}}");
  }
}

int run_stub_child(int port) {
  prctl(PR_SET_NAME, "xenithium-child", 0, 0, 0);
  signal(SIGPIPE, SIG_IGN);
  if (getenv("XEN_STUB_CHILD_DIE")) _exit(1);
  const int delay_env = getenv("XEN_STUB_CHILD_DELAY_MS") ? std::atoi(getenv("XEN_STUB_CHILD_DELAY_MS")) : 0;
  if (delay_env > 0) usleep(static_cast<useconds_t>(delay_env) * 1000);
  const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return 1;
  const int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) != 0 || listen(fd, 16) != 0) return 1;
  std::printf("stub-child: listening on %d\n", port);
  std::fflush(stdout);
  for (;;) {
    const int c = accept(fd, nullptr, nullptr);
    if (c < 0) break;
    handle_stub_request(c);
    close(c);
  }
  close(fd);
  return 0;
}

// Re-exec this test binary as the fake child on the port chosen by the supervisor.
pid_t spawn_test_child(const std::vector<std::string> &args, const std::vector<std::pair<std::string, std::string>> &env_add, std::string &err, pid_t *pid) {
  int port = 0;
  for (size_t i = 0; i + 1 < args.size(); ++i)
    if (args[i] == "--port") {
      port = std::atoi(args[i + 1].c_str());
      break;
    }
  if (port == 0) {
    err = "the supervisor chose no port";
    return -1;
  }
  char self[4096] = {};
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  const std::string self_path = n > 0 ? std::string(self, static_cast<size_t>(n)) : std::string(args[0]);
  const pid_t p = fork();
  if (p < 0) {
    err = std::string("fork: ") + std::strerror(errno);
    return -1;
  }
  if (p == 0) {
    setsid();
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() == 1) _exit(1);
    sigset_t unblock;
    sigemptyset(&unblock);
    sigprocmask(SIG_SETMASK, &unblock, nullptr);
    for (const auto &[k, v] : env_add) setenv(k.c_str(), v.c_str(), 1);
    std::vector<char *> child_argv = {const_cast<char *>(self_path.c_str())};
    const std::string flag = "--supervise-child", port_s = std::to_string(port);
    child_argv.push_back(const_cast<char *>(flag.c_str()));
    child_argv.push_back(const_cast<char *>(port_s.c_str()));
    child_argv.push_back(nullptr);
    execve(self_path.c_str(), child_argv.data(), environ);
    _exit(127);
  }
  *pid = p;
  g_child_pid = p;
  return p;
}

struct RunningSup {
  std::unique_ptr<sv::Supervisor> sup;
  std::thread th;
  std::promise<bool> lp;
  std::shared_future<bool> ld;
  std::string err;

  bool start(sv::Config cfg, int timeout_ms = 5000) {
    ld = lp.get_future();
    sup = std::make_unique<sv::Supervisor>(std::move(cfg));
    th = std::thread([this] {
      const bool ok = sup->listen(err);
      lp.set_value(ok);
      if (ok) sup->run();
    });
    return ld.wait_for(std::chrono::milliseconds(timeout_ms)) == std::future_status::ready && ld.get();
  }
  void stop() {
    if (sup) sup->stop();
    if (th.joinable()) th.join();
  }
};

int free_port() {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  a.sin_port = 0;
  bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
  socklen_t len = sizeof a;
  getsockname(fd, reinterpret_cast<sockaddr *>(&a), &len);
  const int port = ntohs(a.sin_port);
  close(fd);
  return port;
}

sv::Config test_config(int port, int auto_unload_s) {
  sv::Config cfg;
  cfg.host = "127.0.0.1";
  cfg.port = port;
  cfg.auto_unload_s = auto_unload_s;
  cfg.served_name = "supervised-model";
  cfg.child_args = {"--model", "/nonexistent", "--host", "0.0.0.0", "--port", std::to_string(port)};  // --host/--port must be stripped for the child
  cfg.spawner = spawn_test_child;
  return cfg;
}

bool child_gone(pid_t pid) {
  if (pid <= 0) return true;
  char path[64];
  std::snprintf(path, sizeof path, "/proc/%d", pid);
  return access(path, F_OK) != 0;
}

void test_startup_relay_local() {
  const int port = free_port();
  RunningSup rs;
  expect(rs.start(test_config(port, 3600)), "startup: the supervisor listens");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "startup: the model child comes up and the supervisor serves");

  const Reply health = http_call(port, "GET", "/health");
  expect(health.status == 200, "local: /health answers 200 without the model");
  const Reply status = http_call(port, "GET", "/xenithium/v1/status");
  expect(status.status == 200 && status.body.find("\"supervised\":true") != std::string::npos, "local: /xenithium/v1/status is the supervisor's own");
  expect(status.body.find("\"state\":\"serving\"") != std::string::npos, "local: the status reports the state");

  const Reply chat = http_call(port, "POST", "/v1/chat/completions", R"({"model":"supervised-model","messages":[]})", {{"X-Test-Marker", "relay-42"}});
  expect(chat.status == 200 && chat.body.find("stub-ok") != std::string::npos, "relay: a generation request is answered by the model child");
  expect(chat.body.find("relay-42") != std::string::npos, "relay: the request's headers reach the child intact");

  const Reply models = http_call(port, "GET", "/v1/models");
  expect(models.status == 200 && models.body.find("stubmodel") != std::string::npos, "relay: /v1/models is the child's rich list while it is up");

  const Reply events = http_call(port, "GET", "/xenithium/v1/events");
  expect(events.status == 200 && events.body.find("stub-tick") != std::string::npos, "relay: the events stream passes through the child");

  const pid_t child = g_child_pid;
  rs.stop();
  expect(wait_for([&] { return child_gone(child); }, std::chrono::seconds(10)), "stop: an orderly stop takes the model child down");
  g_child_pid = -1;
}

void test_idle_sleep_wake_replay() {
  const int port = free_port();
  RunningSup rs;
  expect(rs.start(test_config(port, 1)), "idle: the supervisor listens (auto-unload 1 s)");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "idle: the model child comes up");
  expect(wait_state(port, "asleep", std::chrono::seconds(15)), "idle: with no requests the model child is stopped and the supervisor is asleep");

  const Reply models = http_call(port, "GET", "/v1/models");
  expect(models.status == 200 && models.body.find("supervised-model") != std::string::npos && models.body.find("stubmodel") == std::string::npos,
         "idle: while asleep /v1/models is the supervisor's minimal list, not the child's");

  // A request while asleep is held, wakes the child, and is replayed once the model is up.
  std::atomic<int> wake_status{0};
  std::string wake_body;
  std::thread client([&] {
    const Reply chat = http_call(port, "POST", "/v1/chat/completions", R"({"model":"supervised-model","messages":[]})", {{"X-Test-Marker", "wake-7"}});
    wake_status = chat.status;
    wake_body = chat.body;
  });
  expect(wait_state(port, "loading", std::chrono::seconds(5)) || wait_state(port, "serving", std::chrono::seconds(5)), "wake: a held request starts the model child again");
  client.join();
  expect(wake_status == 200 && wake_body.find("stub-ok") != std::string::npos, "wake: the held request is answered once the model is up");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "wake: the supervisor serves again");
  rs.stop();
  g_child_pid = -1;
}

void test_drain() {
  const int port = free_port();
  RunningSup rs;
  expect(rs.start(test_config(port, 3600)), "drain: the supervisor listens");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "drain: the model child comes up");

  const Reply drain = http_call(port, "POST", "/xenithium/v1/drain", R"({"timeout_s":5})");
  expect(drain.status == 202 && drain.body.find("\"state\":\"draining\"") != std::string::npos, "drain: POST /xenithium/v1/drain is accepted (202)");

  const Reply refused = http_call(port, "POST", "/v1/chat/completions", R"({"model":"supervised-model","messages":[]})");
  expect(refused.status == 503, "drain: a generation request while draining is refused with 503");

  expect(wait_state(port, "drained", std::chrono::seconds(15)), "drain: once nothing is in flight the child is stopped for good");
  const Reply still = http_call(port, "POST", "/v1/chat/completions", R"({"model":"supervised-model","messages":[]})");
  expect(still.status == 503, "drain: a drained server keeps refusing generation requests");
  const Reply status = http_call(port, "GET", "/xenithium/v1/status");
  expect(status.status == 200 && status.body.find("\"state\":\"drained\"") != std::string::npos, "drain: the status still answers and says drained");
  rs.stop();
  g_child_pid = -1;
}

void test_early_death_retry() {
  const int port = free_port();
  RunningSup rs;
  sv::Config cfg = test_config(port, 3600);
  cfg.spawner = [](const std::vector<std::string> &args, const std::vector<std::pair<std::string, std::string>> &env_add, std::string &err, pid_t *pid) -> bool {
    std::vector<std::pair<std::string, std::string>> env = env_add;
    env.emplace_back("XEN_STUB_CHILD_DIE", "1");
    return spawn_test_child(args, env, err, pid);
  };
  expect(rs.start(std::move(cfg)), "retry: the supervisor listens");
  expect(wait_state(port, "asleep", std::chrono::seconds(15)), "retry: a child that dies before binding is retried, then the supervisor rests asleep");
  const Reply health = http_call(port, "GET", "/health");
  expect(health.status == 200, "retry: the supervisor still answers /health after the failed load");
  rs.stop();
}

void test_listen_and_http_basics() {
  sv::Config bad = test_config(free_port(), 0);
  sv::Supervisor sup(std::move(bad));
  std::string err;
  expect(!sup.listen(err) && !err.empty(), "config: listen() rejects auto_unload_s == 0");

  const int port = free_port();
  sv::Config cfg = test_config(port, 3600);
  cfg.cors_origin = "https://console.example";
  RunningSup rs;
  expect(rs.start(std::move(cfg)), "http: the supervisor listens");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "http: serving");

  const Reply opt = http_call(port, "OPTIONS", "/v1/chat/completions");
  expect(opt.status == 204 && opt.head.find("Access-Control-Allow-Origin: https://console.example") != std::string::npos,
         "http: OPTIONS returns 204 with CORS origin");
  expect(http_call(port, "POST", "/health").status == 405, "http: POST /health returns 405");
  expect(http_call(port, "GET", "/xenithium/v1/drain").status == 405, "http: GET /xenithium/v1/drain returns 405");
  rs.stop();
  g_child_pid = -1;
}

void test_admin_auth() {
  const int port = free_port();
  sv::Config cfg = test_config(port, 3600);
  cfg.admin_token = "test-admin-token-0123456789";
  cfg.loopback_admin = true;
  RunningSup rs;
  expect(rs.start(std::move(cfg)), "auth: the supervisor listens");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "auth: serving");

  expect(http_call(port, "POST", "/xenithium/v1/drain", R"({"timeout_s":5})", {{"X-Forwarded-For", "10.0.0.1"}}).status == 401,
         "auth: loopback trust is rejected when proxy header is present");
  expect(http_call(port, "POST", "/xenithium/v1/drain", R"({"timeout_s":5})", {{"Origin", "https://evil.example"}}).status == 401,
         "auth: loopback trust is rejected when Origin header is present");
  expect(http_call(port, "POST", "/xenithium/v1/drain", R"({"timeout_s":5})",
                   {{"X-Forwarded-For", "10.0.0.1"}, {"Authorization", "Bearer wrong-token"}}).status == 401,
         "auth: wrong bearer token returns 401");
  expect(http_call(port, "POST", "/xenithium/v1/drain", R"({"timeout_s":5})",
                   {{"X-Forwarded-For", "10.0.0.1"}, {"Authorization", "Bearer test-admin-token-0123456789"}}).status == 202,
         "auth: valid bearer token overrides relayed doubt and returns 202");
  rs.stop();
  g_child_pid = -1;

  const int port2 = free_port();
  sv::Config cfg2 = test_config(port2, 3600);
  cfg2.loopback_admin = false;
  RunningSup rs2;
  expect(rs2.start(std::move(cfg2)), "auth: loopback_admin=false listens");
  expect(wait_state(port2, "serving", std::chrono::seconds(10)), "auth: loopback_admin=false serving");
  expect(http_call(port2, "POST", "/xenithium/v1/drain", R"({"timeout_s":5})").status == 401,
         "auth: loopback_admin=false rejects unauthenticated loopback drain");
  rs2.stop();
  g_child_pid = -1;
}

void test_asleep_events_and_buffered_disconnect() {
  const int port = free_port();
  sv::Config cfg = test_config(port, 1);
  cfg.spawner = [](const std::vector<std::string> &args, const std::vector<std::pair<std::string, std::string>> &env_add, std::string &err, pid_t *pid) -> bool {
    std::vector<std::pair<std::string, std::string>> env = env_add;
    env.emplace_back("XEN_STUB_CHILD_DELAY_MS", "600");
    return spawn_test_child(args, env, err, pid);
  };
  RunningSup rs;
  expect(rs.start(std::move(cfg)), "asleep: the supervisor listens");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "asleep: initial serving");
  expect(wait_state(port, "asleep", std::chrono::seconds(15)), "asleep: transitions to asleep");

  // Local SSE stream while asleep returns 200 text/event-stream and an initial keep-alive comment.
  {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    timeval tv{.tv_sec = 5, .tv_usec = 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    const bool connected = connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) == 0;
    const std::string req = "GET /xenithium/v1/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    if (connected) [[maybe_unused]] const ssize_t sent = send(fd, req.data(), req.size(), MSG_NOSIGNAL);
    char buf[1024] = {};
    const ssize_t n = connected ? recv(fd, buf, sizeof buf - 1, 0) : -1;
    close(fd);
    const std::string chunk(buf, n > 0 ? static_cast<size_t>(n) : 0);
    expect(chunk.find("200 OK") != std::string::npos && chunk.find("text/event-stream") != std::string::npos && chunk.find(": keep-alive") != std::string::npos,
           "asleep: /xenithium/v1/events serves local SSE keep-alive while asleep");
  }

  // Send a request while asleep, then disconnect before the delayed child finishes loading.
  {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) == 0) {
      const std::string body = R"({"model":"supervised-model","messages":[]})";
      const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
      [[maybe_unused]] const ssize_t sent = send(fd, req.data(), req.size(), MSG_NOSIGNAL);
      wait_state(port, "loading", std::chrono::seconds(5));
    }
    close(fd);
  }
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "asleep: supervisor finishes waking after buffered client disconnects");
  const Reply after = http_call(port, "POST", "/v1/chat/completions", R"({"model":"supervised-model","messages":[]})");
  expect(after.status == 200 && after.body.find("stub-ok") != std::string::npos, "asleep: subsequent request succeeds after dropped buffered client");
  rs.stop();
  g_child_pid = -1;
}

void test_child_crash_recovery() {
  const int port = free_port();
  RunningSup rs;
  expect(rs.start(test_config(port, 3600)), "crash: the supervisor listens");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "crash: initial serving");

  const pid_t victim = g_child_pid;
  expect(victim > 0 && kill(victim, SIGKILL) == 0, "crash: killed child while serving");
  expect(wait_state(port, "asleep", std::chrono::seconds(10)), "crash: supervisor transitions to asleep after unexpected child death");

  const Reply r = http_call(port, "POST", "/v1/chat/completions", R"({"model":"supervised-model","messages":[]})");
  expect(r.status == 200 && r.body.find("stub-ok") != std::string::npos, "crash: next request wakes a fresh child and succeeds");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "crash: supervisor is serving again");
  rs.stop();
  g_child_pid = -1;
}

void test_inflight_drain() {
  const int port = free_port();
  RunningSup rs;
  expect(rs.start(test_config(port, 3600)), "inflight-drain: the supervisor listens");
  expect(wait_state(port, "serving", std::chrono::seconds(10)), "inflight-drain: serving");

  std::atomic<int> inflight_status{0};
  std::thread client([&] {
    const Reply r = http_call(port, "POST", "/v1/chat/completions", R"({"model":"supervised-model","messages":[]})", {{"X-Test-Delay-Ms", "400"}});
    inflight_status = r.status;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));

  const Reply drain = http_call(port, "POST", "/xenithium/v1/drain", R"({"timeout_s":5})");
  expect(drain.status == 202 && drain.body.find("\"running\":1") != std::string::npos, "inflight-drain: drain accepts while 1 request is in flight");
  expect(http_call(port, "POST", "/v1/chat/completions", R"({"model":"supervised-model","messages":[]})").status == 503,
         "inflight-drain: new request is refused with 503 while draining");

  client.join();
  expect(inflight_status == 200, "inflight-drain: in-flight request completes with 200");
  expect(wait_state(port, "drained", std::chrono::seconds(10)), "inflight-drain: transitions to drained after in-flight finishes");
  rs.stop();
  g_child_pid = -1;
}

}  // namespace

static int supervise_child_port(int argc, char **argv) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--supervise-child") return std::atoi(argv[i + 1]);
  return -1;
}

int main(int argc, char **argv) {
  if (const int port = supervise_child_port(argc, argv); port >= 0) return run_stub_child(port);
  test_startup_relay_local();
  test_idle_sleep_wake_replay();
  test_drain();
  test_early_death_retry();
  test_listen_and_http_basics();
  test_admin_auth();
  test_asleep_events_and_buffered_disconnect();
  test_child_crash_recovery();
  test_inflight_drain();
  std::printf("%s\n", g_failures == 0 ? "supervise: all tests passed" : "supervise: FAILURES");
  return g_failures == 0 ? 0 : 1;
}