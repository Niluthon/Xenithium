// Gate: arch gemma4's forward pass on a loaded checkpoint (argv[1], XEN_GEMMA4_MODEL, or ~/models/gemma4-26b-a4b-qat-w4a16).
//   calls      a prompt in calls of other sizes: the same logits bit for bit, past the sliding window and the ring's wrap
//   steps      a reply by steps: a row alone, among other slots and as several rows of its slot: the same bits
//   rollback   rows dropped by keep(): the continuation has the bits of one that never ran them
//   prompt vs step   the same row by a prompt call and by a step: the arithmetic differs in summation order only (KL bound)
//   prompt log-probs the step model's prefill_rows: every prompt row once, in order, with the bits of a prompt that ends there
// Development: --trace TOKENS HID.npy compares the residual after each layer with a reference's (float32
// [layers + 1][16][hidden], the last 16 rows of the file's first chunk); --lp TOKENS OUT.xlp dumps every row's top 20 (--lp-steps: by decode steps);
// --drafts DRAFTER TOKENS REF compares the drafter's tokens with a reference's;
// --bench DEPTH times calls and steps at that position, --profile DEPTH by kernel.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/gemma4/drafter.hpp"
#include "xenithium/arch/gemma4/model.hpp"
#include "xenithium/arch/gemma4/step_model.hpp"
#include "xenithium/eval/logprobs.hpp"
#include "xenithium/eval/reference.hpp"
#include "xenithium/text/tokenizer.hpp"

namespace g = xenithium::arch::gemma4;
namespace ev = xenithium::eval;
using Row = std::vector<float>;

namespace {

int g_checks = 0, g_failures = 0;
void expect(bool ok, const std::string &what) {
  ++g_checks, g_failures += !ok;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
}
std::string num(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.3g", v);
  return b;
}

int32_t argmax(const Row &r) { return static_cast<int32_t>(std::max_element(r.begin(), r.end()) - r.begin()); }
double lse(const Row &r) {
  const double m = *std::max_element(r.begin(), r.end());
  double s = 0;
  for (float x : r) s += std::exp(x - m);
  return m + std::log(s);
}
double kl(const Row &a, const Row &b) {
  const double za = lse(a), zb = lse(b);
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += std::exp(a[i] - za) * ((a[i] - za) - (b[i] - zb));
  return s;
}

struct Bench {
  g::Model &m;
  size_t V() const { return static_cast<size_t>(m.config().vocab); }
  Row row(int r = 0) {
    Row o(V());
    m.logits(r, 1, o.data());
    return o;
  }
  // the prompt in calls of `call` rows; the last row's logits
  Row prompt(int slot, const std::vector<int32_t> &t, int call) {
    m.begin(slot);
    for (size_t i = 0; i < t.size(); i += static_cast<size_t>(call))
      m.prefill(slot, t.data() + i, static_cast<int>(std::min(t.size() - i, static_cast<size_t>(call))), i + static_cast<size_t>(call) >= t.size());
    return row();
  }
};

void trace(g::Model &m, const std::string &tokens, const std::string &npy) {
  const auto t = ev::read_tokens(tokens).at(0);
  std::ifstream f(npy, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string b = ss.str();
  const size_t H = static_cast<size_t>(m.config().hidden), L = static_cast<size_t>(m.config().layers) + 1, n = L * 16 * H;
  if (b.size() < n * 4) throw std::runtime_error(npy + ": size");
  std::vector<float> ref(n);
  std::memcpy(ref.data(), b.data() + b.size() - n * 4, n * 4);
  m.begin(0);
  m.trace(static_cast<int>(t.size()) - 16, 16);
  m.prefill(0, t.data(), static_cast<int>(t.size()));
  const auto got = m.traced();
  m.trace(0, 0);
  for (size_t l = 0; l < L; ++l) {
    double e = 0, s = 0, worst = 0;
    for (size_t r = 0; r < 16; ++r) {
      double er = 0, sr = 0;
      for (size_t i = 0; i < H; ++i) {
        const double x = ref[(l * 16 + r) * H + i], d = got[(l * 16 + r) * H + i] - x;
        er += d * d, sr += x * x;
      }
      e += er, s += sr, worst = std::max(worst, std::sqrt(er / sr));
    }
    std::printf("  layer %2zu: relative error %.4f, worst row %.4f\n", l, std::sqrt(e / s), worst);
  }
}

// by_steps: the rows come from decode steps of 32 rows, not from prompt calls (the two sum in different orders).
void dump(g::Model &m, const std::string &tokens, const std::string &out, bool by_steps) {
  ev::LpSet set;
  set.k = 20;
  Row z(static_cast<size_t>(m.config().vocab) * g::kStepRows);
  for (const auto &t : ev::read_tokens(tokens)) {
    std::vector<ev::LpRow> rows;
    m.begin(0);
    double nll = 0;
    const auto score = [&](size_t at, int k) {
      m.logits(0, k, z.data());
      for (int i = 0; i < k; ++i) {
        const Row x(z.begin() + i * m.config().vocab, z.begin() + (i + 1) * m.config().vocab);
        const size_t next = at + static_cast<size_t>(i) + 1;
        ev::LpRow w = ev::top_logprobs(x.data(), m.config().vocab, set.k, next < t.size() ? t[next] : argmax(x));
        nll -= w.target_lp;
        rows.push_back(std::move(w));
      }
    };
    const int call = by_steps ? g::kStepRows : m.options().prefill_chunk;
    for (size_t at = 0; at < t.size(); at += static_cast<size_t>(call)) {
      const int n = static_cast<int>(std::min(t.size() - at, static_cast<size_t>(call)));
      if (by_steps) {
        std::vector<g::Model::Row> in;
        for (int r = 0; r < n; ++r) in.push_back({0, t[at + static_cast<size_t>(r)]});
        m.step(in);
        score(at, n);
        continue;
      }
      m.prefill(0, t.data() + at, n, false);
      for (int r = 0; r < n; r += g::kStepRows) {
        const int k = std::min(n - r, g::kStepRows);
        m.prefill_head(r, k);
        score(at + static_cast<size_t>(r), k);
      }
    }
    std::printf("  %zu rows, ppl %.4f\n", t.size(), std::exp(nll / static_cast<double>(t.size())));
    set.chunks.push_back(std::move(rows));
  }
  std::string err;
  if (!ev::write_lp(out, set, &err)) throw std::runtime_error(err);
}

// The drafter against a reference's drafts from prefixes of the file's first chunk: int32 n, depth, n x (length, drafts).
void drafts(xenithium::Fabric &fab, g::Model &m, const std::string &dir, const std::string &tokens, const std::string &ref) {
  const auto t = ev::read_tokens(tokens).at(0);
  std::ifstream f(ref, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string b = ss.str();
  std::vector<int32_t> v(b.size() / 4);
  std::memcpy(v.data(), b.data(), v.size() * 4);
  const int n = v.at(0), depth = v.at(1);
  g::Drafter d(fab, m, dir, 16);
  const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  double ms = 0;
  std::vector<int> same(static_cast<size_t>(depth)), right(static_cast<size_t>(depth));
  for (int i = 0; i < n; ++i) {
    const int32_t *r = v.data() + 2 + i * (depth + 1);
    const int len = r[0];
    m.begin(0);
    m.prefill(0, t.data(), len - 1, false);
    d.keep_hidden(0, len - 2);
    int32_t p = 0;
    m.prefill_head(0, 1), m.picks(1, &p);  // the prompt call is done
    const double a = now();
    const auto got = d.draft({{0, t[static_cast<size_t>(len) - 1], depth}}).at(0);
    ms += (now() - a) / n;
    for (int j = 0; j < depth; ++j) {
      same[static_cast<size_t>(j)] += got.at(static_cast<size_t>(j)) == r[1 + j];
      right[static_cast<size_t>(j)] += static_cast<size_t>(len + j) < t.size() && got[static_cast<size_t>(j)] == t[static_cast<size_t>(len + j)];
    }
  }
  for (int j = 0; j < depth; ++j) std::printf("  draft %d: %d of %d as the reference's, %d the text's token\n", j + 1, same[static_cast<size_t>(j)], n, right[static_cast<size_t>(j)]);
  std::printf("  %.2f ms for %d passes\n", ms, depth);
}

// Times: a prompt call of a chunk and steps of 1, 4, 16 and 32 rows, wall and card time by kernel.
void bench(g::Model &m, int64_t depth) {
  const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  const int chunk = m.options().prefill_chunk;
  std::vector<int32_t> t(static_cast<size_t>(chunk));
  for (int i = 0; i < chunk; ++i) t[static_cast<size_t>(i)] = 1000 + (i * 7919) % 90000;
  int32_t p[g::kStepRows];
  const auto report = [&](const std::string &what, int n, double wall) {
    double sum = 0;
    std::string s;
    for (const auto &k : m.kernel_times()) sum += k.ms / n, s += std::string(k.name) + " " + num(k.ms / n) + ", ";
    std::printf("%s: %.2f ms wall, %.2f ms on the card: %s\n", what.c_str(), wall / n, sum, s.c_str());
  };
  m.begin(0);
  while (m.length(0) + chunk <= depth) m.prefill(0, t.data(), chunk), m.picks(1, p);
  m.kernel_times();
  double a = now();
  for (int i = 0; i < 4; ++i) m.keep(0, depth), m.prefill(0, t.data(), chunk), m.picks(1, p);
  report("prompt call of " + std::to_string(chunk) + " rows at " + std::to_string(depth), 4, now() - a);
  for (const int rows : {1, 4, 16, 32}) {
    std::vector<g::Model::Row> r;
    for (int i = 0; i < rows; ++i) r.push_back({0, t[static_cast<size_t>(i * 13)]});
    for (int i = 0; i < 4; ++i) m.keep(0, depth), m.step(r), m.picks(rows, p);
    m.kernel_times();
    a = now();
    double submit = 0;
    for (int i = 0; i < 30; ++i) {
      m.keep(0, depth);
      const double b = now();
      m.step(r);
      submit += (now() - b) / 30;
      m.picks(rows, p);
    }
    report("step of " + std::to_string(rows) + " rows (submitted in " + num(submit) + " ms)", 30, now() - a);
  }
}

void cases(g::Model &m, const std::vector<int32_t> &text) {
  Bench b{m};
  const int window = m.config().window, chunk = m.options().prefill_chunk;
  // calls
  const size_t len = static_cast<size_t>(2 * (window + chunk) + 77);
  const std::vector<int32_t> longp(text.begin(), text.begin() + static_cast<ptrdiff_t>(std::min(len, text.size())));
  const Row whole = b.prompt(0, longp, chunk);
  expect(std::isfinite(lse(whole)), "a prompt of " + std::to_string(longp.size()) + " tokens in calls of " + std::to_string(chunk) + ": finite logits");
  for (int call : {chunk / 2, 333, 100}) expect(b.prompt(1, longp, call) == whole, "in calls of " + std::to_string(call) + ": the same bits");

  // steps: the slots hold prompts of unlike lengths; slot 0's reply alone, then beside the others
  const int slots = std::min(m.options().slots, 4), reply = 24;
  const auto part = [&](int s) { return std::vector<int32_t>(longp.begin(), longp.end() - 37 * s * s - 5 * s); };
  std::vector<std::vector<Row>> alone(static_cast<size_t>(slots));
  std::vector<std::vector<int32_t>> tok(static_cast<size_t>(slots));
  for (int s = 0; s < slots; ++s) {
    tok[static_cast<size_t>(s)] = {argmax(b.prompt(s, part(s), chunk))};
    for (int i = 0; i < reply; ++i) {
      m.step({{s, tok[static_cast<size_t>(s)].back()}});
      alone[static_cast<size_t>(s)].push_back(b.row());
      int32_t p = -1;
      m.picks(1, &p);
      if (p != argmax(alone[static_cast<size_t>(s)].back())) expect(false, "the card's pick is the logits' argmax");
      tok[static_cast<size_t>(s)].push_back(p);
    }
  }
  int off = 0;
  for (int s = 0; s < slots; ++s) b.prompt(s, part(s), chunk);
  for (int i = 0; i < reply; ++i) {
    std::vector<g::Model::Row> rows;
    for (int s = slots - 1; s >= 0; --s) rows.push_back({s, tok[static_cast<size_t>(s)][static_cast<size_t>(i)]});
    m.step(rows);
    for (int r = 0; r < slots; ++r) off += b.row(r) != alone[static_cast<size_t>(slots - 1 - r)][static_cast<size_t>(i)];
  }
  expect(off == 0, std::to_string(slots) + " slots in one step, " + std::to_string(reply) + " steps: each row as alone (" + std::to_string(off) + " rows off)");

  // several rows a slot, and rows that are rolled back
  for (int per : {3, 8, 17}) {
    off = 0;
    b.prompt(0, part(0), chunk);
    const int64_t base = m.length(0);
    for (int i = 0; i < reply;) {
      const int good = std::min(per / 2 + 1, reply - i);
      std::vector<g::Model::Row> rows;
      for (int j = 0; j < per; ++j) rows.push_back({0, j < good ? tok[0][static_cast<size_t>(i + j)] : 1000 + 7 * j});
      m.step(rows);
      for (int j = 0; j < good; ++j) off += b.row(j) != alone[0][static_cast<size_t>(i + j)];
      i += good;
      m.keep(0, base + i);
    }
    expect(off == 0, std::to_string(per) + " rows of one slot a step, the wrong ones rolled back: each kept row as alone (" + std::to_string(off) + " rows off)");
  }

  // prompt log-probs (StepModelAdapter::prefill_rows, what the engine calls for prompt_logprobs and echo): two calls, the
  // second one 77 rows, so the head runs over whole and part runs of a step's rows
  {
    g::StepModelAdapter a(m);
    const std::vector<int32_t> p(longp.begin(), longp.begin() + chunk + 77);
    const size_t V = b.V();
    const std::vector<size_t> probe = {0, 31, 32, static_cast<size_t>(chunk) - 1, static_cast<size_t>(chunk), static_cast<size_t>(chunk) + 63, p.size() - 1};
    std::vector<Row> got(probe.size());
    size_t seen = 0;
    bool in_order = true;
    a.begin(1);
    for (size_t at = 0; at < p.size(); at += static_cast<size_t>(chunk)) {
      const int n = static_cast<int>(std::min(p.size() - at, static_cast<size_t>(chunk)));
      a.prefill_rows(1, p.data() + at, n, -1, [&](int row0, int rows, const float *z) {
        in_order &= at + static_cast<size_t>(row0) == seen && rows >= 1 && rows <= g::kStepRows;
        for (size_t i = 0; i < probe.size(); ++i)
          if (probe[i] >= seen && probe[i] < seen + static_cast<size_t>(rows)) got[i].assign(z + (probe[i] - seen) * V, z + (probe[i] - seen + 1) * V);
        seen += static_cast<size_t>(rows);
      });
    }
    const int32_t pick = a.prefill_pick();
    Row last;
    a.prefill_logits(last);
    expect(in_order && seen == p.size(), "prompt log-probs: every one of " + std::to_string(p.size()) + " prompt rows once, in order (" + std::to_string(seen) + ")");
    expect(last == got.back() && pick == argmax(last), "prompt log-probs: the prompt's own pick and logits are its last row's");
    off = 0;
    for (size_t i = 0; i < probe.size(); ++i)
      off += b.prompt(0, std::vector<int32_t>(p.begin(), p.begin() + static_cast<ptrdiff_t>(probe[i]) + 1), chunk) != got[i];
    expect(off == 0, "prompt log-probs: rows 0, 31, 32, " + std::to_string(chunk - 1) + ", " + std::to_string(chunk) + ", " + std::to_string(chunk + 63) + " and the last have the bits of a prompt that ends there (" +
                         std::to_string(off) + " rows off)");
  }

  // a prompt call over the reply: another order of sums, so rounding apart (the authors' own bf16 run is 0.027 mean from
  // their fp32 run on the 26B-A4B)
  std::vector<int32_t> all = part(0);
  all.insert(all.end(), tok[0].begin(), tok[0].begin() + reply);
  b.prompt(1, all, chunk);
  const int last = static_cast<int>((all.size() - 1) % static_cast<size_t>(chunk)) + 1;  // the rows of its last call
  if (last < reply) throw std::logic_error("the reply crosses a prompt call");
  m.prefill_head(last - reply, reply);
  double sum = 0;
  for (int i = 0; i < reply; ++i) sum += kl(alone[0][static_cast<size_t>(i)], b.row(i)) / reply;
  expect(sum < 0.027, "the rows of steps by prompt calls: mean KL " + num(sum) + " (< 0.027)");
}

// The model on `cards` cards: the checks, or one of the modes.
void run(const xenithium::l0::Loader &loader, int cards, const std::string &dir, const std::string &mode, int argc, char **argv) {
  xenithium::Fabric fab(loader, cards == 2 ? std::vector<size_t>{0, 1} : std::vector<size_t>{0}, mode == "--profile");
  g::ModelOptions o;
  o.slots = mode.empty() ? 4 : 1, o.context = 8192, o.prefill_chunk = 1024;
  g::Model m(fab, dir, o);
  const auto &s = m.load_stats();
  std::printf("%d card(s): loaded in %.1f s (dense %.1f, experts %.1f), %.2f GiB a card\n", cards, s.total_s, s.dense_s, s.experts_s, s.vram_gib);
  for (const std::string &n : m.load_notes()) std::printf("  %s\n", n.c_str());
  if (mode == "--trace") {
    trace(m, argv[3], argv[4]);
    return;
  }
  if (mode == "--bench" || mode == "--profile") {
    bench(m, std::atoll(argv[3]));
    return;
  }
  if (mode == "--drafts" && argc > 5) {
    drafts(fab, m, argv[3], argv[4], argv[5]);
    return;
  }
  if (mode == "--lp" || mode == "--lp-steps") {
    dump(m, argv[3], argv[4], mode == "--lp-steps");
    return;
  }
  xenithium::text::Tokenizer tok;
  std::string err;
  if (!tok.load(dir, err)) throw std::runtime_error(err);
  std::ifstream f(std::string(XENITHIUM_SOURCE_DIR) + "/src/text/tokenizer.cpp");
  std::stringstream ss;
  ss << "<bos><|turn>user\nWhat does this file do?\n\n" << f.rdbuf();
  cases(m, tok.encode(ss.str()));
}

}  // namespace

int main(int argc, char **argv) {
  const char *home = std::getenv("HOME"), *env = std::getenv("XEN_GEMMA4_MODEL");
  const std::string dir = argc > 1 ? argv[1] : env && *env ? env : std::string(home ? home : "") + "/models/gemma4-26b-a4b-qat-w4a16";
  if (!std::filesystem::exists(dir + "/config.json")) {
    std::printf("[SKIP] gemma4-model: %s not present\n", dir.c_str());
    return 0;
  }
  try {
    const auto loader = xenithium::l0::Loader::open();
    const std::string mode = argc > 3 ? argv[2] : "";
    // one card, then two when they are there; XEN_GEMMA4_CARDS names one of the setups
    const char *want = std::getenv("XEN_GEMMA4_CARDS");
    for (const int cards : {1, 2}) {
      if (want && *want ? std::atoi(want) != cards : cards == 2 && !mode.empty()) continue;
      if (static_cast<size_t>(cards) > loader.size()) {
        std::printf("[SKIP] gemma4-model on two cards: one card visible\n");
        continue;
      }
      run(loader, cards, dir, mode, argc, argv);
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures != 0;
}
