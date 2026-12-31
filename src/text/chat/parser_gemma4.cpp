// Xenithium · Gemma 4's reasoning + tool-call output parser.
#include "chat_internal.hpp"

namespace xenithium::text::chat::detail {

namespace {

// The markers are special tokens the server keeps as text (Detokenizer::keep_special). The reply is any order of
//   <|channel>NAME\n reasoning <channel|>          its first line, the channel's name, is dropped, and the whitespace around
//   <|tool_call>call:NAME{key:value,...}<tool_call|>
//   text                                            the answer
// A value is <|"|>text<|"|> (taken as it is), {key:value,...}, [value,...] or a bare word: a number, true, false, null, else
// its text. A key is bare or quoted. The end of the reply closes an open call, which keeps its complete arguments. A call to
// a function the request does not offer is dropped, as is every call without tools (or with tool_choice "none": then the
// text stays as it is). Whitespace between the answer and a call is dropped.
inline constexpr std::string_view kThinkOpen = "<|channel>", kThinkClose = "<channel|>", kCallOpen = "<|tool_call>", kCallClose = "<tool_call|>",
                                  kQuote = "<|\"|>";

class ArgReader {
 public:
  explicit ArgReader(std::string_view s) : s_(s) {}
  // The pairs up to the closing brace or the first incomplete one; the text starts behind the opening brace.
  Value pairs(int depth = 0) {
    Value o = Value::object();
    for (skip(); at_ < s_.size() && s_[at_] != '}'; skip()) {
      std::string key;
      if (!word(key, ":")) return complete_ = false, o;
      skip();
      if (at_ >= s_.size() || s_[at_] != ':') return complete_ = false, o;
      ++at_;
      Value v;
      if (!value(v, depth)) return complete_ = false, o;
      o.set(std::string(py_strip(key)), std::move(v));
      skip();
      if (at_ < s_.size() && s_[at_] == ',') ++at_;
      else if (at_ < s_.size() && s_[at_] != '}') return complete_ = false, o;
    }
    if (at_ >= s_.size()) complete_ = false;
    else ++at_;
    return o;
  }

 private:
  static constexpr int kMaxDepth = 64;
  void skip() { at_ = skip_space(s_, at_); }
  // A quoted string, or the text up to one of `ends`.
  bool word(std::string &out, std::string_view ends, bool *quoted = nullptr) {
    skip();
    if (quoted) *quoted = false;
    if (starts_with(s_.substr(at_), kQuote)) {
      const size_t from = at_ + kQuote.size(), to = s_.find(kQuote, from);
      if (to == npos) return false;
      out = s_.substr(from, to - from), at_ = to + kQuote.size();
      if (quoted) *quoted = true;
      return true;
    }
    const size_t to = s_.find_first_of(ends, at_);
    if (to == npos) return false;
    out = s_.substr(at_, to - at_), at_ = to;
    return true;
  }
  bool value(Value &v, int depth) {
    skip();
    if (at_ >= s_.size() || depth > kMaxDepth) return false;
    if (s_[at_] == '{') {
      ++at_;
      v = pairs(depth + 1);
      return complete_;
    }
    if (s_[at_] == '[') {
      v = Value::array();
      for (++at_, skip(); at_ < s_.size() && s_[at_] != ']'; skip()) {
        Value x;
        if (!value(x, depth + 1)) return false;
        v.push(std::move(x));
        skip();
        if (at_ < s_.size() && s_[at_] == ',') ++at_;
        else if (at_ < s_.size() && s_[at_] != ']') return false;
      }
      if (at_ >= s_.size()) return false;
      ++at_;
      return true;
    }
    std::string t;
    bool quoted = false;
    if (!word(t, ",}]", &quoted)) return false;
    if (quoted) return v = Value::string(std::move(t)), true;
    t = std::string(py_strip(t));
    // a JSON scalar (a number keeps its digits), else the text as written
    if (Value j; !t.empty() && json::parse(t, j) && !j.is_array() && !j.is_object() && !j.is_string())
      v = j.is_number() ? number_lexeme(t, j.num) : std::move(j);
    else v = Value::string(std::move(t));
    return true;
  }

  std::string_view s_;
  size_t at_ = 0;
  bool complete_ = true;
};

class Gemma4Parser final : public text::OutputParser {
 public:
  Gemma4Parser(bool tools, const Value *schemas, bool suppress) : tools_(tools), suppress_(suppress), schemas_(schemas) {}

  void feed(std::string_view text, std::vector<text::Delta> &out) override {
    out_ = &out;
    buf_ += text;
    drain(false);
  }
  void finish(std::vector<text::Delta> &out) override {
    out_ = &out;
    drain(true);
    if (in_ == In::call) end_call();
    if (!called_) emit(text::Delta::content, held_);
    held_.clear(), think_.clear();
  }
  int tool_calls() const override { return calls_; }
  bool tool_markup() const override { return called_; }

 private:
  enum class In : uint8_t { text, name, think, call };

  void drain(bool final) {
    const std::string_view b = buf_;
    size_t from = 0, i = 0;
    while (i < b.size()) {
      if (b[i] != '<') {
        ++i;
        continue;
      }
      const std::string_view rest = b.substr(i);
      std::string_view hit;
      bool partial = false;
      for (const std::string_view m : {kThinkOpen, kThinkClose, kCallOpen, kCallClose, kQuote}) {
        if (starts_with(rest, m)) hit = m;
        partial |= rest.size() < m.size() && starts_with(m, rest);
      }
      if (hit.empty() && partial && !final) break;
      if (hit.empty()) {
        ++i;
        continue;
      }
      take(b.substr(from, i - from));
      mark(hit);
      from = i += hit.size();
    }
    take(b.substr(from, i - from));
    buf_.erase(0, i);
  }

  void mark(std::string_view m) {
    if (in_ == In::call) {
      // a marker inside a quoted argument is its text
      if (m == kQuote) quoted_ = !quoted_, call_ += m;
      else if (quoted_) call_ += m;
      else if (m == kCallClose) end_call();
      else if (m == kCallOpen) end_call(), in_ = In::call;
      return;
    }
    if (m == kThinkOpen) in_ = In::name, think_.clear();
    else if (m == kThinkClose) in_ = In::text, think_.clear();  // the whitespace held at the reasoning's end
    else if (m == kCallOpen) in_ = In::call, call_.clear(), quoted_ = false;
    else if (m == kQuote) take(m);
  }

  void take(std::string_view t) {
    if (t.empty()) return;
    if (in_ == In::call) {
      call_ += t;
      return;
    }
    if (in_ == In::name) {
      const size_t nl = t.find('\n');
      if (nl == npos) return;
      in_ = In::think, fresh_ = true;
      t.remove_prefix(nl + 1);
    }
    if (in_ == In::think) return hold(think_, t, text::Delta::reasoning, fresh_);
    if (suppress_) return emit(text::Delta::content, t);
    bool never = false;
    hold(held_, t, text::Delta::content, called_ ? fresh_text_ : never);
  }

  // Emits the text but its trailing whitespace, which waits for what follows; fresh: leading whitespace is dropped.
  void hold(std::string &held, std::string_view t, text::Delta::Kind kind, bool &fresh) {
    held += t;
    if (fresh) held.erase(0, skip_space(held, 0));
    const size_t end = last_nonspace_end(held);
    if (end == 0) return;
    fresh = false;
    emit(kind, std::string_view(held).substr(0, end));
    held.erase(0, end);
  }

  void emit(text::Delta::Kind kind, std::string_view t) {
    if (t.empty()) return;
    if (!out_->empty() && out_->back().kind == kind) out_->back().text += t;
    else out_->push_back({kind, std::string(t), 0});
  }

  void end_call() {
    in_ = In::text, quoted_ = false;
    std::string body;
    body.swap(call_);
    if (suppress_) return;
    std::string_view s = body;
    s.remove_prefix(skip_space(s, 0));
    if (starts_with(s, "call:")) s.remove_prefix(5);
    const size_t brace = s.find('{');
    const std::string name(py_strip(s.substr(0, brace)));
    if (name.empty() || !tools_ || !known(name)) return;
    Value args = brace == npos ? Value::object() : ArgReader(s.substr(brace + 1)).pairs();
    fix_arg_types(args, schemas_, name);
    called_ = fresh_text_ = true;
    held_.clear();
    out_->push_back({text::Delta::tool_start, name, calls_});
    out_->push_back({text::Delta::tool_args, json::dump(args, json::Style::python), calls_});
    ++calls_;
  }

  bool known(const std::string &name) const {
    if (!schemas_ || !schemas_->is_array()) return true;
    for (const auto &t : schemas_->arr) {
      const Value *f = t.get_object("function");
      const std::string *n = f ? f->get_string("name") : nullptr;
      if (n && *n == name) return true;
    }
    return false;
  }

  const bool tools_, suppress_;
  const Value *schemas_;
  std::vector<text::Delta> *out_ = nullptr;
  std::string buf_, held_, think_, call_;
  In in_ = In::text;
  bool quoted_ = false, fresh_ = false, fresh_text_ = false, called_ = false;
  int calls_ = 0;
};

}  // namespace

std::unique_ptr<text::OutputParser> make_gemma4_parser(bool tools, const Value *schemas, bool suppress) {
  return std::make_unique<Gemma4Parser>(tools, schemas, suppress);
}

}  // namespace xenithium::text::chat::detail
