#include "xenithium/fitq/container.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace xenithium::fitq {

namespace {

[[noreturn]] void fail(const std::string &path, const std::string &what) {
  throw std::runtime_error("fitq " + path + ": " + what);
}

uint32_t le32(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t le64(const uint8_t *p) {
  uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}

int64_t as_i64(const json::Value &v, const std::string &what) {
  if (!v.is_number() || !v.is_int()) throw std::runtime_error("fitq: " + what + " is not an integer");
  try {
    size_t pos = 0;
    const long long x = std::stoll(v.str, &pos, 10);
    if (pos != v.str.size()) throw std::invalid_argument("trailing");
    return static_cast<int64_t>(x);
  } catch (const std::exception &) {
    throw std::runtime_error("fitq: " + what + " is not a 64-bit integer");
  }
}

uint64_t as_u64(const json::Value &v, const std::string &what) {
  if (!v.is_number() || !v.is_int()) throw std::runtime_error("fitq: " + what + " is not an integer");
  if (!v.str.empty() && v.str[0] == '-') throw std::runtime_error("fitq: " + what + " is negative");
  try {
    size_t pos = 0;
    const unsigned long long x = std::stoull(v.str, &pos, 10);
    if (pos != v.str.size()) throw std::invalid_argument("trailing");
    return static_cast<uint64_t>(x);
  } catch (const std::exception &) {
    throw std::runtime_error("fitq: " + what + " is not a 64-bit unsigned integer");
  }
}

double as_double(const json::Value &v, const std::string &what) {
  if (!v.is_number()) throw std::runtime_error("fitq: " + what + " is not a number");
  if (v.is_int()) return static_cast<double>(as_i64(v, what));
  try {
    size_t pos = 0;
    const double x = std::stod(v.str, &pos);
    if (pos != v.str.size()) throw std::invalid_argument("trailing");
    return x;
  } catch (const std::exception &) {
    throw std::runtime_error("fitq: " + what + " is not a number");
  }
}

std::string scalar_text(const json::Value &v) {
  if (v.is_string()) return v.str;
  if (v.is_number()) return v.str;
  if (v.is_bool()) return v.b ? "true" : "false";
  if (v.is_null()) return "";
  return {};
}

void pread_all(int fd, uint64_t offset, void *dst, uint64_t bytes, const std::string &path) {
  auto *p = static_cast<uint8_t *>(dst);
  while (bytes) {
    const ssize_t n = ::pread(fd, p, static_cast<size_t>(bytes), static_cast<off_t>(offset));
    if (n < 0) {
      if (errno == EINTR) continue;
      fail(path, "pread at " + std::to_string(offset) + ": " + std::strerror(errno));
    }
    if (n == 0) fail(path, "unexpected end of file at " + std::to_string(offset));
    p += n;
    offset += static_cast<uint64_t>(n);
    bytes -= static_cast<uint64_t>(n);
  }
}

}  // namespace

Index::Index(const std::string &path) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) fail(path, "cannot open: " + std::string(std::strerror(errno)));
  struct stat st {};
  if (::fstat(fd_, &st) != 0) fail(path, "fstat: " + std::string(std::strerror(errno)));
  if (st.st_size < 16) fail(path, "file is shorter than the 16-byte FITQ prefix");
  file_size_ = static_cast<uint64_t>(st.st_size);
  load();
}

Index::~Index() {
  if (fd_ >= 0) ::close(fd_);
}

Index::Index(Index &&o) noexcept
    : path_(std::move(o.path_)), fd_(o.fd_), file_size_(o.file_size_), payload_base_(o.payload_base_),
      header_bytes_(o.header_bytes_), meta_(std::move(o.meta_)), tensors_(std::move(o.tensors_)) {
  o.fd_ = -1;
}

Index &Index::operator=(Index &&o) noexcept {
  if (this != &o) {
    if (fd_ >= 0) ::close(fd_);
    path_ = std::move(o.path_);
    fd_ = o.fd_;
    file_size_ = o.file_size_;
    payload_base_ = o.payload_base_;
    header_bytes_ = o.header_bytes_;
    meta_ = std::move(o.meta_);
    tensors_ = std::move(o.tensors_);
    o.fd_ = -1;
  }
  return *this;
}

void Index::load() {
  uint8_t prefix[16];
  pread_all(fd_, 0, prefix, sizeof(prefix), path_);
  if (std::memcmp(prefix, "FITQ", 4) != 0) fail(path_, "bad magic (expected FITQ)");
  if (le32(prefix + 4) != 1) fail(path_, "unsupported version " + std::to_string(le32(prefix + 4)));
  header_bytes_ = le64(prefix + 8);
  if ((16 + header_bytes_) % 64 != 0) fail(path_, "header length does not end on a 64-byte boundary");
  if (header_bytes_ > file_size_ - 16) fail(path_, "header runs past the file");
  payload_base_ = 16 + header_bytes_;

  std::string header(static_cast<size_t>(header_bytes_), '\0');
  pread_all(fd_, 16, header.data(), header_bytes_, path_);
  while (!header.empty() && static_cast<unsigned char>(header.back()) == 0x20) header.pop_back();

  json::Value root;
  std::string err;
  if (!json::parse(header, root, &err)) fail(path_, "header JSON: " + err);
  const auto *format = root.get_string("format");
  if (!format || *format != "FITQ") fail(path_, "header format is not FITQ");
  const auto *version = root.get("version");
  if (!version || as_i64(*version, "version") != 1) fail(path_, "header version is not 1");
  const auto *tensors = root.get_object("tensors");
  if (!tensors) fail(path_, "header has no tensors object");
  if (const auto *meta = root.get_object("meta")) meta_ = *meta;

  for (const auto &kv : tensors->obj) {
    Tensor t;
    t.name = kv.first;
    const json::Value &r = kv.second;
    if (!r.is_object()) fail(path_, "tensor " + t.name + " is not an object");

    auto str_field = [&](const char *key) -> std::string {
      const auto *v = r.get(key);
      if (!v || v->is_null()) return {};
      if (!v->is_string()) fail(path_, "tensor " + t.name + "." + key + " is not a string");
      return v->str;
    };
    t.kind = str_field("kind");
    t.code = str_field("code");
    t.dtype = str_field("dtype");
    t.role = str_field("role");
    t.effort = str_field("effort");
    t.sign_in = str_field("sign_in");
    t.sign_out = str_field("sign_out");

    if (const auto *v = r.get("shape")) {
      if (!v->is_array()) fail(path_, "tensor " + t.name + ".shape is not an array");
      for (const auto &d : v->arr) t.shape.push_back(as_i64(d, "tensor " + t.name + ".shape"));
      if (!t.shape.empty()) t.N = t.shape[0];
      if (t.shape.size() >= 2) t.K = t.shape[1];
    }
    auto int_field = [&](const char *key, int &out) {
      if (const auto *v = r.get(key)) out = static_cast<int>(as_i64(*v, "tensor " + t.name + "." + key));
    };
    int_field("rot_in", t.rot_in);
    int_field("rot_out", t.rot_out);
    int_field("layer", t.layer);
    int_field("L", t.L);
    int_field("V", t.V);
    int_field("kS", t.kS);
    int_field("n", t.n);
    int_field("block", t.block);
    if (const auto *v = r.get("centre")) t.centre = as_double(*v, "tensor " + t.name + ".centre");
    if (const auto *v = r.get("unit")) t.unit = as_double(*v, "tensor " + t.name + ".unit");

    for (const auto &f : r.obj) {
      if (f.first == "parts" || f.first == "shape" || f.first == "kind" || f.first == "code" ||
          f.first == "dtype" || f.first == "role" || f.first == "effort" || f.first == "sign_in" ||
          f.first == "sign_out" || f.first == "rot_in" || f.first == "rot_out" || f.first == "layer" ||
          f.first == "L" || f.first == "V" || f.first == "kS" || f.first == "n" || f.first == "block" ||
          f.first == "centre" || f.first == "unit")
        continue;
      const std::string text = scalar_text(f.second);
      if (!text.empty() || f.second.is_string() || f.second.is_bool() || f.second.is_number())
        t.extra[f.first] = text;
    }

    const auto *parts = r.get_object("parts");
    if (!parts) fail(path_, "tensor " + t.name + " has no parts object");
    const uint64_t payload_bytes = file_size_ - payload_base_;
    for (const auto &pk : parts->obj) {
      if (!pk.second.is_array() || pk.second.arr.size() != 2)
        fail(path_, "tensor " + t.name + "." + pk.first + " is not [offset, length]");
      const uint64_t off = as_u64(pk.second.arr[0], "tensor " + t.name + "." + pk.first + " offset");
      const uint64_t len = as_u64(pk.second.arr[1], "tensor " + t.name + "." + pk.first + " length");
      if (off > payload_bytes || len > payload_bytes - off)
        fail(path_, "tensor " + t.name + "." + pk.first + " runs past the payload");
      t.parts.emplace(pk.first, Part{payload_base_ + off, len});
    }
    if (tensors_.count(t.name)) fail(path_, "duplicate tensor " + t.name);
    tensors_.emplace(t.name, std::move(t));
  }
}

const Tensor *Index::find(std::string_view name) const {
  const auto it = tensors_.find(std::string(name));
  return it == tensors_.end() ? nullptr : &it->second;
}

const Tensor &Index::at(std::string_view name) const {
  const auto *t = find(name);
  if (!t) throw std::runtime_error("fitq " + path_ + ": no tensor " + std::string(name));
  return *t;
}

std::vector<uint8_t> Index::read_part(const Tensor &t, std::string_view part, uint64_t part_offset,
                                      uint64_t bytes) const {
  const auto it = t.parts.find(std::string(part));
  if (it == t.parts.end())
    throw std::runtime_error("fitq " + path_ + ": tensor " + t.name + " has no part " + std::string(part));
  if (part_offset > it->second.bytes)
    throw std::runtime_error("fitq " + path_ + ": tensor " + t.name + "." + std::string(part) +
                             " offset past part");
  const uint64_t avail = it->second.bytes - part_offset;
  if (bytes == UINT64_MAX) bytes = avail;
  if (bytes > avail)
    throw std::runtime_error("fitq " + path_ + ": tensor " + t.name + "." + std::string(part) +
                             " read past part");
  std::vector<uint8_t> out(static_cast<size_t>(bytes));
  if (bytes) pread_all(fd_, it->second.offset + part_offset, out.data(), bytes, path_);
  return out;
}

void Index::read_part_into(const Tensor &t, std::string_view part, void *dst, uint64_t bytes,
                           uint64_t part_offset) const {
  const auto it = t.parts.find(std::string(part));
  if (it == t.parts.end())
    throw std::runtime_error("fitq " + path_ + ": tensor " + t.name + " has no part " + std::string(part));
  if (part_offset > it->second.bytes || bytes > it->second.bytes - part_offset)
    throw std::runtime_error("fitq " + path_ + ": tensor " + t.name + "." + std::string(part) +
                             " read past part");
  if (bytes) pread_all(fd_, it->second.offset + part_offset, dst, bytes, path_);
}

void Index::read_range(uint64_t offset, void *dst, uint64_t bytes) const {
  if (offset > file_size_ || bytes > file_size_ - offset)
    throw std::runtime_error("fitq " + path_ + ": range past end of file");
  if (bytes) pread_all(fd_, offset, dst, bytes, path_);
}

}  // namespace xenithium::fitq
