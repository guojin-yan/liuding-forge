// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0 (the "License");
#ifndef JYPPX_LIUDING_FOUNDATION_DIAGNOSTIC_PATH_HPP
#define JYPPX_LIUDING_FOUNDATION_DIAGNOSTIC_PATH_HPP
#include <cstddef>
#include <string>
#include <string_view>

namespace jyppx::liuding::detail {
// Every child exists only for its synchronous recursive call. Parent and text
// references remain live through that call; no node escapes or is cached.
class DiagnosticPath {
 public:
  explicit DiagnosticPath(std::string_view root)
      : kind_(Kind::root), text_(root) {}
  DiagnosticPath element(std::size_t n) const {
    return {this, Kind::element, {}, n};
  }
  DiagnosticPath key(std::size_t n) const { return {this, Kind::key, {}, n}; }
  DiagnosticPath value(std::size_t n) const {
    return {this, Kind::value, {}, n};
  }
  DiagnosticPath field(std::string_view s) const {
    return {this, Kind::field, s, 0};
  }
  DiagnosticPath suffix(std::string_view s) const {
    return {this, Kind::suffix, s, 0};
  }
  DiagnosticPath named(std::string_view s) const {
    return {this, Kind::named, s, 0};
  }
  std::string str() const {
    std::string result;
    append(result);
    return result;
  }

 private:
  enum class Kind { root, element, key, value, field, suffix, named };
  const DiagnosticPath* parent_ = nullptr;
  Kind kind_;
  std::string_view text_;
  std::size_t index_ = 0;
  DiagnosticPath(const DiagnosticPath* p, Kind k, std::string_view t,
                 std::size_t n)
      : parent_(p), kind_(k), text_(t), index_(n) {}
  void append(std::string& s) const {
    if (parent_) parent_->append(s);
    switch (kind_) {
      case Kind::root:
      case Kind::suffix:
        s.append(text_);
        break;
      case Kind::field:
        s.push_back('.');
        s.append(text_);
        break;
      case Kind::named:
        if (!text_.empty()) {
          s.append(" (");
          s.append(text_);
          s.push_back(')');
        }
        break;
      case Kind::key:
        s.append(".key");
        [[fallthrough]];
      case Kind::value:
        if (kind_ == Kind::value) s.append(".value");
        [[fallthrough]];
      case Kind::element:
        s.push_back('[');
        s.append(std::to_string(index_));
        s.push_back(']');
        break;
    }
  }
};
}  // namespace jyppx::liuding::detail

#endif  // JYPPX_LIUDING_FOUNDATION_DIAGNOSTIC_PATH_HPP
