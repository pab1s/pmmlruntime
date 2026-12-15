// pmml_runtime.hpp — C++ RAII wrapper over pmml_runtime.h (like onnxruntime_cxx_api.h)
//
// Thin header-only wrapper. No extra .so. Throws pmml::Exception on PmmlStatus != OK.
// Usage:
//   pmml::Env env{PMML_LOG_WARNING, "app"};
//   pmml::SessionOptions so; so.SetGraphOptimizationLevel(PMML_GRAPH_ENABLE_BASIC);
//   pmml::Session sess{env, "model.pmml", so};
//   auto out = sess.Run({{"Petal.Length", pmml::Value::Continuous(1.4).get()},
//                        {"Petal.Width", pmml::Value::Continuous(0.2).get()}});
//   std::cout << pmml::Value(out.at("predictedValue")).as_string(sess) << "\n";

#pragma once
#include "pmml_runtime.h"
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pmml {

struct Exception : std::runtime_error {
    PmmlErrorCode code;
    Exception(PmmlErrorCode c, const std::string& msg) : std::runtime_error(msg), code(c) {}
};

inline void check(PmmlStatus* s, const PmmlApi*) {
    if (!s) return;
    auto code = PmmlGetErrorCode(s);
    const char* m = PmmlGetErrorMessage(s);
    std::string msg = m ? m : "unknown";
    PmmlReleaseStatus(s);
    throw Exception(code, msg);
}

// ORT-style alias for check().
inline void ThrowOnError(PmmlStatus* s, const PmmlApi* api) { check(s, api); }

// ---- PmmlValue free helpers (tag checks + typed accessors) ----
// These operate directly on the C struct so engine code that keeps raw
// PmmlValue arrays does not need the Value wrapper below.

inline bool is_missing(const PmmlValue& v) { return v.tag == PMML_VALUE_MISSING; }
inline bool is_continuous(const PmmlValue& v) { return v.tag == PMML_VALUE_CONTINUOUS; }
inline bool is_discrete(const PmmlValue& v) { return v.tag == PMML_VALUE_DISCRETE; }

inline double as_continuous(const PmmlValue& v) {
    if (v.tag != PMML_VALUE_CONTINUOUS) {
        throw Exception(PMML_ERR_INVALID_VALUE, "PmmlValue is not Continuous");
    }
    return v.continuous;
}

inline uint32_t as_discrete(const PmmlValue& v) {
    if (v.tag != PMML_VALUE_DISCRETE) {
        throw Exception(PMML_ERR_INVALID_VALUE, "PmmlValue is not Discrete");
    }
    return v.discrete;
}

class Session; // fwd: Value::as_string resolves discrete symbols via Session

// ---- Value: typed wrapper over PmmlValue ----

class Value {
public:
    Value() {
        value_.tag = PMML_VALUE_MISSING;
        value_.discrete = 0;
    }
    explicit Value(const PmmlValue& v) : value_(v) {}

    static Value Missing() { return Value(); }
    static Value Continuous(double x) {
        Value v;
        v.value_.tag = PMML_VALUE_CONTINUOUS;
        v.value_.continuous = x;
        return v;
    }
    static Value Discrete(uint32_t symbol_id) {
        Value v;
        v.value_.tag = PMML_VALUE_DISCRETE;
        v.value_.discrete = symbol_id;
        return v;
    }

    PmmlValueTag tag() const { return value_.tag; }
    bool is_missing() const { return ::pmml::is_missing(value_); }
    bool is_continuous() const { return ::pmml::is_continuous(value_); }
    bool is_discrete() const { return ::pmml::is_discrete(value_); }
    double as_continuous() const { return ::pmml::as_continuous(value_); }
    uint32_t as_discrete() const { return ::pmml::as_discrete(value_); }

    const PmmlValue& get() const { return value_; }
    const PmmlValue& raw() const { return value_; }
    operator const PmmlValue&() const { return value_; }

    // String form: discrete symbols resolve via the session (v2
    // SessionGetSymbolString), continuous values format as decimal,
    // missing yields "Missing".
    std::string as_string(const Session& sess) const;

private:
    PmmlValue value_ = {};
};

class Env {
public:
    explicit Env(PmmlLogLevel level = PMML_LOG_WARNING, const char* id = "pmml") {
        auto* api = PmmlGetApi(PMML_API_VERSION);
        check(api->CreateEnv(level, id, &env_), api);
        api_ = api;
    }
    ~Env() { if (env_) api_->ReleaseEnv(env_); }
    Env(const Env&) = delete;
    Env& operator=(const Env&) = delete;
    Env(Env&& o) noexcept : env_(o.env_), api_(o.api_) { o.env_ = nullptr; }
    Env& operator=(Env&& o) noexcept {
        if (this != &o) {
            if (env_) api_->ReleaseEnv(env_);
            env_ = o.env_;
            api_ = o.api_;
            o.env_ = nullptr;
        }
        return *this;
    }
    PmmlEnv* get() const { return env_; }
    const PmmlApi* api() const { return api_; }
private:
    PmmlEnv* env_ = nullptr;
    const PmmlApi* api_ = nullptr;
};

class SessionOptions {
public:
    SessionOptions() {
        auto* api = PmmlGetApi(PMML_API_VERSION);
        check(api->CreateSessionOptions(&opts_), api);
        api_ = api;
    }
    ~SessionOptions() { if (opts_) api_->ReleaseSessionOptions(opts_); }
    SessionOptions(const SessionOptions&) = delete;
    SessionOptions& operator=(const SessionOptions&) = delete;
    SessionOptions(SessionOptions&& o) noexcept : opts_(o.opts_), api_(o.api_) { o.opts_ = nullptr; }
    SessionOptions& operator=(SessionOptions&& o) noexcept {
        if (this != &o) {
            if (opts_) api_->ReleaseSessionOptions(opts_);
            opts_ = o.opts_;
            api_ = o.api_;
            o.opts_ = nullptr;
        }
        return *this;
    }
    void SetGraphOptimizationLevel(PmmlGraphOptimizationLevel lvl) { check(api_->SetGraphOptimizationLevel(opts_, lvl), api_); }
    void SetIntraOpNumThreads(int n) { check(api_->SetIntraOpNumThreads(opts_, n), api_); }
    void SetInterOpNumThreads(int n) { check(api_->SetInterOpNumThreads(opts_, n), api_); }
    void SetLogLevel(PmmlLogLevel lvl) { check(api_->SetLogLevel(opts_, lvl), api_); }
    void AddSessionConfigEntry(const char* key, const char* value) { check(api_->AddSessionConfigEntry(opts_, key, value), api_); }
    void AppendExecutionProvider(const char* name) { check(api_->AppendExecutionProvider(opts_, name, nullptr, nullptr, 0), api_); }
    PmmlSessionOptions* get() const { return opts_; }
    const PmmlApi* api() const { return api_; }
private:
    PmmlSessionOptions* opts_ = nullptr;
    const PmmlApi* api_ = nullptr;
};

class RunOptions {
public:
    RunOptions() {
        auto* api = PmmlGetApi(PMML_API_VERSION);
        check(api->CreateRunOptions(&opts_), api);
        api_ = api;
    }
    ~RunOptions() { if (opts_) api_->ReleaseRunOptions(opts_); }
    RunOptions(const RunOptions&) = delete;
    RunOptions& operator=(const RunOptions&) = delete;
    RunOptions(RunOptions&& o) noexcept : opts_(o.opts_), api_(o.api_) { o.opts_ = nullptr; }
    RunOptions& operator=(RunOptions&& o) noexcept {
        if (this != &o) {
            if (opts_) api_->ReleaseRunOptions(opts_);
            opts_ = o.opts_;
            api_ = o.api_;
            o.opts_ = nullptr;
        }
        return *this;
    }
    void SetRunTag(const char* tag) { check(api_->SetRunTag(opts_, tag), api_); }
    // ORT-style short names.
    void SetTag(const char* tag) { SetRunTag(tag); }
    void SetRunLogLevel(PmmlLogLevel lvl) { check(api_->SetRunLogLevel(opts_, lvl), api_); }
    void SetLogLevel(PmmlLogLevel lvl) { SetRunLogLevel(lvl); }
    PmmlRunOptions* get() const { return opts_; }
    const PmmlApi* api() const { return api_; }
private:
    PmmlRunOptions* opts_ = nullptr;
    const PmmlApi* api_ = nullptr;
};

class Session {
public:
    Session(const Env& env, const char* path, const SessionOptions& opts) : api_(env.api()) {
        check(api_->CreateSession(env.get(), path, opts.get(), &sess_), api_);
    }
    Session(const Env& env, const void* bytes, size_t len, const SessionOptions& opts) : api_(env.api()) {
        check(api_->CreateSessionFromArray(env.get(), bytes, len, opts.get(), &sess_), api_);
    }
    ~Session() { if (sess_) api_->ReleaseSession(sess_); }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&& o) noexcept : sess_(o.sess_), api_(o.api_) { o.sess_ = nullptr; }
    Session& operator=(Session&& o) noexcept {
        if (this != &o) {
            if (sess_) api_->ReleaseSession(sess_);
            sess_ = o.sess_;
            api_ = o.api_;
            o.sess_ = nullptr;
        }
        return *this;
    }

    size_t GetInputCount() const { size_t n = 0; check(api_->SessionGetInputCount(sess_, &n), api_); return n; }
    std::string GetInputName(size_t i) const { const char* s = nullptr; check(api_->SessionGetInputName(sess_, i, &s), api_); return s ? s : ""; }
    size_t GetOutputCount() const { size_t n = 0; check(api_->SessionGetOutputCount(sess_, &n), api_); return n; }
    std::string GetOutputName(size_t i) const { const char* s = nullptr; check(api_->SessionGetOutputName(sess_, i, &s), api_); return s ? s : ""; }
    std::string GetModelType() const { const char* s = nullptr; check(api_->SessionGetModelType(sess_, &s), api_); return s ? s : ""; }
    const char* GetVersionString() const { return api_->GetVersionString(); }

    // Resolve a discrete SymbolId to its string (v2 slot). The pointer is
    // owned by the session; this returns a copy.
    std::string GetSymbolString(uint32_t symbol) const {
        if (!api_->SessionGetSymbolString) {
            throw Exception(PMML_ERR_UNSUPPORTED_MARKUP, "SessionGetSymbolString requires Api v2");
        }
        const char* s = nullptr;
        check(api_->SessionGetSymbolString(sess_, symbol, &s), api_);
        return s ? s : "";
    }

    // Single-row run: requests every session output name (plus
    // "predictedValue" when it is not already a declared output) via
    // SessionGetOutputCount/Name + api->Run, and maps the results by name.
    std::unordered_map<std::string, PmmlValue> Run(const std::unordered_map<std::string, PmmlValue>& inputs) {
        return RunImpl(inputs, nullptr);
    }
    std::unordered_map<std::string, PmmlValue> Run(const std::unordered_map<std::string, PmmlValue>& inputs,
                                                    const RunOptions& opts) {
        return RunImpl(inputs, opts.get());
    }

    PmmlSession* get() const { return sess_; }
    const PmmlApi* api() const { return api_; }

private:
    std::unordered_map<std::string, PmmlValue> RunImpl(const std::unordered_map<std::string, PmmlValue>& inputs,
                                                         const PmmlRunOptions* opts) {
        const size_t n_declared = GetOutputCount();
        std::vector<std::string> names;
        names.reserve(n_declared + 1);
        for (size_t i = 0; i < n_declared; ++i) {
            names.push_back(GetOutputName(i));
        }
        bool has_predicted = false;
        for (const auto& n : names) {
            if (n == "predictedValue") has_predicted = true;
        }
        if (!has_predicted) {
            names.emplace_back("predictedValue");
        }
        std::vector<const char*> out_ptrs;
        out_ptrs.reserve(names.size());
        for (const auto& n : names) {
            out_ptrs.push_back(n.c_str());
        }

        std::vector<std::string> in_name_strs;
        std::vector<const char*> in_ptrs;
        std::vector<PmmlValue> in_values;
        in_name_strs.reserve(inputs.size());
        in_ptrs.reserve(inputs.size());
        in_values.reserve(inputs.size());
        for (const auto& kv : inputs) {
            in_name_strs.push_back(kv.first);
            in_values.push_back(kv.second);
        }
        for (const auto& s : in_name_strs) {
            in_ptrs.push_back(s.c_str());
        }

        std::vector<PmmlValue> out_values(names.size());
        check(api_->Run(sess_, opts,
                        in_ptrs.empty() ? nullptr : in_ptrs.data(),
                        in_values.empty() ? nullptr : in_values.data(), in_values.size(),
                        out_ptrs.data(), out_ptrs.size(), out_values.data()),
              api_);

        std::unordered_map<std::string, PmmlValue> result;
        result.reserve(names.size());
        for (size_t i = 0; i < names.size(); ++i) {
            result.emplace(names[i], out_values[i]);
        }
        return result;
    }

    PmmlSession* sess_ = nullptr;
    const PmmlApi* api_ = nullptr;
};

inline std::string Value::as_string(const Session& sess) const {
    if (is_missing()) return "Missing";
    if (is_continuous()) {
        std::ostringstream oss;
        oss << as_continuous();
        return oss.str();
    }
    return sess.GetSymbolString(as_discrete());
}

class IoBinding {
public:
    explicit IoBinding(Session& sess) : api_(sess.api()) {
        check(api_->CreateIoBinding(sess.get(), &binding_), api_);
    }
    ~IoBinding() { if (binding_) api_->ReleaseIoBinding(binding_); }
    IoBinding(const IoBinding&) = delete;
    IoBinding& operator=(const IoBinding&) = delete;
    IoBinding(IoBinding&& o) noexcept : binding_(o.binding_), api_(o.api_) { o.binding_ = nullptr; }
    IoBinding& operator=(IoBinding&& o) noexcept {
        if (this != &o) {
            if (binding_) api_->ReleaseIoBinding(binding_);
            binding_ = o.binding_;
            api_ = o.api_;
            o.binding_ = nullptr;
        }
        return *this;
    }

    void BindInput(const char* name, const PmmlValue& value) { check(api_->BindInput(binding_, name, value), api_); }
    void BindInput(const char* name, const Value& value) { BindInput(name, value.get()); }
    void BindInputArrow(const char* name, const ArrowArray* array, const ArrowSchema* schema) {
        check(api_->BindInputArrow(binding_, name, array, schema), api_);
    }
    void BindOutput(const char* name) { check(api_->BindOutput(binding_, name), api_); }

    void RunWithBinding(Session& sess, const RunOptions* opts = nullptr) {
        check(api_->RunWithBinding(sess.get(), opts ? opts->get() : nullptr, binding_), api_);
    }
    void Run(Session& sess, const RunOptions* opts = nullptr) { RunWithBinding(sess, opts); }

    // Copy bound outputs row-major (rows x n_bound cells). `capacity` is the
    // size of the scratch buffer in cells; the returned vector is resized
    // to the actual cell count written by the C call.
    std::vector<PmmlValue> CopyBindingOutputsToCpu(size_t capacity) {
        std::vector<PmmlValue> out(capacity);
        size_t n = capacity;
        check(api_->CopyBindingOutputsToCpu(binding_, out.data(), &n), api_);
        out.resize(n);
        return out;
    }

    PmmlIoBinding* get() const { return binding_; }
    const PmmlApi* api() const { return api_; }
private:
    PmmlIoBinding* binding_ = nullptr;
    const PmmlApi* api_ = nullptr;
};

} // namespace pmml
