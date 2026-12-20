// tests/models/qwen4exp/load/dflash2_meta_test.cpp - the DFlash 2 drafter's config as a pack's metadata states it: the hand
// of the tapped layers `target_feature` names, what a pack that does not name one gets (the drafter's `causal` flag, which
// is the rule Basalt applied before the setting existed), and what is refused (host only, no pack file).
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>

using namespace basalt;
using namespace basalt::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static Json num(uint64_t v) {
    Json j;
    j.type = Json::Type::Int;
    j.u = v;
    return j;
}
static Json boolean(bool v) {
    Json j;
    j.type = Json::Type::Bool;
    j.b = v;
    return j;
}
static Json text(const char* v) {
    Json j;
    j.type = Json::Type::String;
    j.s = v;
    return j;
}
static Json arr(std::initializer_list<uint64_t> vs) {
    Json j;
    j.type = Json::Type::Array;
    for (uint64_t v : vs) j.items.push_back(num(v));
    j.count = j.items.size();
    return j;
}

// A section that holds a drafter of these shapes: `from_meta` sizes the projections against it, so the config below has to
// be a drafter that would fit rather than fail the test for the wrong reason.
static const uint64_t kSection = 1ull << 30;

/// meta.dflash2 of a drafter that runs: 5 layers, block 8, taps of layer 1, 13, 25, 37 and 45 of a 48-layer model at the
/// geometry's default widths.  `extra` adds or replaces a setting (the tests below use it for `causal` and
/// `target_feature`).
static Json draft(std::initializer_list<std::pair<std::string, Json>> extra) {
    Json d;
    d.type = Json::Type::Object;
    const auto put = [&](const char* k, Json v) { d.members.emplace(k, std::move(v)); };
    put("layers", num(5));
    put("block", num(8));
    put("mask_token_id", num(0));
    put("window", num(2048));
    put("heads", num(16));
    put("kv_heads", num(4));
    put("head_dim", num(128));
    put("ff", num(512));
    put("conv_group", num(128));
    put("rank", num(8));
    put("top_k", num(8));
    put("rope_theta", num(1000000));
    put("eps", num(1));
    put("target_layers", arr({ 1, 13, 25, 37, 45 }));
    for (const auto& kv : extra) d.members[kv.first] = kv.second;
    Json meta;
    meta.type = Json::Type::Object;
    meta.members.emplace("dflash2", std::move(d));
    return meta;
}

static bool load(const Json& meta, Dflash2Config& c, std::string& err) {
    return Dflash2Config::from_meta(meta, ModelGeometry{}, kSection, c, err);
}

int main() {
    std::string err;
    Dflash2Config c;

    // A pack that says nothing keeps the hand the drafter's topology has always implied: a non-causal drafter takes the
    // mean over the tapped layers' hyper-connection streams, a causal one the next layer's mixed read.
    check(load(draft({ {"causal", boolean(false)} }), c, err) && c.tap_hc_mean() && !c.target_feature_given,
          "a non-causal drafter with no target_feature taps the stream mean");
    check(load(draft({ {"causal", boolean(true)} }), c, err) && !c.tap_hc_mean() && !c.target_feature_given,
          "a causal drafter with no target_feature taps the mixed read (what Basalt did before the setting existed)");

    // Stating it decides it, whatever the topology says: the tap is the pack's to choose, `causal` alone is geometry.
    check(load(draft({ {"causal", boolean(true)}, {"target_feature", text("stream_mean")} }), c, err) && c.tap_hc_mean() &&
              c.target_feature_given && std::strcmp(c.tap_name(), "stream_mean") == 0,
          "a causal drafter may tap the stream mean");
    check(load(draft({ {"causal", boolean(false)}, {"target_feature", text("attention_read")} }), c, err) &&
              !c.tap_hc_mean() && c.target_feature_given && std::strcmp(c.tap_name(), "attention_read") == 0,
          "a non-causal drafter may tap the mixed read");

    // The two names are the ones a pack states, spelled thus; anything else is the pack's problem, not a guess's.
    check(!load(draft({ {"causal", boolean(false)}, {"target_feature", text("attention-read")} }), c, err) &&
              std::strstr(err.c_str(), "stream_mean") != nullptr,
          "a target_feature with a hyphen instead of an underscore is refused, naming the two accepted");
    check(!load(draft({ {"causal", boolean(true)}, {"target_feature", text("Stream_Mean")} }), c, err),
          "a target_feature is not case-insensitive");
    check(!load(draft({ {"causal", boolean(true)}, {"target_feature", num(0)} }), c, err),
          "a target_feature that is not a string is refused");

    // What from_meta already required is unchanged: a drafter without its causal flag, or without taps, is refused, and a
    // target layer whose next layer is outside the model too.
    Json no_causal = draft({ {"causal", boolean(false)} });
    check(no_causal.members["dflash2"].members.erase("causal") == 1, "the test removed the causal flag");
    check(!load(no_causal, c, err), "a drafter without its causal flag is refused, not assumed non-causal");
    Json no_targets = draft({ {"causal", boolean(false)}, {"target_layers", arr(std::initializer_list<uint64_t>{ })} });
    check(!load(no_targets, c, err), "a drafter with no taps is refused");
    Json out_of_range = draft({ {"causal", boolean(false)}, {"target_layers", arr({ 1, 47 })} });
    check(!load(out_of_range, c, err), "a tap whose next layer is outside the model is refused");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
