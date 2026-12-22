// Step 8 fixture: the near-HQ decision (legacy / extra / changed), AMBER class boundaries, and the canonical membership
// hash. Build: c++ -std=c++17 -I src testing/retain/fixture.cpp -o fixture; prints RETAIN_FIXTURE PASS.
#include "bin2/clustering/phase4a_diag.h"

#include <cstdio>

using namespace amber::bin2;

static int fails = 0;
static void check(bool ok, const char* name) {
    std::printf("%s\t%s\n", ok ? "ok" : "FAIL", name);
    if (!ok) fails++;
}
static bool is(const NearHqDecision& d, bool legacy, bool extra, bool changed, bool accept) {
    return d.legacy == legacy && d.extra == extra && d.changed == changed && d.accept == accept;
}

int main() {
    // 32013-like: parent 69.96/11.66 (below MQ), wcomp ~47 fails legacy, an MQ child (65.75/7.63) -> changed.
    check(is(near_hq_decision(0, 0, 4.0f, 47.0f, 69.96f, 11.66f, true), false, true, true, true), "extra_only_changed");
    // Same split without an MQ child: neither rule -> rejected.
    check(is(near_hq_decision(0, 0, 4.0f, 47.0f, 69.96f, 11.66f, false), false, false, false, false), "neither_reject");
    // Legacy accepts by small wcomp loss; extra also holds -> accepted, not changed.
    check(is(near_hq_decision(0, 0, 9.0f, 68.5f, 69.96f, 11.66f, true), true, true, false, true), "both_not_changed");
    // Legacy only: parent MQ (60/8), so extra is false.
    check(is(near_hq_decision(0, 0, 6.5f, 59.0f, 60.0f, 8.0f, true), true, false, false, true), "legacy_only");
    // Legacy by HQ gain.
    check(is(near_hq_decision(1, 0, 20.0f, 10.0f, 69.96f, 11.66f, false), true, false, false, true), "legacy_hq_gain");
    // Boundary: parent exactly 50/10 is MQ -> extra false even with an MQ child.
    check(is(near_hq_decision(0, 0, 9.5f, 30.0f, 50.0f, 10.0f, true), false, false, false, false), "parent_50_10_is_mq");
    // Parent 49.99/8 is below MQ by completeness -> extra true with an MQ child.
    check(near_hq_decision(0, 0, 7.5f, 30.0f, 49.99f, 8.0f, true).extra, "parent_low_comp_below_mq");
    // Parent contamination just above 10 -> below MQ.
    check(near_hq_decision(0, 0, 9.0f, 30.0f, 80.0f, 10.01f, true).changed, "parent_cont_10_01_changed");
    // Child class boundaries (AMBER thresholds, inclusive).
    check(is_mq_or_better(50.0f, 10.0f), "child_50_10_mq");
    check(!is_mq_or_better(49.99f, 5.0f), "child_49_99_not_mq");
    check(!is_mq_or_better(80.0f, 10.01f), "child_cont_10_01_not_mq");
    // Legacy expression unchanged at its own boundaries: wcont = parent-1 and wcomp = parent-2 accept.
    check(near_hq_decision(0, 0, 10.0f, 68.0f, 70.0f, 11.0f, false).legacy, "legacy_boundary_inclusive");
    check(!near_hq_decision(0, 0, 10.01f, 68.0f, 70.0f, 11.0f, false).legacy, "legacy_wcont_just_over");
    // SHA-256 known vectors.
    check(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256_abc");
    check(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256_empty");
    check(sha256_hex(std::string(1000, 'a')) == "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3",
          "sha256_1000a");
    // Membership hash: order independent, equals sha256 of byte-sorted names each followed by '\n'.
    const std::string h1 = membership_hash({"k141_9", "k141_10", "k141_2"});
    const std::string h2 = membership_hash({"k141_2", "k141_9", "k141_10"});
    check(h1 == h2, "membership_order_independent");
    check(h1 == sha256_hex("k141_10\nk141_2\nk141_9\n"), "membership_byte_sorted_newline");
    std::printf(fails ? "RETAIN_FIXTURE FAIL\n" : "RETAIN_FIXTURE PASS\n");
    return fails ? 1 : 0;
}
