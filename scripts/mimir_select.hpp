// Scenario 9 (script of 28/12/2026, evening): one decoder that owns K ranking policies and can replay a finished draft with each of them.
// For a fixed draft a policy only decides how many drafter calls produce it, so the calls V_k of every policy follow from the draft alone:
// a call yields its first token plus the part of the draft that lies in the tree built for it.
// All policies read one shared memory: keys of up to 8 tokens for tuned, mimir and mimirx, of up to 4 for fixed and bucket, the same tables
// that each of them has as a separate Engine (tests/test_mimir9.py: every member stays equal to its own Engine).
//
// Scenario 11 (script of 29/12/2026): a policy names the sources it may read, "kind:letters", and any policy can be the guide.
//   h  the request so far      s  the store and earlier outputs      r  rejected suffixes      d  old drafts (fixed never reads them)
//   n  the useless sources     w x y z  one of them     0 1 2 ...  an extra source given with add_extra, weighted like a useless one
// "kind" alone is kind:hsrd, "kind+" is kind:hsrdn. "none" has no sources: its tree is empty and every call yields one token.
#pragma once
#include "mimir_tree.hpp"
#include <atomic>
#include <thread>

struct Memory {
    bool wide, used; int maxn; Table bank, all_drafts, hist, rejected; vector<Table> fake, extra, tails;      // used: some policy reads these tables
    Memory(bool w, bool u, int fakes, int extras) : wide(w), used(u), maxn(w ? 8 : 4), bank(maxn, w, u ? 1 << 20 : 16), all_drafts(maxn, w, u ? 1 << 16 : 16), hist(maxn, w), rejected(maxn, w) {
        for (int k = 0; k < fakes; k++) fake.emplace_back(maxn, w, u ? 1 << 20 : 16);
        for (int k = 0; k < extras; k++) extra.emplace_back(maxn, w, u ? 1 << 20 : 16);
    }
    void start(const Seq& prompt) { if (!used) return; hist = Table(maxn, wide); rejected = Table(maxn, wide); tails.clear(); hist.append(prompt); }
    void observe(const Seq& full, const Seq& d, int accepted, const Seq& emitted, const vector<char>& eos) {      // as Engine::observe
        if (!used) return;
        Seq before(full.end() - min<size_t>(maxn, full.size()), full.end()); size_t a = accepted;
        if (a < min(d.size(), emitted.size()) && a + 1 < d.size()) {
            size_t e = a + 1; while (e < d.size() && !eos[d[e]]) e++;
            if (e > a + 1) {
                Seq s = before; size_t b = s.size() + a + 1; s.insert(s.end(), d.begin(), d.begin() + e);
                if (b > (size_t)maxn) { s.erase(s.begin(), s.begin() + (b - maxn)); b = maxn; }
                if (wide) rejected.append(s, b);
                tails.emplace_back(maxn, wide, 1 << 7); tails.back().append(s, b); if (tails.size() > 4) tails.erase(tails.begin());
            }
        }
        Seq s = before; size_t e = d.size(); if (!wide) for (e = 0; e < d.size() && !eos[d[e]];) e++;
        s.insert(s.end(), d.begin(), d.begin() + e); all_drafts.append(s, before.size());
        s = before; s.insert(s.end(), emitted.begin(), emitted.end()); hist.append(s, before.size());
    }
};

struct None : Policy { None() : Policy(0) {} void build(const Seq&, const vector<Source>&, int, Result& r) override { r.nodes.clear(); r.mass = 0; } };

struct Member {
    string kind, reads; Policy* pol; Mimir* rec; vector<Source> src; Result last; Seq ctx;
    bool has(char c) const { return reads.find(c) != string::npos; }
    bool useless(int k) const { return has('n') || (k < 4 && has('w' + k)); }
    bool narrow() const { return kind == "fixed" || kind == "bucket"; }
};
static pair<string, string> policy_name(string name) {      // kind, letters
    size_t at = name.find(':'); if (at != string::npos) return {name.substr(0, at), name.substr(at + 1)};
    if (name == "none") return {name, ""};
    if (name.back() == '+') { name.pop_back(); return {name, "hsrdn"}; }
    return {name, "hsrd"};
}
static bool reads_tables(const vector<string>& names, bool narrow) {
    for (auto& n : names) { string kind = policy_name(n).first; if (kind != "none" && (kind == "fixed" || kind == "bucket") == narrow) return true; }
    return false;
}

// Nodes for the target beside the draft (package B): runner-up tokens, what follows them and what follows the whole draft, the likeliest first.
// A root is a draft prefix plus the tokens known to follow it; its last known token has probability `value`. The guide's memory continues it.
struct Root { double value; int at; Seq known; };
template <class Grow> static vector<Seq> grow_target(const Seq& draft, vector<Root> roots, double decay, int budget, int room, const vector<char>& eos, Grow grow) {
    struct Node { double v; Seq path; }; vector<Node> all;
    auto later = [](const Node& a, const Node& b) { return a.v != b.v ? a.v > b.v : a.path.size() != b.path.size() ? a.path.size() < b.path.size() : a.path < b.path; };
    for (auto& r : roots) {         // the tokens already known
        Seq path(draft.begin(), draft.begin() + r.at); double v = r.value;
        for (size_t i = 0; i < r.known.size() && !eos[r.known[i]] && (int)path.size() < room; i++, v *= decay) { path.push_back(r.known[i]); all.push_back({v, path}); }
    }
    auto trim = [&] { sort(all.begin(), all.end(), later); if ((int)all.size() > budget) all.resize(budget); };
    trim();
    for (auto& r : roots) r.value *= pow(decay, max<int>(r.known.size(), 1) - 1);       // now the value of the last known token
    sort(roots.begin(), roots.end(), [](const Root& a, const Root& b) { return a.value > b.value; });
    for (auto& r : roots) {
        if ((int)all.size() == budget && r.value <= all.back().v) break;        // no continuation is likelier than its root
        Seq path(draft.begin(), draft.begin() + r.at); path.insert(path.end(), r.known.begin(), r.known.end());
        if ((int)path.size() >= room || any_of(path.begin(), path.end(), [&](int t) { return eos[t]; })) continue;
        for (auto& p : grow(path, min(MAXD, room - (int)path.size())).nodes) {
            if (any_of(p.tok, p.tok + p.len, [&](int t) { return eos[t]; })) continue;
            Seq q = path; q.insert(q.end(), p.tok, p.tok + p.len);
            all.push_back({r.value * min(1., -p.neg), q});
        }
        trim();
    }
    vector<Seq> out; for (auto& n : all) out.push_back(n.path);
    return out;
}

struct Select {
    vector<char> eos; Memory narrow, wide; vector<Member> members; vector<mt19937_64> rng; Seq full; int guide; double store, noise_prior, bucket_drafts;
    // the guide's replay inside the draft being written: where its current call began, its place in that call's tree
    Seq draft; int room = 0, begun = -1, active = -1, guide_empty = 0; vector<int> alive;     // guide_empty: its calls without a tree in this draft
    int threads = 1;        // of a replay after the draft (replay_all)

    Select(const vector<string>& names, int width, double store_prior, int fakes, double np, double drafts_prior, double lr, int vocab, const Seq& ends, int g, int seed, int extras)
        : eos(1 << 18, 0), narrow(false, reads_tables(names, true), fakes, extras), wide(true, reads_tables(names, false), fakes, extras), guide(g), store(store_prior), noise_prior(np), bucket_drafts(drafts_prior) {
        for (int e : ends) eos[e] = 1;
        for (int k = 0; k < fakes; k++) rng.emplace_back((uint64_t)seed * 1000 + k);
        for (auto& name : names) {
            auto [kind, reads] = policy_name(name); Member m{kind, reads, nullptr, nullptr, {}, {}, {}}; int S = 0;
            for (char c : reads) S += c == 'n' ? fakes : 1;
            if (kind == "none") m.pol = new None();
            else if (kind == "mimir" || kind == "mimirx") m.pol = m.rec = new Mimir(width, S, lr, vocab, kind == "mimirx");
            else if (kind == "tuned") m.pol = new Fixed(width, TUNED); else if (kind == "bucket") m.pol = new Bucket(width); else m.pol = new Fixed(width);
            members.push_back(m);
        }
    }
    Select(const Select&) = delete;
    ~Select() { for (auto& m : members) delete m.pol; }
    void add(const Seq& doc) { for (Memory* m : {&narrow, &wide}) if (m->used) m->bank.append(doc); }
    void add_extra(int k, const Seq& doc) { for (Memory* m : {&narrow, &wide}) if (m->used) m->extra[k].append(doc); }
    void add_noise(const Seq& doc) {
        for (size_t k = 0; k < rng.size(); k++) { Seq next(doc.size()); for (int& x : next) x = doc[rng[k]() % doc.size()]; for (Memory* m : {&narrow, &wide}) if (m->used) m->fake[k].append(doc, 0, &next); }
    }
    void start(const Seq& prompt) { full = prompt; narrow.start(prompt); wide.start(prompt); link(); }
    // sources with fixed weights: store, useless and extra ones, old drafts (0: left out), latest rejected suffix
    static void weighted(vector<Source>& to, const Member& p, Memory& m, double store, double noise, double old, double x) {
        to.clear();
        if (p.has('h')) to.push_back({&m.hist, 1., 1});
        if (p.has('s')) to.push_back({&m.bank, store, 2});
        for (size_t k = 0; k < m.fake.size(); k++) if (p.useless(k)) to.push_back({&m.fake[k], noise, 2});
        for (size_t k = 0; k < m.extra.size(); k++) if (p.has('0' + k)) to.push_back({&m.extra[k], noise, 2});
        if (p.has('d') && old > 0) to.push_back({&m.all_drafts, old, 8});
        if (p.has('r')) for (int k = (int)m.tails.size() - 1; k >= 0; k--, x *= .75) to.push_back({&m.tails[k], x, 4});
    }
    void link() {
        for (auto& m : members) {
            if (m.kind == "none") continue;
            if (m.rec) {
                m.src.clear(); if (m.has('h')) m.src.push_back({&wide.hist, 0, 1}); if (m.has('s')) m.src.push_back({&wide.bank, 0, 2});
                for (size_t k = 0; k < wide.fake.size(); k++) if (m.useless(k)) m.src.push_back({&wide.fake[k], 0, 2});
                for (size_t k = 0; k < wide.extra.size(); k++) if (m.has('0' + k)) m.src.push_back({&wide.extra[k], 0, 2});
                if (m.has('r')) m.src.push_back({&wide.rejected, 0, 4}); if (m.has('d')) m.src.push_back({&wide.all_drafts, 0, 8});
                if (m.rec->extra) weighted(m.rec->tuned, m, wide, TUNED_STORE, TUNED_STORE, TUNED_DRAFTS, TUNED_REJECTED);
            } else if (m.kind == "tuned") weighted(m.src, m, wide, TUNED_STORE, TUNED_STORE, TUNED_DRAFTS, TUNED_REJECTED);
            else weighted(m.src, m, narrow, store, noise_prior, m.kind == "bucket" ? bucket_drafts : 0., 1.5);
        }
    }
    const Result& build(int k, const Seq& context, int depth) { auto& m = members[k]; m.ctx = context; m.pol->build(context, m.src, min(depth, MAXD), m.last); return m.last; }
    int learn(int k, const int* g, int n) { auto& m = members[k]; vector<double> losses; int missed = 0; m.pol->learn(m.ctx, m.src, g, n, eos, losses, missed); return missed; }
    Seq context(const Seq& d, int i) const {
        Seq c(full.end() - min<size_t>(8, full.size()), full.end()); c.insert(c.end(), d.begin(), d.begin() + i);
        if (c.size() > 8) c.erase(c.begin(), c.end() - 8);
        return c;
    }
    // drafter calls that policy k needs for this draft, and how many of them have no tree; the policy learns as if it had written the draft
    int replay(int k, const Seq& d, int horizon, int& empty) {
        int calls = 0, D = d.size(); empty = 0;
        for (int i = 0; i < D; calls++) {
            const auto& nodes = build(k, context(d, i), horizon - i - 1).nodes; empty += nodes.empty();
            int deep = 0; for (auto& p : nodes) if (p.len > deep && p.len <= D - i && equal(p.tok, p.tok + p.len, d.begin() + i)) deep = p.len;
            int n = min(1 + deep, D - i); learn(k, d.data() + i, n); i += n;
        }
        return calls;
    }
    // every policy with calls[k] < 0 replays the draft. A policy writes only to itself and reads tables that nobody changes meanwhile, so the
    // counts do not depend on the number of threads. The policies with the most sources, the last ones, go first.
    void replay_all(const Seq& d, int horizon, int* calls, int* empty) {
        atomic<int> taken{0}; int K = members.size();
        auto work = [&] { for (int i; (i = taken++) < K;) { int k = K - 1 - i; if (calls[k] < 0) calls[k] = replay(k, d, horizon, empty[k]); } };
        vector<thread> more; for (int t = 1; t < min(threads, K); t++) more.emplace_back(work);
        work(); for (auto& t : more) t.join();
    }
    // ---- the guide while a draft is being written by policy `who`; between two drafts another policy may become the guide (scenario 12)
    void begin(int who, int horizon) { active = who; room = horizon; draft.clear(); begun = -1; guide_empty = 0; }
    // the next token of the draft; returns the number of tokens of the guide's call when that call ends here, else 0
    int follow(int token) {
        int i = draft.size(); draft.push_back(token);
        if (begun < 0) {        // when the guide itself drafts, its tree for this call is the one the drafter has just run
            begun = i; if (active != guide) build(guide, context(draft, i), room - i - 1);
            alive.clear(); const auto& nodes = members[guide].last.nodes; guide_empty += nodes.empty(); for (size_t a = 0; a < nodes.size(); a++) alive.push_back(a);
        }
        int at = i - begun; bool in = false; vector<int> keep; const auto& nodes = members[guide].last.nodes;
        for (int a : alive) if (nodes[a].len > at && nodes[a].tok[at] == token) { keep.push_back(a); in |= nodes[a].len == at + 1; }
        alive.swap(keep);
        if (in && !eos[token] && i + 1 < room) return 0;
        int n = at + 1; if (active != guide) learn(guide, draft.data() + begun, n);
        begun = -1; return n;
    }
    vector<Seq> target_nodes(const Seq& d, const vector<Root>& roots, double decay, int budget, int target_room) {
        auto& m = members[guide]; Result r; int width = m.pol->width; m.pol->width = min(width, budget);
        auto out = grow_target(d, roots, decay, budget, target_room, eos, [&](const Seq& path, int depth) -> const Result& { m.pol->build(context(path, path.size()), m.src, depth, r); return r; });
        m.pol->width = width; return out;
    }
    // what drafting and replaying change, set aside and put back: a test may write one draft several times from the same state
    struct Learned { vector<double> w, G; unordered_map<int, pair<int, int>> table[4]; }; vector<Learned> kept;
    void save() {
        kept.assign(members.size(), {});
        for (size_t k = 0; k < members.size(); k++) {
            if (auto r = members[k].rec) { kept[k].w = r->w; kept[k].G = r->G; }
            else if (auto b = dynamic_cast<Bucket*>(members[k].pol)) copy(b->table, b->table + 4, kept[k].table);
        }
    }
    void restore() {
        for (size_t k = 0; k < members.size(); k++) {
            if (auto r = members[k].rec) { r->w = kept[k].w; r->G = kept[k].G; }
            else if (auto b = dynamic_cast<Bucket*>(members[k].pol)) copy(kept[k].table, kept[k].table + 4, b->table);
        }
    }
    void observe(const Seq& d, int accepted, const Seq& emitted) {
        narrow.observe(full, d, accepted, emitted, eos); wide.observe(full, d, accepted, emitted, eos);
        full.insert(full.end(), emitted.begin(), emitted.end()); link();
    }
};
