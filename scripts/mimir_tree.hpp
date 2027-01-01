// Retrieval trees for the drafter: n-gram memory, three ways to rank candidates, and one engine per arm.
//   fixed   production W-node tree with fixed source weights (retrieval_tree_policy, w32_backoff)
//   bucket  the count-table ranker of rank_calibration (fixed2_rank), optionally with a source of all old drafts (P81)
//   tuned   fixed weights tuned jointly (experiment script of 27/12/2026, evening): same tables and sources as mimir
//   mimirx  mimir with one more feature: the log of the normalised weight that `tuned` gives the candidate
//   mimir   MimirDraft (first called ReCALL): online softmax ranking over sources, written from the text of the experiment
//           script of 24/12/2026; readings of that text are listed in experiments/recall_2026_12_24/PROTOCOL.vi.md
// Used by scripts/mimir_engine.py (GPU runs, every tree arm) and experiments/recall_2026_12_24/recall_replay.cpp (CPU).
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
typedef vector<int> Seq;
typedef chrono::steady_clock Clock;
static double ms_since(Clock::time_point t) { return chrono::duration<double, milli>(Clock::now() - t).count(); }

static inline uint64_t mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; return x ^ (x >> 31);
}

// ------------------------------------------------------------------ n-gram table: context (1..maxn tokens) -> next tokens
struct Cand { int tok; uint32_t c; uint32_t stamp; };
struct Slot { uint64_t key = 0; uint32_t T = 0, D = 0; int last = -1; int list = -1; };   // D == 1: token = last, count = T

struct Table {
    static const int TOP = 16;
    int maxn; bool recent;          // order of equal counts: recent = latest first, else first seen first (Python Counter)
    vector<Slot> slots; size_t used = 0; uint32_t clock = 0;
    vector<vector<Cand>> lists;
    Table(int n, bool r, size_t cap = 1 << 12) : maxn(n), recent(r), slots(cap) {}

    // hashes of the last 1..n tokens of ctx[0..len)
    static int hashes(const int* end, int len, int maxn, uint64_t* h) {
        int n = min(len, maxn); uint64_t x = 0x9e3779b97f4a7c15ULL;
        for (int k = 1; k <= n; k++) { x = mix(x * 3 + (uint64_t)(end[-k] + 1) * 0x100000001b3ULL); h[k] = x ? x : 1; }
        return n;
    }
    const Slot* find(uint64_t key) const {
        size_t m = slots.size() - 1;
        for (size_t i = key & m;; i = (i + 1) & m) {
            if (slots[i].key == key) return &slots[i];
            if (!slots[i].key) return nullptr;
        }
    }
    void grow() {
        vector<Slot> old(slots.size() * 2); old.swap(slots); size_t m = slots.size() - 1;
        for (auto& s : old) if (s.key) { size_t i = s.key & m; while (slots[i].key) i = (i + 1) & m; slots[i] = s; }
    }
    bool before(const Cand& a, const Cand& b) const {
        if (a.c != b.c) return a.c > b.c;
        return recent ? a.stamp > b.stamp : a.stamp < b.stamp;
    }
    void add(uint64_t key, int tok) {
        if (used * 10 > slots.size() * 6) grow();
        size_t m = slots.size() - 1, i = key & m;
        while (slots[i].key && slots[i].key != key) i = (i + 1) & m;
        Slot& s = slots[i]; clock++;
        if (!s.key) { s.key = key; s.T = s.D = 1; s.last = tok; used++; return; }
        s.T++;
        if (s.D == 1) {
            if (s.last == tok) return;
            s.list = lists.size(); lists.push_back({{s.last, s.T - 1, 0}});
        }
        auto& l = lists[s.list]; s.last = tok;
        size_t at = 0; while (at < l.size() && l[at].tok != tok) at++;
        if (at == l.size()) { l.push_back({tok, 1, clock}); s.D++; }
        else { l[at].c++; if (recent) l[at].stamp = clock; }
        if (at >= TOP) { if (!before(l[at], l[TOP - 1])) return; swap(l[at], l[TOP - 1]); at = TOP - 1; }
        while (at && before(l[at], l[at - 1])) { swap(l[at], l[at - 1]); at--; }
    }
    // tokens ids[from..] with whatever precedes them in ids as context (at most maxn tokens)
    void append(const Seq& ids, size_t from = 0, const Seq* next = nullptr) {
        uint64_t h[9];
        for (size_t i = from; i < ids.size(); i++) {
            int n = hashes(ids.data() + i, i, maxn, h);
            for (int k = 1; k <= n; k++) add(h[k], next ? (*next)[i] : ids[i]);
        }
    }
    int top(const Slot& s, int k, Cand* out) const {
        if (s.D == 1) { out[0] = {s.last, s.T, 0}; return 1; }
        const auto& l = lists[s.list]; int n = min((size_t)k, l.size());
        copy(l.begin(), l.begin() + n, out); return n;
    }
};

// ------------------------------------------------------------------ tree building
static const int MAXD = 16;
struct Path { double neg; int len; int tok[MAXD]; int parent; };     // parent: index of the expanded node it hangs from
struct Later { bool operator()(const Path& a, const Path& b) const {
    if (a.neg != b.neg) return a.neg > b.neg;
    return lexicographical_compare(b.tok, b.tok + b.len, a.tok, a.tok + a.len);
} };

struct Source { const Table* t; double prior; int bit; };
// longest key; weight per key token; weight of the next shorter key over the longer one and how many times it is applied; decay per
// tree level; candidates kept per node. TUNED: the numbers of the script, which does not say how far to back off. One step gives the
// gap to MimirDraft that the script reports; backing off to every shorter key needs fewer calls on all six prompt sets
// (experiments/mimir_scenario6), so the stronger baseline is the one that runs. Old rejected suffixes fade as in PRODUCTION.
struct Rule { int maxn; double base, back; int steps; double decay; int children; };
static const Rule PRODUCTION{4, 4., .35, 1, .85, 6}, TUNED{8, 1.5, .6, 8, .85, 16};
static const double TUNED_STORE = .2, TUNED_REJECTED = 1.5, TUNED_DRAFTS = .25, FLOOR = 1e-3;
struct Result { vector<Path> nodes; double mass = 0; };

struct Policy {
    int width;
    explicit Policy(int w) : width(w) {}
    virtual ~Policy() {}
    virtual void build(const Seq& ctx, const vector<Source>& src, int depth, Result& r) = 0;
    virtual void learn(const Seq& ctx, const vector<Source>& src, const int* greedy, int n, const vector<char>& eos,
                       vector<double>& losses, int& missed) {}
};

// merged production weights of a node; insertion order kept as in Python's Counter
struct Merged {
    vector<int> tok; vector<double> w; vector<int> agree, longest, kinds; vector<int> where;
    Merged() : where(1 << 18, -1) {}
    void clear() { for (int t : tok) where[t] = -1; tok.clear(); w.clear(); agree.clear(); longest.clear(); kinds.clear(); }
    int at(int t) {
        if (where[t] < 0) { where[t] = tok.size(); tok.push_back(t); w.push_back(0); agree.push_back(0); longest.push_back(0); kinds.push_back(0); }
        return where[t];
    }
    void fill(const int* end, int len, const vector<Source>& src, const Rule& rule = PRODUCTION) {
        clear(); uint64_t h[9]; int n0 = Table::hashes(end, len, rule.maxn, h); Cand c[16];
        for (auto& s : src) {
            const Slot* e = nullptr; int n = n0;
            while (n && !(e = s.t->find(h[n]))) n--;
            if (!n) continue;
            double factor = s.prior * pow(rule.base, n); int k = s.t->top(*e, 8, c);
            for (int i = 0; i < k; i++) {
                int a = at(c[i].tok); w[a] += factor * (c[i].c / (double)(e->T + 1));
                agree[a]++; longest[a] = max(longest[a], n); kinds[a] |= s.bit;
            }
            for (int m = n - 1; m > 0 && m >= n - rule.steps; m--) {
                e = s.t->find(h[m]); k = s.t->top(*e, 8, c); factor *= rule.back;
                for (int i = 0; i < k; i++) w[at(c[i].tok)] += factor * (c[i].c / (double)(e->T + 1));
            }
        }
    }
    int best(int k, int* idx, double& total) const {
        total = 0; for (double x : w) total += x;
        int n = 0;
        for (int i = 0; i < (int)w.size(); i++) {
            int j = n; while (j && w[i] > w[idx[j - 1]]) j--;
            if (j >= k) continue;
            if (n < k) n++;
            for (int q = n - 1; q > j; q--) idx[q] = idx[q - 1];
            idx[j] = i;
        }
        return n;
    }
};

struct Fixed : Policy {
    Merged m; Seq buf; Rule rule; explicit Fixed(int w, const Rule& r = PRODUCTION) : Policy(w), rule(r) {}
    void build(const Seq& ctx, const vector<Source>& src, int depth, Result& r) override {
        r.nodes.clear(); r.mass = 0; priority_queue<Path, vector<Path>, Later> heap; buf = ctx; size_t base = buf.size();
        auto expand = [&](const Path& p, double mass) {
            buf.resize(base); buf.insert(buf.end(), p.tok, p.tok + p.len);
            m.fill(buf.data() + buf.size(), min<size_t>(rule.maxn, buf.size()), src, rule);
            int idx[16]; double total; int n = m.best(rule.children, idx, total);
            for (int i = 0; i < n; i++) if (m.w[idx[i]] > 0) {
                Path q = p; q.tok[q.len++] = m.tok[idx[i]]; q.neg = -mass * m.w[idx[i]] / total; heap.push(q);
            }
        };
        Path root{}; if (depth > 0) expand(root, 1.);
        while (!heap.empty() && (int)r.nodes.size() < width) {
            Path p = heap.top(); heap.pop(); r.nodes.push_back(p);
            if (p.len < depth && (int)r.nodes.size() < width) expand(p, -p.neg * rule.decay);
        }
    }
};

struct Bucket : Policy {        // rank_calibration.CalibratedPolicy + BucketCalibrator (smoothing 8)
    Merged m; Seq buf; unordered_map<int, pair<int, int>> table[4]; explicit Bucket(int w) : Policy(w) {}
    struct F { int rank, share, agree, longest, kinds; double s; int tok; };
    static int bin(double s) { static const double e[] = {.03, .07, .15, .3, .5, .7, .9}; int i = 0; while (i < 7 && s >= e[i]) i++; return i; }
    static void keys(const F& f, int depth, int* k) {
        int d = min(depth, 3); k[0] = f.rank * 8 + f.share; k[1] = k[0] * 4 + d; k[2] = (k[1] * 4 + min(f.agree, 3)) * 5 + f.longest; k[3] = k[2] * 16 + f.kinds;
    }
    double score(const F& f, int depth) {
        double p = f.s; int k[4]; keys(f, depth, k);
        for (int i = 0; i < 4; i++) { auto it = table[i].find(k[i]); if (it != table[i].end()) p = (it->second.first + 8 * p) / (it->second.second + 8); }
        return p;
    }
    int node(const Seq& ctx, const int* tok, int len, const vector<Source>& src, F* f) {
        buf = ctx; buf.insert(buf.end(), tok, tok + len); m.fill(buf.data() + buf.size(), min<size_t>(4, buf.size()), src);
        int idx[6]; double total; int n = m.best(6, idx, total);
        for (int i = 0; i < n; i++) { int a = idx[i]; double s = m.w[a] / total; f[i] = {i, bin(s), m.agree[a], m.longest[a], m.kinds[a], s, m.tok[a]}; }
        return n;
    }
    void build(const Seq& ctx, const vector<Source>& src, int depth, Result& r) override {
        r.nodes.clear(); r.mass = 0; priority_queue<Path, vector<Path>, Later> heap;
        auto expand = [&](const Path& p, double mass) {
            F f[6]; int n = node(ctx, p.tok, p.len, src, f);
            for (int i = 0; i < n; i++) { Path q = p; q.tok[q.len++] = f[i].tok; q.neg = -mass * score(f[i], p.len); heap.push(q); }
        };
        Path root{}; if (depth > 0) expand(root, 1.);
        while (!heap.empty() && (int)r.nodes.size() < width) {
            Path p = heap.top(); heap.pop(); r.nodes.push_back(p); r.mass += -p.neg;
            if (p.len < depth && (int)r.nodes.size() < width) expand(p, -p.neg);
        }
    }
    void learn(const Seq& ctx, const vector<Source>& src, const int* g, int n, const vector<char>& eos, vector<double>&, int&) override {
        for (int d = 0; d < n && !eos[g[d]]; d++) {
            F f[6]; int m = node(ctx, g, d, src, f); bool hit = false;
            for (int i = 0; i < m; i++) {
                int y = f[i].tok == g[d], k[4]; hit |= y; keys(f[i], d, k);
                for (int j = 0; j < 4; j++) { auto& c = table[j][k[j]]; c.first += y; c.second++; }
            }
            if (!hit) break;
        }
    }
};

struct Mimir : Policy {
    static const int L = 8, NF = 4;                         // present, log share, log count, most recent
    int S, P; double lr, logv; vector<double> w, G, grad; vector<int> touched; vector<char> mark;
    vector<int> where; Seq buf;
    // one expanded node: candidate tokens, probabilities and their active features
    struct Node { vector<int> tok; vector<double> p; vector<int> off, src; vector<pair<int, float>> feat; double none; int nf[8]; } spare;     // spare: work space of build and learn, one per policy so that policies can run in parallel
    vector<int> srcmask, order; vector<vector<pair<int, float>>> fs; bool extra; Merged fixed; vector<Source> tuned;     // tuned: the sources of the tuned fixed policy (mimirx)
    Mimir(int width, int s, double rate, int vocab, bool x = false) : Policy(width), S(s), P(s * L * NF + s + s * (L + 1) + x), lr(rate), logv(log((double)vocab)),
        w(P, 0), G(P, .1), grad(P, 0), mark(P, 0), where(1 << 18, -1), extra(x) {
        for (int a = 0; a < S; a++) for (int n = 1; n <= L; n++) { w[id(a, n, 0)] = .15 * n; w[id(a, n, 1)] = .35; w[id(a, n, 3)] = .3; }
    }
    int id(int s, int n, int f) const { return (s * L + n - 1) * NF + f; }
    int only(int s) const { return S * L * NF + s; }
    int none(int s, int n) const { return S * L * NF + S + s * (L + 1) + n; }

    void node(const int* end, int len, const vector<Source>& src, Node& r) {
        uint64_t h[9]; int n0 = Table::hashes(end, len, L, h); Cand c[16]; double z = 0;
        r.tok.clear(); r.p.clear(); srcmask.clear();
        for (int s = 0; s < S; s++) {
            const Slot* e = nullptr; int n = n0;
            while (n && !(e = src[s].t->find(h[n]))) n--;
            r.nf[s] = none(s, n); z += w[r.nf[s]];
            for (int m = n; m > 0 && m > n - 3; m--) {
                if (m < n) e = src[s].t->find(h[m]);
                int k = src[s].t->top(*e, m == n ? 16 : 8, c); double den = e->T + e->D;
                for (int i = 0; i < k; i++) {
                    int& a = where[c[i].tok];
                    if (a < 0) { a = r.tok.size(); r.tok.push_back(c[i].tok); r.p.push_back(0); srcmask.push_back(0); if (fs.size() <= (size_t)a) fs.emplace_back(); fs[a].clear(); }
                    int q = id(s, m, 0); float ls = log(c[i].c / den), lc = log(1. + c[i].c); bool rec = c[i].tok == e->last;
                    r.p[a] += w[q] + w[q + 1] * ls + w[q + 2] * lc + (rec ? w[q + 3] : 0);
                    auto& f = fs[a]; f.push_back({q, 1.f}); f.push_back({q + 1, ls}); f.push_back({q + 2, lc}); if (rec) f.push_back({q + 3, 1.f});
                    srcmask[a] |= 1 << s;
                }
            }
        }
        int K = r.tok.size(); double top = z, total = 0;
        if (extra) { fixed.fill(end, min(len, TUNED.maxn), tuned, TUNED); for (double x : fixed.w) total += x; }
        for (int a = 0; a < K; a++) {
            int m = srcmask[a]; if (!(m & (m - 1))) { int q = only(__builtin_ctz(m)); r.p[a] += w[q]; fs[a].push_back({q, 1.f}); }
            if (extra) { int b = fixed.where[r.tok[a]]; float x = log((b < 0 ? 0. : fixed.w[b] / total) + FLOOR); r.p[a] += w[P - 1] * x; fs[a].push_back({P - 1, x}); }
            top = max(top, r.p[a]); where[r.tok[a]] = -1;
        }
        double sum = r.none = exp(z - top); for (double& x : r.p) sum += x = exp(x - top);
        for (double& x : r.p) x /= sum;
        r.none /= sum;
    }
    void build(const Seq& ctx, const vector<Source>& src, int depth, Result& r) override {
        r.nodes.clear(); r.mass = 0; priority_queue<Path, vector<Path>, Later> heap; buf = ctx; size_t base = buf.size(); Node& n = spare;
        auto expand = [&](const Path& p, double mass) {
            buf.resize(base); buf.insert(buf.end(), p.tok, p.tok + p.len); node(buf.data() + buf.size(), min<size_t>(L, buf.size()), src, n);
            for (size_t i = 0; i < n.tok.size(); i++) { double m = mass * n.p[i]; if (m < 1e-4) continue; Path q = p; q.tok[q.len++] = n.tok[i]; q.neg = -m; heap.push(q); }
        };
        Path root{}; if (depth > 0) expand(root, 1.);
        while (!heap.empty() && (int)r.nodes.size() < width) {
            Path p = heap.top(); heap.pop(); r.nodes.push_back(p); r.mass += -p.neg;
            if (p.len < depth && (int)r.nodes.size() < width) expand(p, -p.neg);
        }
    }
    void learn(const Seq& ctx, const vector<Source>& src, const int* g, int n, const vector<char>&, vector<double>& losses, int& missed) override {
        buf = ctx; Node& nd = spare; touched.clear();
        auto add = [&](int q, double x) { if (!mark[q]) { mark[q] = 1; touched.push_back(q); } grad[q] += x; };
        for (int d = 0; d < n; d++) {
            node(buf.data() + buf.size(), min<size_t>(L, buf.size()), src, nd);
            int right = -1; for (size_t i = 0; i < nd.tok.size(); i++) if (nd.tok[i] == g[d]) right = i;
            losses.push_back(right < 0 ? -log(max(nd.none, 1e-300)) + logv : -log(max(nd.p[right], 1e-300))); missed += right < 0;
            if (lr > 0) {
                for (size_t i = 0; i < nd.tok.size(); i++) { double e = nd.p[i] - ((int)i == right); for (auto& f : fs[i]) add(f.first, e * f.second); }
                for (int s = 0; s < S; s++) add(nd.nf[s], nd.none - (right < 0));
            }
            buf.push_back(g[d]);
        }
        for (int q : touched) {
            double x = grad[q]; grad[q] = 0; mark[q] = 0; if (x == 0) continue;
            G[q] += x * x; w[q] = max(-10., min(10., w[q] - lr * x / sqrt(G[q])));
        }
    }
};

// ------------------------------------------------------------------ one arm: its memory, its ranking state, its request
struct Call { int tokens, nodes; double mass; int missed; vector<double> losses; };

struct Engine {
    bool mimir, wide, drafts; int maxn, noise; double noise_prior, draft_prior; vector<double> prior; vector<char> eos;
    vector<Table> bank, fake, tails; Table all_drafts, hist, rejected; Policy* pol; Mimir* rec = nullptr;
    vector<Source> src; Seq full, ctx; Result last; vector<Call> calls; vector<double> losses; bool log = true;

    // kind: fixed | bucket | tuned | mimir | mimirx. prior: weight of each store (fixed, bucket). draft_prior > 0: bucket with the old-draft source
    Engine(const string& kind, int width, vector<double> p, int fakes, double np, double dp, bool with_drafts, double lr, int vocab, const Seq& ends)
        : mimir(kind == "mimir" || kind == "mimirx"), wide(mimir || kind == "tuned"), drafts(wide ? with_drafts : dp > 0), maxn(wide ? 8 : 4), noise(fakes), noise_prior(np), draft_prior(dp),
          prior(p), eos(1 << 18, 0), all_drafts(maxn, wide, 1 << 16), hist(maxn, wide), rejected(maxn, wide) {
        for (int e : ends) eos[e] = 1;
        for (size_t s = 0; s < prior.size(); s++) bank.emplace_back(maxn, wide, 1 << 20);
        for (int k = 0; k < fakes; k++) fake.emplace_back(maxn, wide, 1 << 20);
        int S = 1 + prior.size() + fakes + 1 + (drafts ? 1 : 0);
        if (mimir) pol = rec = new Mimir(width, S, lr, vocab, kind == "mimirx"); else if (wide) pol = new Fixed(width, TUNED); else if (kind == "bucket") pol = new Bucket(width); else pol = new Fixed(width);
    }
    Engine(const Engine&) = delete;
    ~Engine() { delete pol; }
    void add(int store, const Seq& doc) { bank[store].append(doc); }
    // copy k of a document: same contexts, next token drawn from the same document
    void add_noise(int k, const Seq& doc, mt19937_64& g) { Seq next(doc.size()); for (int& x : next) x = doc[g() % doc.size()]; fake[k].append(doc, 0, &next); }

    void start(const Seq& prompt) {
        hist = Table(maxn, wide); rejected = Table(maxn, wide); tails.clear(); full = prompt; calls.clear(); hist.append(prompt); link();
    }
    void link() {       // the sources of the coming round, in the order of the production run
        auto fixed = [&](vector<Source>& to, double store, double noisy, double old, double x) {
            to.clear(); to.push_back({&hist, 1., 1}); for (size_t s = 0; s < bank.size(); s++) to.push_back({&bank[s], store < 0 ? prior[s] : store, 2});
            for (auto& f : fake) to.push_back({&f, noisy, 2});
            if (drafts) to.push_back({&all_drafts, old, 8});
            for (int k = (int)tails.size() - 1; k >= 0; k--, x *= .75) to.push_back({&tails[k], x, 4});
        };
        if (!mimir) { if (wide) fixed(src, TUNED_STORE, TUNED_STORE, TUNED_DRAFTS, TUNED_REJECTED); else fixed(src, -1, noise_prior, draft_prior, 1.5); return; }
        src.clear(); src.push_back({&hist, 0, 1}); for (auto& b : bank) src.push_back({&b, 0, 2});
        for (auto& f : fake) src.push_back({&f, 0, 2});
        src.push_back({&rejected, 0, 4}); if (drafts) src.push_back({&all_drafts, 0, 8});
        if (rec->extra) fixed(rec->tuned, TUNED_STORE, TUNED_STORE, TUNED_DRAFTS, TUNED_REJECTED);
    }
    const Result& build(const Seq& context, int depth) { ctx = context; pol->build(ctx, src, min(depth, MAXD), last); return last; }
    // the greedy tokens the drafter produced in the call just built, from the root on
    void learn(const int* g, int n) {
        losses.clear(); int m = 0; pol->learn(ctx, src, g, n, eos, losses, m);
        if (log) calls.push_back({n, (int)last.nodes.size(), last.mass, m, losses});
    }
    void observe(const Seq& d, int accepted, const Seq& emitted) {      // after the target has verified the draft
        Seq before(full.end() - min<size_t>(maxn, full.size()), full.end()); size_t a = accepted;
        if (a < min(d.size(), emitted.size()) && a + 1 < d.size()) {     // rejected part without the first wrong token, cut before end-of-text
            size_t e = a + 1; while (e < d.size() && !eos[d[e]]) e++;
            if (e > a + 1) {
                Seq s = before; size_t b = s.size() + a + 1; s.insert(s.end(), d.begin(), d.begin() + e);
                if (b > (size_t)maxn) { s.erase(s.begin(), s.begin() + (b - maxn)); b = maxn; }
                if (mimir) rejected.append(s, b);
                if (!mimir || rec->extra) { tails.emplace_back(maxn, wide, 1 << 7); tails.back().append(s, b); if (tails.size() > 4) tails.erase(tails.begin()); }
            }
        }
        if (drafts) { Seq s = before; size_t e = d.size(); if (!wide) for (e = 0; e < d.size() && !eos[d[e]];) e++;     // P81 cut before end-of-text
            s.insert(s.end(), d.begin(), d.begin() + e); all_drafts.append(s, before.size()); }
        Seq s = before; s.insert(s.end(), emitted.begin(), emitted.end()); hist.append(s, before.size());
        full.insert(full.end(), emitted.begin(), emitted.end()); link();
    }
};
