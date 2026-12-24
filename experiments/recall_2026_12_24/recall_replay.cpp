// CPU replay of drafter calls on logged drafts, for three ways to build the retrieval tree inside the drafter:
//   fixed   production W-node tree, fixed source weights (retrieval_tree_policy, w32_backoff)
//   bucket  the count-table ranker of rank_calibration (fixed2_rank)
//   recall  online softmax ranking over sources, reimplemented from the text "Kich ban thi nghiem ReCALL" (24/12/2026)
// The tree never changes the drafter's greedy tokens, so on fixed-horizon logs the call count is exact.
// Every reading of the text that was not spelled out is listed in PROTOCOL.vi.md.
//
// usage: recall_replay INPUT.txt OUT_PREFIX key=value ...
//   policy=fixed|bucket|recall width=32 order=FILE(prompt ids) prior=0.75[,0.75...](one per store) noise=K noise_prior=x
//   seed=1 lr=0.2 freeze=N(learn on the first N prompts only) drafts=1|0 (source of all old drafts) outto=all|first|none
//   vocab=151936 calls=1|0 weights=1|0 init=WEIGHTS.csv draft_prior=x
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
struct Result { vector<Path> nodes; double mass = 0; };

struct Policy {
    int width; double build_ms = 0, learn_ms = 0;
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
    void fill(const int* end, int len, const vector<Source>& src) {
        clear(); uint64_t h[9]; int n0 = Table::hashes(end, len, 4, h); Cand c[16];
        for (auto& s : src) {
            const Slot* e = nullptr; int n = n0;
            while (n && !(e = s.t->find(h[n]))) n--;
            if (!n) continue;
            double factor = s.prior * pow(4., n); int k = s.t->top(*e, 8, c);
            for (int i = 0; i < k; i++) {
                int a = at(c[i].tok); w[a] += factor * (c[i].c / (double)(e->T + 1));
                agree[a]++; longest[a] = max(longest[a], n); kinds[a] |= s.bit;
            }
            if (n > 1) {
                e = s.t->find(h[n - 1]); k = s.t->top(*e, 8, c);
                for (int i = 0; i < k; i++) w[at(c[i].tok)] += factor * .35 * (c[i].c / (double)(e->T + 1));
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
    Merged m; Seq buf; explicit Fixed(int w) : Policy(w) {}
    void build(const Seq& ctx, const vector<Source>& src, int depth, Result& r) override {
        r.nodes.clear(); r.mass = 0; priority_queue<Path, vector<Path>, Later> heap; buf = ctx; size_t base = buf.size();
        auto expand = [&](const Path& p, double mass) {
            buf.resize(base); buf.insert(buf.end(), p.tok, p.tok + p.len);
            m.fill(buf.data() + buf.size(), min<size_t>(4, buf.size()), src);
            int idx[6]; double total; int n = m.best(6, idx, total);
            for (int i = 0; i < n; i++) if (m.w[idx[i]] > 0) {
                Path q = p; q.tok[q.len++] = m.tok[idx[i]]; q.neg = -mass * m.w[idx[i]] / total; heap.push(q);
            }
        };
        Path root{}; if (depth > 0) expand(root, 1.);
        while (!heap.empty() && (int)r.nodes.size() < width) {
            Path p = heap.top(); heap.pop(); r.nodes.push_back(p);
            if (p.len < depth && (int)r.nodes.size() < width) expand(p, -p.neg * .85);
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

struct Recall : Policy {
    static const int L = 8, NF = 4;                         // present, log share, log count, most recent
    int S, P; double lr, logv; vector<double> w, G, grad; vector<int> touched; vector<char> mark;
    vector<int> where; Seq buf;
    // one expanded node: candidate tokens, probabilities and their active features
    struct Node { vector<int> tok; vector<double> p; vector<int> off, src; vector<pair<int, float>> feat; vector<vector<int>> dummy; double none; int nf[8]; };
    vector<int> srcmask, order; vector<vector<pair<int, float>>> fs;
    Recall(int width, int s, double rate, int vocab) : Policy(width), S(s), P(s * L * NF + s + s * (L + 1)), lr(rate), logv(log((double)vocab)),
        w(P, 0), G(P, .1), grad(P, 0), mark(P, 0), where(1 << 18, -1) {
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
        int K = r.tok.size(); double top = z;
        for (int a = 0; a < K; a++) {
            int m = srcmask[a]; if (!(m & (m - 1))) { int q = only(__builtin_ctz(m)); r.p[a] += w[q]; fs[a].push_back({q, 1.f}); }
            top = max(top, r.p[a]); where[r.tok[a]] = -1;
        }
        double sum = r.none = exp(z - top); for (double& x : r.p) sum += x = exp(x - top);
        for (double& x : r.p) x /= sum;
        r.none /= sum;
    }
    void build(const Seq& ctx, const vector<Source>& src, int depth, Result& r) override {
        r.nodes.clear(); r.mass = 0; priority_queue<Path, vector<Path>, Later> heap; buf = ctx; size_t base = buf.size(); static Node n;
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
        buf = ctx; static Node nd; touched.clear();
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

// ------------------------------------------------------------------ data
struct Round { int offset, accepted, logged; Seq draft, emitted; };
struct Prompt { Seq pre, y; vector<Round> rounds; };
static Seq read_seq(istream& in) { int n; in >> n; Seq s(n); for (int& x : s) in >> x; return s; }

int main(int argc, char** argv) {
    map<string, string> o = {{"policy", "fixed"}, {"width", "32"}, {"order", ""}, {"prior", "0.75"}, {"noise", "0"}, {"noise_prior", "0.75"}, {"seed", "1"},
        {"lr", "0.2"}, {"freeze", "-1"}, {"drafts", "1"}, {"outto", "all"}, {"vocab", "151936"}, {"calls", "0"}, {"weights", "0"}, {"store", "1"}, {"init", ""}, {"draft_prior", "0"}};
    for (int i = 3; i < argc; i++) { string a = argv[i]; size_t e = a.find('='); if (e == string::npos || !o.count(a.substr(0, e))) { fprintf(stderr, "bad option %s\n", argv[i]); return 1; } o[a.substr(0, e)] = a.substr(e + 1); }
    ifstream in(argv[1]); string prefix = argv[2]; int horizon, max_new, stores, np; in >> horizon >> max_new; Seq eos_ids = read_seq(in);
    vector<char> eos(1 << 18, 0); for (int e : eos_ids) eos[e] = 1;
    in >> stores; vector<vector<Seq>> seeds(stores), docs(stores);
    for (int s = 0; s < stores; s++) for (auto* v : {&seeds[s], &docs[s]}) { int n; in >> n; v->resize(n); for (auto& d : *v) d = read_seq(in); }
    in >> np; vector<Prompt> P(np);
    for (auto& p : P) { p.pre = read_seq(in); p.y = read_seq(in); int r; in >> r; p.rounds.resize(r);
        for (auto& x : p.rounds) { in >> x.offset >> x.accepted >> x.logged; x.draft = read_seq(in); x.emitted = read_seq(in); } }
    if (!in) { fprintf(stderr, "truncated input\n"); return 1; }
    Seq order; if (o["order"].empty()) { order.resize(np); iota(order.begin(), order.end(), 0); } else { ifstream f(o["order"]); int x; while (f >> x) order.push_back(x); }

    const string kind = o["policy"]; const bool rc = kind == "recall"; const int maxn = rc ? 8 : 4, noise = stoi(o["noise"]);
    const double draft_prior = stod(o["draft_prior"]);   // count table only: the P81 source of old drafts
    const bool with_drafts = rc ? o["drafts"] == "1" : draft_prior > 0; const int freeze = stoi(o["freeze"]);
    vector<double> prior; { stringstream s(o["prior"]); string x; while (getline(s, x, ',')) prior.push_back(stod(x)); while ((int)prior.size() < stores) prior.push_back(prior.back()); }
    vector<Table> bank; for (int s = 0; s < stores; s++) { bank.emplace_back(maxn, rc, 1 << 20); for (auto& d : seeds[s]) bank[s].append(d); if (o["store"] == "1") for (auto& d : docs[s]) bank[s].append(d); }
    vector<Table> fake;
    for (int k = 0; k < noise; k++) {       // copy of store 0: same contexts, next token drawn from the same document
        mt19937_64 g(stoull(o["seed"]) * 1000 + k); fake.emplace_back(maxn, rc, 1 << 20);
        for (auto* v : {&seeds[0], &docs[0]}) for (auto& d : *v) { Seq next(d.size()); for (int& x : next) x = d[g() % d.size()]; fake[k].append(d, 0, &next); }
    }
    Table all_drafts(maxn, rc, 1 << 16);
    const int S = 1 + stores + noise + 1 + (with_drafts ? 1 : 0);
    Policy* pol; Recall* rec = nullptr; int width = stoi(o["width"]);
    if (rc) pol = rec = new Recall(width, S, stod(o["lr"]), stoi(o["vocab"])); else if (kind == "bucket") pol = new Bucket(width); else pol = new Fixed(width);
    if (rec && !o["init"].empty()) {        // start from the last weights of another run (its .weights.csv)
        ifstream f(o["init"]); string line, last, x; while (getline(f, line)) if (!line.empty()) last = line;
        stringstream q(last); getline(q, x, ','); for (double& v : rec->w) { if (!getline(q, x, ',')) { fprintf(stderr, "bad init\n"); return 1; } v = stod(x); }
    }
    FILE* out = fopen((prefix + ".csv").c_str(), "w"); fprintf(out, "prompt,position,tokens,rounds,draft_tokens,calls,logged,rounds_same,nodes,mass,missed,loss,build_ms,learn_ms,update_ms\n");
    FILE* calls = o["calls"] == "1" ? fopen((prefix + ".calls.jsonl").c_str(), "w") : nullptr;
    FILE* wf = rec && o["weights"] == "1" ? fopen((prefix + ".weights.csv").c_str(), "w") : nullptr;
    Result r; vector<double> losses;
    for (size_t at = 0; at < order.size(); at++) {
        const Prompt& p = P[order[at]]; if (rec && freeze >= 0 && (int)at >= freeze) rec->lr = 0;
        Table hist(maxn, rc), rejected(maxn, rc); vector<Table> tails; double update = 0; auto t0 = Clock::now();
        hist.append(p.pre); update += ms_since(t0); Seq full = p.pre;
        long n = 0, logged = 0, same = 0, nodes = 0, miss = 0, dtok = 0; double mass = 0, loss = 0; pol->build_ms = pol->learn_ms = 0;
        for (size_t ri = 0; ri < p.rounds.size(); ri++) {
            const Round& rd = p.rounds[ri]; const Seq& d = rd.draft; int H = min(horizon, max_new - rd.offset);
            vector<Source> src; src.push_back({&hist, 1., 1}); for (int s = 0; s < stores; s++) src.push_back({&bank[s], prior[s], 2});
            for (auto& f : fake) src.push_back({&f, stod(o["noise_prior"]), 2});
            if (rc) { src.push_back({&rejected, 0, 4}); if (with_drafts) src.push_back({&all_drafts, 0, 8}); }
            else { if (with_drafts) src.push_back({&all_drafts, draft_prior, 8}); double x = 1.5; for (int k = (int)tails.size() - 1; k >= 0; k--, x *= .75) src.push_back({&tails[k], x, 4}); }
            Seq ctx(full.end() - min<size_t>(8, full.size()), full.end()); size_t base0 = ctx.size(); (void)base0;
            size_t i = 0; long before = n; int ci = 0;
            while (i < d.size()) {
                auto t = Clock::now(); pol->build(ctx, src, H - (int)i - 1, r); pol->build_ms += ms_since(t);
                size_t j = i; const vector<Path>& nd = r.nodes;
                while (j + 1 < d.size() && !eos[d[j]]) {
                    int len = j - i + 1; bool in = false;
                    for (auto& q : nd) if (q.len == len && !memcmp(q.tok, d.data() + i, len * sizeof(int))) { in = true; break; }
                    if (!in) break;
                    j++;
                }
                losses.clear(); int m = 0; t = Clock::now(); pol->learn(ctx, src, d.data() + i, j - i + 1, eos, losses, m); pol->learn_ms += ms_since(t);
                n++; nodes += nd.size(); mass += r.mass; miss += m; for (double x : losses) loss += x;
                if (calls) {
                    fprintf(calls, "{\"prompt\":%d,\"round\":%zu,\"call\":%d,\"nodes\":%zu,\"width\":%d,\"mass\":%.6f,\"losses\":[", order[at], ri, ci, nd.size(), width, r.mass);
                    for (size_t k = 0; k < losses.size(); k++) fprintf(calls, "%s%.5f", k ? "," : "", losses[k]);
                    fprintf(calls, "],\"missed\":%d,\"ends_draft\":%s}\n", m, j + 1 >= d.size() ? "true" : "false");
                }
                ctx.insert(ctx.end(), d.begin() + i, d.begin() + j + 1); i = j + 1; ci++;
            }
            logged += rd.logged; same += n - before == rd.logged; dtok += d.size();
            auto t = Clock::now(); size_t from = full.size();
            // rejected part of the draft, without the first wrong token, cut before end-of-text
            size_t a = rd.accepted; Seq pre8(full.end() - min<size_t>(maxn, full.size()), full.end());
            if (a + 1 < d.size()) {
                size_t e = a + 1; while (e < d.size() && !eos[d[e]]) e++;
                if (e > a + 1) { Seq s = full; if (s.size() > 32) s.erase(s.begin(), s.end() - 32); size_t b = s.size() + a + 1; s.insert(s.end(), d.begin(), d.begin() + e);
                    s.erase(s.begin(), s.begin() + (b > (size_t)maxn ? b - maxn : 0)); b = min<size_t>(b, maxn);
                    if (rc) rejected.append(s, b); else { tails.emplace_back(4, false, 1 << 7); tails.back().append(s, b); if (tails.size() > 4) tails.erase(tails.begin()); } }
            }
            if (with_drafts) { Seq s = pre8; size_t e = d.size(); if (!rc) for (e = 0; e < d.size() && !eos[d[e]];) e++;     // P81 cut before end-of-text
                s.insert(s.end(), d.begin(), d.begin() + e); all_drafts.append(s, pre8.size()); }
            Seq s = pre8; s.insert(s.end(), rd.emitted.begin(), rd.emitted.end()); hist.append(s, pre8.size());
            full.insert(full.end(), rd.emitted.begin(), rd.emitted.end()); (void)from; update += ms_since(t);
        }
        auto t = Clock::now(); if (o["outto"] != "none") for (int s = 0; s < (o["outto"] == "first" ? 1 : stores); s++) bank[s].append(p.y); update += ms_since(t);
        fprintf(out, "%d,%zu,%zu,%zu,%ld,%ld,%ld,%ld,%ld,%.4f,%ld,%.4f,%.4f,%.4f,%.4f\n", order[at], at, p.y.size(), p.rounds.size(), dtok, n, logged, same, nodes, mass, miss, loss, pol->build_ms, pol->learn_ms, update);
        if (wf) { fprintf(wf, "%zu", at); for (double x : rec->w) fprintf(wf, ",%.5f", x); fputc('\n', wf); }
    }
    fclose(out); if (calls) fclose(calls); if (wf) fclose(wf);
}
