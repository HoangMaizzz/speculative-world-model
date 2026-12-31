// Calls that K policies need for recorded drafts while the content of two outside sources changes between requests.  usage: refresh IN OUT
// IN: int32 numbers written by refresh.py. OUT: one line per round, "stream request V_1 ... V_K".
#include "mimir_select.hpp"

static vector<int> input; static size_t at = 0;
static int number() { return input[at++]; }
static Seq seq() { int n = number(); Seq s(input.begin() + at, input.begin() + at + n); at += n; return s; }
struct Round { Seq draft, emitted; int accepted, offset; };

int main(int, char** arg) {
    ifstream in(arg[1], ios::binary); in.seekg(0, ios::end); size_t bytes = in.tellg(); in.seekg(0); input.resize(bytes / 4); in.read((char*)input.data(), bytes);
    FILE* out = fopen(arg[2], "w");
    Seq eos = seq(); int vocab = number(), limit = number();
    vector<Table> pool; for (int n = number(); n--;) {       // the contents a source can have: documents, each with the tokens that follow its contexts
        pool.emplace_back(8, true, 1 << 20);
        for (int docs = number(); docs--;) { Seq doc = seq(), next = seq(); pool.back().append(doc, 0, next.empty() ? nullptr : &next); }
    }
    vector<Seq> prompt(number()); vector<vector<Round>> run(prompt.size());
    for (size_t i = 0; i < prompt.size(); i++) {
        prompt[i] = seq();
        for (int n = number(); n--;) { Round r; r.draft = seq(); r.emitted = seq(); r.accepted = number(); r.offset = number(); run[i].push_back(r); }
    }
    vector<string> names(number()); for (auto& name : names) { Seq s = seq(); name = string(s.begin(), s.end()); }
    int sources = number(), streams = number();
    for (int s = 0; s < streams; s++) {
        Select memory(names, 64, .75, 0, .75, .25, .2, vocab, eos, 0, 1, sources); vector<int> held(sources, -1); auto& extra = memory.wide.extra;
        auto hold = [&](const vector<int>& want) {      // tables change places, so nothing is built twice
            for (int k = 0; k < sources; k++) if (held[k] != want[k] && held[k] >= 0) swap(extra[k], pool[held[k]]);
            for (int k = 0; k < sources; k++) if (held[k] != want[k] && want[k] >= 0) swap(extra[k], pool[want[k]]);
            held = want;
        };
        for (int q = 0, n = number(); q < n; q++) {
            int id = number(); vector<int> want(sources); for (int& x : want) x = number();
            hold(want); memory.start(prompt[id]);
            for (auto& r : run[id]) {
                fprintf(out, "%d %d", s, q);
                for (size_t k = 0; k < names.size(); k++) { int empty; fprintf(out, " %d", memory.replay(k, r.draft, min(16, limit - r.offset), empty)); }
                fprintf(out, "\n"); memory.observe(r.draft, r.accepted, r.emitted);
            }
        }
        hold(vector<int>(sources, -1));
    }
    fclose(out);
}
