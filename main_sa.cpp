#include <bits/stdc++.h>
using namespace std;

/*
    main_sa.cpp - Simulated Annealing for Optioryx / Order Batching

    Correct score logic:
        START -> pick locations in fixed ASIS_SEQUENCE / snake order -> END

    Output:
      - submission_sa_<timestamp>_<tag>.csv     Kaggle submission
      - runs/sa_<timestamp>_<tag>.log           detailed run log
      - run_results_sa.csv                      global run summary
      - runs/sa_<timestamp>_<tag>_convergence.csv
      - runs/sa_<timestamp>_<tag>_wave_stats.csv

    Compile:
        g++ -O3 -std=c++17 main_sa.cpp -o sa

    Strong single run:
        ./sa --preset quality --start bestof2 --cooling geometric --neighbor mixed --iters-per-order 90 --runs 1

    Use an existing greedy submission as SA input:
        ./sa --preset quality --start input --input submission_greedy_plus_....csv --iters-per-order 90 --runs 1

    Batch for report data:
        ./sa --batch --runs 3 --iters-per-order 40
*/

// ============================================================
// File paths
// ============================================================

static const string PICK_DATA_FILE_1 = "data/pick_data.csv";
static const string PICK_DATA_FILE_2 = "pick_data.csv";
static const string DIST_MATRIX_FILE_1 = "data/dist_matrix.csv";
static const string DIST_MATRIX_FILE_2 = "dist_matrix.csv";

static const string OUTPUT_PREFIX = "submission_sa";
static const string RUN_DIR = "runs";
static const string RUN_SUMMARY_FILE = "run_results_sa.csv";

// ============================================================
// Config
// ============================================================

struct Config {
    string preset = "balanced";

    // start: greedy_left, greedy_hard, savings, bestof2, input
    string startMethod = "bestof2";
    string inputSubmission = "";

    // cooling: geometric, rational, linear
    string cooling = "geometric";

    // neighbor: relocate, swap, pairsplit, mixed
    string neighbor = "mixed";

    int nmax = 20;
    int randomSeed = 1;
    int runs = 1;

    int iterationsPerOrder = 60;
    int minIterationsPerWave = 2500;
    int logEvery = 500;

    double startAcceptProbability = 0.70;
    double finalTempRatio = 0.001;
    int tempSampleMoves = 250;

    int greedyCandidates = 220;
    int hardFallbackCandidates = 45;
    int savingsWindow = 220;
    double minMergeSaving = 0.0;

    int pairSample = 10;
    int splitTrials = 6;

    double pRelocate = 0.30;
    double pSwap = 0.35;
    double pPairSplit = 0.35;

    // Greedy insertion score weights
    double wDelta = 1.00;
    double wSpan = 0.020;
    double wCenter = 0.010;
    double wShared = 55.0;
    double wJaccard = 600.0;
    double wSaving = 0.12;
    double wHard = 0.006;
};

// ============================================================
// Data structures
// ============================================================

struct DistData {
    unordered_map<string, int> id;
    vector<string> name;
    vector<vector<double>> d;
    int startId = -1;
    int endId = -1;

    int getId(const string& s) {
        auto it = id.find(s);
        if (it != id.end()) return it->second;
        int newId = (int)name.size();
        id[s] = newId;
        name.push_back(s);
        for (auto& row : d) row.push_back(numeric_limits<double>::quiet_NaN());
        d.push_back(vector<double>(name.size(), numeric_limits<double>::quiet_NaN()));
        return newId;
    }

    double dist(int a, int b) const {
        double v = d[a][b];
        if (std::isnan(v)) {
            throw runtime_error("Afstand ontbreekt: " + name[a] + " -> " + name[b]);
        }
        return v;
    }
};

struct OrderData {
    string wave_id;
    string order_id;
    map<int, int> loc_to_seq; // locId -> ASIS_SEQUENCE
};

struct OrderInfo {
    string wave_id;
    string order_id;
    vector<pair<int, int>> locs; // (ASIS_SEQUENCE, locId)
    vector<int> locIds;          // sorted unique loc IDs for overlap calculations

    int firstSeq = 0;
    int lastSeq = 0;
    int span = 0;
    double center = 0.0;

    double singleCost = 0.0;
    double hardness = 0.0;
};

struct Route {
    string wave_id;
    vector<int> orderIdx;        // indices in wave.orders
    vector<pair<int, int>> locs; // merged locations
    vector<int> locIds;
    double cost = 0.0;
    double center = 0.0;
};

struct WaveInstance {
    string wave;
    vector<OrderInfo> orders;
    vector<Route> routes;
    double startScore = 0.0;
    double bestScore = 0.0;
};

struct MoveCandidate {
    bool valid = false;
    int ra = -1;
    int rb = -1;
    Route newA;
    Route newB;
    bool eraseB = false;
    double delta = 0.0;
    string type;
};

struct WaveSAStats {
    string wave;
    int orders = 0;
    int routesBefore = 0;
    int routesAfter = 0;
    double startScore = 0.0;
    double bestScore = 0.0;
    double runtime = 0.0;
    int iterations = 0;
    int proposed = 0;
    int accepted = 0;
    int improvingAccepted = 0;
};

struct RunResult {
    string tag;
    string submissionFile;
    string logFile;
    string convergenceFile;
    string waveStatsFile;
    double initialScore = 0.0;
    double finalScore = 0.0;
    double runtime = 0.0;
    int routes = 0;
    int orders = 0;
};

// ============================================================
// Utility
// ============================================================

static bool fileExists(const string& filename) {
    ifstream f(filename);
    return f.good();
}

static string chooseExistingFile(const string& a, const string& b) {
    if (fileExists(a)) return a;
    if (fileExists(b)) return b;
    return a;
}

static string trim(const string& s) {
    size_t a = 0;
    while (a < s.size() && isspace((unsigned char)s[a])) a++;
    size_t b = s.size();
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

static string lowerStr(string s) {
    for (char& c : s) c = (char)tolower((unsigned char)c);
    return s;
}

static vector<string> split_csv_line(const string& line) {
    vector<string> result;
    string cell;
    bool inQuotes = false;

    for (size_t i = 0; i < line.size(); i++) {
        char c = line[i];
        if (c == '"') {
            if (inQuotes && i + 1 < line.size() && line[i + 1] == '"') {
                cell.push_back('"');
                i++;
            } else {
                inQuotes = !inQuotes;
            }
        } else if (c == ',' && !inQuotes) {
            result.push_back(trim(cell));
            cell.clear();
        } else {
            cell.push_back(c);
        }
    }
    result.push_back(trim(cell));
    return result;
}

static string currentTimestamp() {
    auto now = chrono::system_clock::now();
    time_t t = chrono::system_clock::to_time_t(now);
    tm local_tm;
#ifdef _WIN32
    localtime_s(&local_tm, &t);
#else
    localtime_r(&t, &local_tm);
#endif
    stringstream ss;
    ss << put_time(&local_tm, "%Y%m%d_%H%M%S");
    return ss.str();
}

static void ensureRunDirectory() {
#ifdef _WIN32
    system(("if not exist " + RUN_DIR + " mkdir " + RUN_DIR).c_str());
#else
    system(("mkdir -p " + RUN_DIR).c_str());
#endif
}

static void logLine(ofstream& log, const string& msg) {
    cout << msg << "\n";
    if (log.is_open()) {
        log << msg << "\n";
        log.flush();
    }
}

static string safeName(string s) {
    for (char& c : s) {
        if (!isalnum((unsigned char)c) && c != '_' && c != '-') c = '_';
    }
    return s;
}

static string make_list_id(const string& wave, int batch_num) {
    string batch_id;
    if (batch_num < 10) batch_id = "L00" + to_string(batch_num);
    else if (batch_num < 100) batch_id = "L0" + to_string(batch_num);
    else batch_id = "L" + to_string(batch_num);
    return wave + "-MULTI-" + batch_id;
}

// ============================================================
// CLI / presets
// ============================================================

static bool argExists(int argc, char** argv, const string& key) {
    for (int i = 1; i < argc; i++) if (string(argv[i]) == key) return true;
    return false;
}

static string argValue(int argc, char** argv, const string& key, const string& def) {
    for (int i = 1; i + 1 < argc; i++) {
        if (string(argv[i]) == key) return string(argv[i + 1]);
    }
    return def;
}

static Config makePreset(const string& name) {
    Config c;
    c.preset = name;

    if (name == "fast") {
        c.iterationsPerOrder = 25;
        c.minIterationsPerWave = 1200;
        c.greedyCandidates = 160;
        c.hardFallbackCandidates = 30;
        c.tempSampleMoves = 120;
        c.pairSample = 7;
        c.splitTrials = 3;
    } else if (name == "balanced") {
        c.iterationsPerOrder = 55;
        c.minIterationsPerWave = 2500;
        c.greedyCandidates = 220;
        c.hardFallbackCandidates = 45;
        c.tempSampleMoves = 250;
        c.pairSample = 10;
        c.splitTrials = 6;
    } else if (name == "quality") {
        c.iterationsPerOrder = 90;
        c.minIterationsPerWave = 4500;
        c.greedyCandidates = 320;
        c.hardFallbackCandidates = 65;
        c.tempSampleMoves = 350;
        c.pairSample = 14;
        c.splitTrials = 8;
        c.finalTempRatio = 0.0005;
        c.pRelocate = 0.25;
        c.pSwap = 0.35;
        c.pPairSplit = 0.40;
    } else if (name == "explore") {
        c.iterationsPerOrder = 120;
        c.minIterationsPerWave = 5500;
        c.greedyCandidates = 280;
        c.hardFallbackCandidates = 60;
        c.tempSampleMoves = 450;
        c.pairSample = 18;
        c.splitTrials = 9;
        c.cooling = "rational";
        c.finalTempRatio = 0.002;
        c.startAcceptProbability = 0.80;
    }

    return c;
}

static void applyCliOverrides(Config& c, int argc, char** argv) {
    c.startMethod = argValue(argc, argv, "--start", c.startMethod);
    c.inputSubmission = argValue(argc, argv, "--input", c.inputSubmission);
    c.cooling = argValue(argc, argv, "--cooling", c.cooling);
    c.neighbor = argValue(argc, argv, "--neighbor", c.neighbor);

    c.nmax = stoi(argValue(argc, argv, "--nmax", to_string(c.nmax)));
    c.randomSeed = stoi(argValue(argc, argv, "--seed", to_string(c.randomSeed)));
    c.runs = stoi(argValue(argc, argv, "--runs", to_string(c.runs)));

    c.iterationsPerOrder = stoi(argValue(argc, argv, "--iters-per-order", to_string(c.iterationsPerOrder)));
    c.minIterationsPerWave = stoi(argValue(argc, argv, "--min-iters-wave", to_string(c.minIterationsPerWave)));
    c.logEvery = stoi(argValue(argc, argv, "--log-every", to_string(c.logEvery)));

    c.startAcceptProbability = stod(argValue(argc, argv, "--start-accept", to_string(c.startAcceptProbability)));
    c.finalTempRatio = stod(argValue(argc, argv, "--final-temp-ratio", to_string(c.finalTempRatio)));
    c.tempSampleMoves = stoi(argValue(argc, argv, "--temp-samples", to_string(c.tempSampleMoves)));

    c.greedyCandidates = stoi(argValue(argc, argv, "--greedy-candidates", to_string(c.greedyCandidates)));
    c.hardFallbackCandidates = stoi(argValue(argc, argv, "--hard-candidates", to_string(c.hardFallbackCandidates)));
    c.savingsWindow = stoi(argValue(argc, argv, "--savings-window", to_string(c.savingsWindow)));
    c.minMergeSaving = stod(argValue(argc, argv, "--min-merge-saving", to_string(c.minMergeSaving)));

    c.pairSample = stoi(argValue(argc, argv, "--pair-sample", to_string(c.pairSample)));
    c.splitTrials = stoi(argValue(argc, argv, "--split-trials", to_string(c.splitTrials)));

    c.pRelocate = stod(argValue(argc, argv, "--p-relocate", to_string(c.pRelocate)));
    c.pSwap = stod(argValue(argc, argv, "--p-swap", to_string(c.pSwap)));
    c.pPairSplit = stod(argValue(argc, argv, "--p-pairsplit", to_string(c.pPairSplit)));

    c.wDelta = stod(argValue(argc, argv, "--w-delta", to_string(c.wDelta)));
    c.wSpan = stod(argValue(argc, argv, "--w-span", to_string(c.wSpan)));
    c.wCenter = stod(argValue(argc, argv, "--w-center", to_string(c.wCenter)));
    c.wShared = stod(argValue(argc, argv, "--w-shared", to_string(c.wShared)));
    c.wJaccard = stod(argValue(argc, argv, "--w-jaccard", to_string(c.wJaccard)));
    c.wSaving = stod(argValue(argc, argv, "--w-saving", to_string(c.wSaving)));
    c.wHard = stod(argValue(argc, argv, "--w-hard", to_string(c.wHard)));
}

static void printHelp() {
    cout << "Usage:\n";
    cout << "  ./sa --preset quality --start bestof2 --cooling geometric --neighbor mixed --iters-per-order 90 --runs 1\n";
    cout << "  ./sa --preset quality --start input --input submission_greedy_plus_....csv --iters-per-order 90\n";
    cout << "  ./sa --batch --runs 3 --iters-per-order 40\n\n";
    cout << "Presets: fast, balanced, quality, explore\n";
    cout << "Start methods: greedy_left, greedy_hard, savings, bestof2, input\n";
    cout << "Cooling: geometric, rational, linear\n";
    cout << "Neighbourhood: relocate, swap, pairsplit, mixed\n";
}

// ============================================================
// Loading data
// ============================================================

static DistData load_dist_matrix(const string& filename) {
    ifstream file(filename);
    if (!file.is_open()) throw runtime_error("Kon dist_matrix.csv niet openen: " + filename);

    string line;
    if (!getline(file, line)) throw runtime_error("dist_matrix.csv is leeg.");

    DistData dist;
    vector<string> header = split_csv_line(line);
    vector<int> colIds;

    for (size_t i = 1; i < header.size(); i++) colIds.push_back(dist.getId(header[i]));

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        vector<string> row = split_csv_line(line);
        if (row.size() < 2) continue;

        int rowId = dist.getId(row[0]);
        for (size_t j = 1; j < row.size() && j <= colIds.size(); j++) {
            if (!row[j].empty()) dist.d[rowId][colIds[j - 1]] = stod(row[j]);
        }
    }

    if (!dist.id.count("START")) throw runtime_error("dist_matrix bevat geen START.");
    if (!dist.id.count("END")) throw runtime_error("dist_matrix bevat geen END.");
    dist.startId = dist.id.at("START");
    dist.endId = dist.id.at("END");
    return dist;
}

static map<string, vector<OrderData>> load_orders_by_wave(const string& filename, DistData& dist) {
    ifstream file(filename);
    if (!file.is_open()) throw runtime_error("Kon pick_data.csv niet openen: " + filename);

    string line;
    if (!getline(file, line)) throw runtime_error("pick_data.csv is leeg.");

    map<string, map<string, OrderData>> temp;

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        vector<string> row = split_csv_line(line);
        if (row.size() < 5) continue;

        string wave_id = row[0];
        string order_id = row[1];
        string location_id = row[2];
        if (wave_id.empty() || order_id.empty() || location_id.empty()) continue;

        int asis_seq = stoi(row[4]);
        int locId = dist.getId(location_id);

        OrderData& order = temp[wave_id][order_id];
        order.wave_id = wave_id;
        order.order_id = order_id;

        auto it = order.loc_to_seq.find(locId);
        if (it == order.loc_to_seq.end()) order.loc_to_seq[locId] = asis_seq;
        else it->second = min(it->second, asis_seq);
    }

    map<string, vector<OrderData>> orders_by_wave;
    for (auto& wp : temp) {
        for (auto& op : wp.second) orders_by_wave[wp.first].push_back(op.second);
    }
    return orders_by_wave;
}

// ============================================================
// Cost / location helpers
// ============================================================

static vector<int> locIdsFromLocs(const vector<pair<int, int>>& locs) {
    vector<int> ids;
    ids.reserve(locs.size());
    for (auto& x : locs) ids.push_back(x.second);
    sort(ids.begin(), ids.end());
    ids.erase(unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

static double route_cost_locs(const vector<pair<int, int>>& locs, const DistData& dist) {
    if (locs.empty()) return 0.0;
    double cost = dist.dist(dist.startId, locs.front().second);
    for (size_t i = 1; i < locs.size(); i++) cost += dist.dist(locs[i - 1].second, locs[i].second);
    cost += dist.dist(locs.back().second, dist.endId);
    return cost;
}

static vector<pair<int, int>> make_sorted_locs(const OrderData& o) {
    vector<pair<int, int>> v;
    v.reserve(o.loc_to_seq.size());
    for (auto& p : o.loc_to_seq) v.push_back({p.second, p.first});

    sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });

    vector<pair<int, int>> uniqueLocs;
    for (auto& x : v) {
        if (uniqueLocs.empty() || uniqueLocs.back().second != x.second) uniqueLocs.push_back(x);
    }
    return uniqueLocs;
}

static vector<pair<int, int>> merge_locs(const vector<pair<int, int>>& a, const vector<pair<int, int>>& b) {
    vector<pair<int, int>> r;
    r.reserve(a.size() + b.size());
    size_t i = 0, j = 0;

    auto push_unique = [&](const pair<int, int>& x) {
        if (r.empty() || r.back().second != x.second) r.push_back(x);
    };

    while (i < a.size() && j < b.size()) {
        if (a[i].second == b[j].second) {
            push_unique(a[i]);
            i++;
            j++;
        } else if (a[i].first < b[j].first || (a[i].first == b[j].first && a[i].second < b[j].second)) {
            push_unique(a[i++]);
        } else {
            push_unique(b[j++]);
        }
    }
    while (i < a.size()) push_unique(a[i++]);
    while (j < b.size()) push_unique(b[j++]);
    return r;
}

static int intersectionCountSorted(const vector<int>& a, const vector<int>& b) {
    int i = 0, j = 0, cnt = 0;
    while (i < (int)a.size() && j < (int)b.size()) {
        if (a[i] == b[j]) { cnt++; i++; j++; }
        else if (a[i] < b[j]) i++;
        else j++;
    }
    return cnt;
}

static double jaccardSorted(const vector<int>& a, const vector<int>& b) {
    int inter = intersectionCountSorted(a, b);
    int uni = (int)a.size() + (int)b.size() - inter;
    if (uni <= 0) return 0.0;
    return (double)inter / (double)uni;
}

static Route make_route_from_orders(const string& wave, const vector<int>& orderIdx, const vector<OrderInfo>& orders, const DistData& dist) {
    Route r;
    r.wave_id = wave;
    r.orderIdx = orderIdx;

    vector<pair<int, int>> merged;
    for (int idx : orderIdx) merged = merge_locs(merged, orders[idx].locs);

    r.locs = move(merged);
    r.locIds = locIdsFromLocs(r.locs);
    r.cost = route_cost_locs(r.locs, dist);
    r.center = r.locs.empty() ? 0.0 : 0.5 * (r.locs.front().first + r.locs.back().first);
    return r;
}

static double solution_score(const vector<Route>& routes) {
    double s = 0.0;
    for (const auto& r : routes) s += r.cost;
    return s;
}

static vector<OrderInfo> prepare_orders(const vector<OrderData>& raw, const DistData& dist) {
    vector<OrderInfo> orders;
    orders.reserve(raw.size());

    for (const auto& o : raw) {
        OrderInfo info;
        info.wave_id = o.wave_id;
        info.order_id = o.order_id;
        info.locs = make_sorted_locs(o);
        info.locIds = locIdsFromLocs(info.locs);

        if (!info.locs.empty()) {
            info.firstSeq = info.locs.front().first;
            info.lastSeq = info.locs.back().first;
            info.center = 0.5 * (info.firstSeq + info.lastSeq);
            info.span = info.lastSeq - info.firstSeq;
        }

        info.singleCost = route_cost_locs(info.locs, dist);
        info.hardness = info.singleCost + 0.20 * info.span + 0.50 * (double)info.locs.size();
        orders.push_back(move(info));
    }
    return orders;
}

// ============================================================
// Greedy start
// ============================================================

static double insertion_score(const Route& r, const OrderInfo& o, const vector<pair<int, int>>& merged, double newCost, const Config& cfg) {
    double delta = newCost - r.cost;
    int oldFirst = r.locs.empty() ? o.firstSeq : r.locs.front().first;
    int oldLast  = r.locs.empty() ? o.lastSeq  : r.locs.back().first;
    int newFirst = merged.empty() ? oldFirst : merged.front().first;
    int newLast  = merged.empty() ? oldLast  : merged.back().first;

    double spanInc = (newLast - newFirst) - (oldLast - oldFirst);
    double centerDist = fabs(o.center - r.center);
    int shared = intersectionCountSorted(r.locIds, o.locIds);
    double jac = jaccardSorted(r.locIds, o.locIds);
    double saving = r.cost + o.singleCost - newCost;

    return cfg.wDelta * delta
         + cfg.wSpan * spanInc
         + cfg.wCenter * centerDist
         - cfg.wShared * shared
         - cfg.wJaccard * jac
         - cfg.wSaving * saving
         - cfg.wHard * o.hardness;
}

static int choose_greedy_seed(const vector<OrderInfo>& orders, const vector<char>& alive, const string& mode) {
    int best = -1;
    double bestScore = -1e100;
    for (int i = 0; i < (int)orders.size(); i++) {
        if (!alive[i]) continue;
        double score = 0.0;
        if (mode == "left") score = -orders[i].center;
        else if (mode == "right") score = orders[i].center;
        else score = orders[i].hardness;
        if (score > bestScore) { bestScore = score; best = i; }
    }
    return best;
}

static vector<int> greedy_candidates(const vector<OrderInfo>& orders, const vector<char>& alive, const vector<int>& byHard, double center, const Config& cfg) {
    vector<pair<double, int>> scored;
    scored.reserve(orders.size());
    for (int i = 0; i < (int)orders.size(); i++) {
        if (alive[i]) scored.push_back({fabs(orders[i].center - center), i});
    }

    if ((int)scored.size() > cfg.greedyCandidates) {
        nth_element(scored.begin(), scored.begin() + cfg.greedyCandidates, scored.end());
        scored.resize(cfg.greedyCandidates);
    }

    vector<int> cand;
    cand.reserve(scored.size() + cfg.hardFallbackCandidates);
    for (auto& p : scored) cand.push_back(p.second);

    int added = 0;
    for (int idx : byHard) {
        if (added >= cfg.hardFallbackCandidates) break;
        if (alive[idx]) { cand.push_back(idx); added++; }
    }

    sort(cand.begin(), cand.end());
    cand.erase(unique(cand.begin(), cand.end()), cand.end());
    return cand;
}

static vector<Route> greedy_insert_start(const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg, const string& seedMode) {
    int n = (int)orders.size();
    vector<char> alive(n, 1);
    int remaining = n;

    vector<int> byHard(n);
    iota(byHard.begin(), byHard.end(), 0);
    sort(byHard.begin(), byHard.end(), [&](int a, int b) { return orders[a].hardness > orders[b].hardness; });

    vector<Route> routes;
    routes.reserve((n + cfg.nmax - 1) / cfg.nmax);

    while (remaining > 0) {
        int seed = choose_greedy_seed(orders, alive, seedMode);
        if (seed < 0) break;

        Route r;
        r.wave_id = orders[seed].wave_id;
        r.orderIdx.push_back(seed);
        r.locs = orders[seed].locs;
        r.locIds = orders[seed].locIds;
        r.cost = orders[seed].singleCost;
        r.center = orders[seed].center;
        alive[seed] = 0;
        remaining--;

        while ((int)r.orderIdx.size() < cfg.nmax && remaining > 0) {
            vector<int> cand = greedy_candidates(orders, alive, byHard, r.center, cfg);
            int best = -1;
            double bestScore = numeric_limits<double>::infinity();
            double bestCost = 0.0;
            vector<pair<int, int>> bestLocs;

            for (int idx : cand) {
                vector<pair<int, int>> merged = merge_locs(r.locs, orders[idx].locs);
                double newCost = route_cost_locs(merged, dist);
                double sc = insertion_score(r, orders[idx], merged, newCost, cfg);
                if (sc < bestScore) {
                    bestScore = sc;
                    best = idx;
                    bestCost = newCost;
                    bestLocs = move(merged);
                }
            }

            if (best < 0) break;
            r.orderIdx.push_back(best);
            r.locs = move(bestLocs);
            r.locIds = locIdsFromLocs(r.locs);
            r.cost = bestCost;
            r.center = r.locs.empty() ? 0.0 : 0.5 * (r.locs.front().first + r.locs.back().first);
            alive[best] = 0;
            remaining--;
        }

        routes.push_back(move(r));
    }

    return routes;
}

// ============================================================
// Savings start
// ============================================================

struct SavingPair {
    double score;
    int a;
    int b;
    bool operator<(const SavingPair& other) const { return score > other.score; }
};

static vector<Route> savings_start(const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg) {
    int n = (int)orders.size();
    vector<int> byCenter(n);
    iota(byCenter.begin(), byCenter.end(), 0);
    sort(byCenter.begin(), byCenter.end(), [&](int a, int b) { return orders[a].center < orders[b].center; });

    vector<SavingPair> pairs;
    pairs.reserve((size_t)n * min(n, cfg.savingsWindow));

    for (int pa = 0; pa < n; pa++) {
        int a = byCenter[pa];
        int R = min(n - 1, pa + cfg.savingsWindow);
        for (int pb = pa + 1; pb <= R; pb++) {
            int b = byCenter[pb];
            vector<pair<int, int>> merged = merge_locs(orders[a].locs, orders[b].locs);
            double mergedCost = route_cost_locs(merged, dist);
            double saving = orders[a].singleCost + orders[b].singleCost - mergedCost;
            int shared = intersectionCountSorted(orders[a].locIds, orders[b].locIds);
            double jac = jaccardSorted(orders[a].locIds, orders[b].locIds);
            double centerDist = fabs(orders[a].center - orders[b].center);
            double score = saving + cfg.wShared * shared + cfg.wJaccard * jac - cfg.wCenter * centerDist;
            pairs.push_back({score, a, b});
        }
    }

    sort(pairs.begin(), pairs.end());

    vector<Route> routes(n);
    vector<int> orderRoute(n);
    for (int i = 0; i < n; i++) {
        routes[i].wave_id = orders[i].wave_id;
        routes[i].orderIdx = {i};
        routes[i].locs = orders[i].locs;
        routes[i].locIds = orders[i].locIds;
        routes[i].cost = orders[i].singleCost;
        routes[i].center = orders[i].center;
        orderRoute[i] = i;
    }

    for (const auto& sp : pairs) {
        int ra = orderRoute[sp.a];
        int rb = orderRoute[sp.b];
        if (ra == rb) continue;
        if (routes[ra].orderIdx.empty() || routes[rb].orderIdx.empty()) continue;
        if ((int)routes[ra].orderIdx.size() + (int)routes[rb].orderIdx.size() > cfg.nmax) continue;

        vector<int> combined = routes[ra].orderIdx;
        combined.insert(combined.end(), routes[rb].orderIdx.begin(), routes[rb].orderIdx.end());
        double oldCost = routes[ra].cost + routes[rb].cost;
        Route newR = make_route_from_orders(orders[combined[0]].wave_id, combined, orders, dist);
        double gain = oldCost - newR.cost;

        if (gain + 1e-9 >= cfg.minMergeSaving) {
            routes[ra] = move(newR);
            for (int oi : routes[ra].orderIdx) orderRoute[oi] = ra;
            routes[rb].orderIdx.clear();
            routes[rb].locs.clear();
            routes[rb].locIds.clear();
            routes[rb].cost = 0.0;
        }
    }

    vector<Route> clean;
    for (auto& r : routes) if (!r.orderIdx.empty()) clean.push_back(move(r));
    return clean;
}

// ============================================================
// Optional input submission start
// ============================================================

static int findHeaderCol(const vector<string>& header, const string& wanted) {
    string w = lowerStr(wanted);
    for (int i = 0; i < (int)header.size(); i++) {
        if (lowerStr(header[i]) == w) return i;
    }
    return -1;
}

static vector<Route> input_submission_start(const string& submissionFile, const string& wave, const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg) {
    ifstream file(submissionFile);
    if (!file.is_open()) throw runtime_error("Kan input submission niet openen: " + submissionFile);

    string line;
    if (!getline(file, line)) throw runtime_error("Input submission is leeg: " + submissionFile);
    vector<string> header = split_csv_line(line);

    int colWave = findHeaderCol(header, "WAVE_ID");
    int colOrder = findHeaderCol(header, "ORDER_ID");
    int colList = findHeaderCol(header, "LIST_ID");
    if (colWave < 0 || colOrder < 0 || colList < 0) {
        throw runtime_error("Input submission mist WAVE_ID, ORDER_ID of LIST_ID kolom.");
    }

    unordered_map<string, int> orderToIdx;
    for (int i = 0; i < (int)orders.size(); i++) orderToIdx[orders[i].order_id] = i;

    map<string, vector<int>> groups;
    int rowsForWave = 0;

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        vector<string> row = split_csv_line(line);
        int maxCol = max(colWave, max(colOrder, colList));
        if ((int)row.size() <= maxCol) continue;
        if (row[colWave] != wave) continue;

        auto it = orderToIdx.find(row[colOrder]);
        if (it == orderToIdx.end()) continue;
        groups[row[colList]].push_back(it->second);
        rowsForWave++;
    }

    if (rowsForWave == 0) {
        throw runtime_error("Input submission bevat geen rijen voor wave " + wave);
    }

    vector<Route> routes;
    routes.reserve(groups.size());
    for (auto& gp : groups) {
        if ((int)gp.second.size() > cfg.nmax) {
            throw runtime_error("Input submission route groter dan nmax in wave " + wave + ": " + gp.first);
        }
        routes.push_back(make_route_from_orders(wave, gp.second, orders, dist));
    }
    return routes;
}

static vector<Route> build_start_solution(const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg, const string& wave) {
    if (cfg.startMethod == "input" || !cfg.inputSubmission.empty()) {
        if (cfg.inputSubmission.empty()) throw runtime_error("--start input vereist --input <submission.csv>");
        return input_submission_start(cfg.inputSubmission, wave, orders, dist, cfg);
    }
    if (cfg.startMethod == "greedy_left") return greedy_insert_start(orders, dist, cfg, "left");
    if (cfg.startMethod == "greedy_hard") return greedy_insert_start(orders, dist, cfg, "hard");
    if (cfg.startMethod == "savings") return savings_start(orders, dist, cfg);
    if (cfg.startMethod == "bestof2") {
        vector<Route> a = greedy_insert_start(orders, dist, cfg, "left");
        vector<Route> b = savings_start(orders, dist, cfg);
        return solution_score(a) <= solution_score(b) ? a : b;
    }
    return greedy_insert_start(orders, dist, cfg, "left");
}

// ============================================================
// Route pair and split helpers
// ============================================================

static int choose_near_route(const vector<Route>& routes, int ra, const Config& cfg, mt19937& rng) {
    if (routes.size() <= 1) return -1;
    uniform_int_distribution<int> U(0, (int)routes.size() - 1);

    int best = -1;
    double bestDist = 1e100;
    for (int s = 0; s < max(1, cfg.pairSample); s++) {
        int rb = U(rng);
        if (rb == ra) continue;
        if (routes[rb].orderIdx.empty()) continue;
        double cd = fabs(routes[ra].center - routes[rb].center);
        if (cd < bestDist) { bestDist = cd; best = rb; }
    }
    if (best >= 0) return best;

    for (int tries = 0; tries < 20; tries++) {
        int rb = U(rng);
        if (rb != ra && !routes[rb].orderIdx.empty()) return rb;
    }
    return -1;
}

static vector<Route> split_two_routes(const vector<int>& combined, const string& wave, const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg, mt19937& rng) {
    int m = (int)combined.size();
    if (m <= cfg.nmax) return {make_route_from_orders(wave, combined, orders, dist)};

    int minSizeA = max(1, m - cfg.nmax);
    int maxSizeA = min(cfg.nmax, m - 1);

    double bestCost = numeric_limits<double>::infinity();
    vector<Route> bestRoutes;

    vector<int> sorted = combined;
    sort(sorted.begin(), sorted.end(), [&](int a, int b) { return orders[a].center < orders[b].center; });

    vector<pair<int, int>> seedPairs;
    seedPairs.push_back({sorted.front(), sorted.back()});
    vector<int> byHard = combined;
    sort(byHard.begin(), byHard.end(), [&](int a, int b) { return orders[a].hardness > orders[b].hardness; });
    if (byHard.size() >= 2) seedPairs.push_back({byHard[0], byHard[1]});

    uniform_int_distribution<int> U(0, m - 1);

    for (int t = 0; t < cfg.splitTrials; t++) {
        int sa, sb;
        if (t < (int)seedPairs.size()) {
            sa = seedPairs[t].first;
            sb = seedPairs[t].second;
        } else {
            sa = combined[U(rng)];
            sb = combined[U(rng)];
            if (sa == sb) sb = combined[(U(rng) + 1) % m];
        }

        vector<int> Aidx = {sa};
        vector<int> Bidx = {sb};
        unordered_set<int> used;
        used.insert(sa);
        used.insert(sb);

        Route A = make_route_from_orders(wave, Aidx, orders, dist);
        Route B = make_route_from_orders(wave, Bidx, orders, dist);

        vector<int> remaining;
        for (int x : combined) if (!used.count(x)) remaining.push_back(x);

        while (!remaining.empty()) {
            int bestPos = -1;
            int bestSide = -1;
            double bestRegret = -1e100;

            for (int p = 0; p < (int)remaining.size(); p++) {
                int oi = remaining[p];
                double deltaA = 1e100;
                double deltaB = 1e100;

                if ((int)A.orderIdx.size() < maxSizeA) {
                    vector<pair<int, int>> mA = merge_locs(A.locs, orders[oi].locs);
                    deltaA = route_cost_locs(mA, dist) - A.cost;
                }
                if ((int)B.orderIdx.size() < cfg.nmax) {
                    vector<pair<int, int>> mB = merge_locs(B.locs, orders[oi].locs);
                    deltaB = route_cost_locs(mB, dist) - B.cost;
                }
                if ((int)A.orderIdx.size() < minSizeA) deltaB = 1e100;

                int side = (deltaA <= deltaB) ? 0 : 1;
                double regret = fabs(deltaA - deltaB);
                if (regret > bestRegret) { bestRegret = regret; bestPos = p; bestSide = side; }
            }

            if (bestPos < 0) break;
            int oi = remaining[bestPos];
            remaining.erase(remaining.begin() + bestPos);

            if (bestSide == 0) {
                A.orderIdx.push_back(oi);
                A = make_route_from_orders(wave, A.orderIdx, orders, dist);
            } else {
                B.orderIdx.push_back(oi);
                B = make_route_from_orders(wave, B.orderIdx, orders, dist);
            }
        }

        if (A.orderIdx.empty() || B.orderIdx.empty()) continue;
        if ((int)A.orderIdx.size() > cfg.nmax || (int)B.orderIdx.size() > cfg.nmax) continue;

        double cost = A.cost + B.cost;
        if (cost < bestCost) {
            bestCost = cost;
            bestRoutes = {A, B};
        }
    }

    if (bestRoutes.empty()) {
        vector<int> Aidx, Bidx;
        for (int i = 0; i < m; i++) {
            if ((int)Aidx.size() < maxSizeA) Aidx.push_back(combined[i]);
            else Bidx.push_back(combined[i]);
        }
        bestRoutes = {
            make_route_from_orders(wave, Aidx, orders, dist),
            make_route_from_orders(wave, Bidx, orders, dist)
        };
    }

    return bestRoutes;
}

// ============================================================
// Move generators
// ============================================================

static MoveCandidate propose_relocate(const vector<Route>& routes, const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg, mt19937& rng) {
    MoveCandidate mv;
    mv.type = "relocate";
    if (routes.size() < 2) return mv;

    uniform_int_distribution<int> Uroute(0, (int)routes.size() - 1);
    for (int tries = 0; tries < 40; tries++) {
        int ra = Uroute(rng);
        int rb = choose_near_route(routes, ra, cfg, rng);
        if (rb < 0 || rb == ra) continue;
        if (routes[ra].orderIdx.size() <= 1) continue;
        if ((int)routes[rb].orderIdx.size() >= cfg.nmax) continue;

        uniform_int_distribution<int> Uorder(0, (int)routes[ra].orderIdx.size() - 1);
        int pos = Uorder(rng);
        int oi = routes[ra].orderIdx[pos];

        vector<int> Aidx = routes[ra].orderIdx;
        vector<int> Bidx = routes[rb].orderIdx;
        Aidx.erase(Aidx.begin() + pos);
        Bidx.push_back(oi);

        Route newA = make_route_from_orders(routes[ra].wave_id, Aidx, orders, dist);
        Route newB = make_route_from_orders(routes[rb].wave_id, Bidx, orders, dist);

        mv.valid = true;
        mv.ra = ra;
        mv.rb = rb;
        mv.newA = move(newA);
        mv.newB = move(newB);
        mv.delta = mv.newA.cost + mv.newB.cost - routes[ra].cost - routes[rb].cost;
        return mv;
    }
    return mv;
}

static MoveCandidate propose_swap(const vector<Route>& routes, const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg, mt19937& rng) {
    MoveCandidate mv;
    mv.type = "swap";
    if (routes.size() < 2) return mv;

    uniform_int_distribution<int> Uroute(0, (int)routes.size() - 1);
    for (int tries = 0; tries < 40; tries++) {
        int ra = Uroute(rng);
        int rb = choose_near_route(routes, ra, cfg, rng);
        if (rb < 0 || rb == ra) continue;
        if (routes[ra].orderIdx.empty() || routes[rb].orderIdx.empty()) continue;

        uniform_int_distribution<int> Ua(0, (int)routes[ra].orderIdx.size() - 1);
        uniform_int_distribution<int> Ub(0, (int)routes[rb].orderIdx.size() - 1);
        int pa = Ua(rng);
        int pb = Ub(rng);

        vector<int> Aidx = routes[ra].orderIdx;
        vector<int> Bidx = routes[rb].orderIdx;
        swap(Aidx[pa], Bidx[pb]);

        Route newA = make_route_from_orders(routes[ra].wave_id, Aidx, orders, dist);
        Route newB = make_route_from_orders(routes[rb].wave_id, Bidx, orders, dist);

        mv.valid = true;
        mv.ra = ra;
        mv.rb = rb;
        mv.newA = move(newA);
        mv.newB = move(newB);
        mv.delta = mv.newA.cost + mv.newB.cost - routes[ra].cost - routes[rb].cost;
        return mv;
    }
    return mv;
}

static MoveCandidate propose_pair_split(const vector<Route>& routes, const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg, mt19937& rng) {
    MoveCandidate mv;
    mv.type = "pairsplit";
    if (routes.size() < 2) return mv;

    uniform_int_distribution<int> Uroute(0, (int)routes.size() - 1);
    for (int tries = 0; tries < 40; tries++) {
        int ra = Uroute(rng);
        int rb = choose_near_route(routes, ra, cfg, rng);
        if (rb < 0 || rb == ra) continue;
        if (ra > rb) swap(ra, rb);

        vector<int> combined = routes[ra].orderIdx;
        combined.insert(combined.end(), routes[rb].orderIdx.begin(), routes[rb].orderIdx.end());
        if (combined.empty()) continue;
        if ((int)combined.size() > 2 * cfg.nmax) continue;

        vector<Route> rebuilt = split_two_routes(combined, routes[ra].wave_id, orders, dist, cfg, rng);
        if (rebuilt.empty()) continue;

        double oldCost = routes[ra].cost + routes[rb].cost;
        double newCost = 0.0;
        for (const auto& r : rebuilt) newCost += r.cost;

        mv.valid = true;
        mv.ra = ra;
        mv.rb = rb;
        mv.newA = rebuilt[0];
        if (rebuilt.size() == 1) mv.eraseB = true;
        else { mv.newB = rebuilt[1]; mv.eraseB = false; }
        mv.delta = newCost - oldCost;
        return mv;
    }
    return mv;
}

static MoveCandidate propose_move(const vector<Route>& routes, const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg, mt19937& rng) {
    string mode = cfg.neighbor;
    if (mode == "mixed") {
        uniform_real_distribution<double> U(0.0, 1.0);
        double total = cfg.pRelocate + cfg.pSwap + cfg.pPairSplit;
        double x = U(rng);
        if (x < cfg.pRelocate / total) mode = "relocate";
        else if (x < (cfg.pRelocate + cfg.pSwap) / total) mode = "swap";
        else mode = "pairsplit";
    }

    MoveCandidate mv;
    if (mode == "relocate") {
        mv = propose_relocate(routes, orders, dist, cfg, rng);
        if (!mv.valid) mv = propose_swap(routes, orders, dist, cfg, rng);
        if (!mv.valid) mv = propose_pair_split(routes, orders, dist, cfg, rng);
        return mv;
    }
    if (mode == "swap") {
        mv = propose_swap(routes, orders, dist, cfg, rng);
        if (!mv.valid) mv = propose_pair_split(routes, orders, dist, cfg, rng);
        return mv;
    }
    if (mode == "pairsplit") {
        mv = propose_pair_split(routes, orders, dist, cfg, rng);
        if (!mv.valid) mv = propose_swap(routes, orders, dist, cfg, rng);
        return mv;
    }

    mv = propose_pair_split(routes, orders, dist, cfg, rng);
    if (!mv.valid) mv = propose_swap(routes, orders, dist, cfg, rng);
    if (!mv.valid) mv = propose_relocate(routes, orders, dist, cfg, rng);
    return mv;
}

static void apply_move(vector<Route>& routes, const MoveCandidate& mv) {
    if (!mv.valid) return;
    routes[mv.ra] = mv.newA;
    if (mv.eraseB) routes.erase(routes.begin() + mv.rb);
    else routes[mv.rb] = mv.newB;
}

// ============================================================
// SA temperature and loop
// ============================================================

static double estimate_initial_temperature(const vector<Route>& routes, const vector<OrderInfo>& orders, const DistData& dist, const Config& cfg, mt19937& rng) {
    vector<double> positives;
    positives.reserve(cfg.tempSampleMoves);

    for (int i = 0; i < cfg.tempSampleMoves; i++) {
        MoveCandidate mv = propose_move(routes, orders, dist, cfg, rng);
        if (mv.valid && mv.delta > 1e-9) positives.push_back(mv.delta);
    }

    if (positives.empty()) return 1000.0;
    double avg = accumulate(positives.begin(), positives.end(), 0.0) / positives.size();
    double p = min(0.95, max(0.05, cfg.startAcceptProbability));
    return -avg / log(p);
}

static double temperature_at(int iter, int maxIter, double T0, const Config& cfg) {
    double finalRatio = max(1e-12, cfg.finalTempRatio);
    double progress = (double)iter / max(1, maxIter);

    if (cfg.cooling == "geometric") {
        double alpha = pow(finalRatio, 1.0 / max(1, maxIter));
        return T0 * pow(alpha, iter);
    }
    if (cfg.cooling == "linear") {
        double ratio = 1.0 - progress * (1.0 - finalRatio);
        return T0 * max(finalRatio, ratio);
    }
    if (cfg.cooling == "rational") {
        double beta = (1.0 / finalRatio - 1.0) / max(1, maxIter);
        return T0 / (1.0 + beta * iter);
    }

    double alpha = pow(finalRatio, 1.0 / max(1, maxIter));
    return T0 * pow(alpha, iter);
}

static WaveSAStats sa_wave(WaveInstance& waveData, const DistData& dist, const Config& cfg, mt19937& rng, ofstream& conv, long long& globalIter, double baseTotalWithoutWave) {
    auto t0 = chrono::high_resolution_clock::now();

    vector<Route> current = waveData.routes;
    double currentScore = solution_score(current);
    vector<Route> best = current;
    double bestScore = currentScore;

    int nOrders = (int)waveData.orders.size();
    int maxIter = max(cfg.minIterationsPerWave, cfg.iterationsPerOrder * nOrders);

    double T0 = estimate_initial_temperature(current, waveData.orders, dist, cfg, rng);
    uniform_real_distribution<double> U(0.0, 1.0);

    int proposed = 0;
    int accepted = 0;
    int improvingAccepted = 0;

    for (int it = 1; it <= maxIter; it++) {
        double T = temperature_at(it, maxIter, T0, cfg);
        MoveCandidate mv = propose_move(current, waveData.orders, dist, cfg, rng);

        if (mv.valid) {
            proposed++;
            bool accept = false;
            if (mv.delta <= 0.0) accept = true;
            else if (T > 1e-12) {
                double prob = exp(-mv.delta / T);
                if (U(rng) < prob) accept = true;
            }

            if (accept) {
                apply_move(current, mv);
                currentScore += mv.delta;
                accepted++;
                if (mv.delta < -1e-9) improvingAccepted++;
                if (currentScore < bestScore - 1e-9) {
                    bestScore = currentScore;
                    best = current;
                }
            }
        }

        if (it % cfg.logEvery == 0 || it == maxIter) {
            double totalProjection = baseTotalWithoutWave + bestScore;
            double accRate = proposed > 0 ? (double)accepted / proposed : 0.0;
            conv << globalIter + it << ","
                 << waveData.wave << ","
                 << it << ","
                 << fixed << setprecision(8) << T << ","
                 << fixed << setprecision(5) << currentScore << ","
                 << fixed << setprecision(5) << bestScore << ","
                 << fixed << setprecision(5) << totalProjection << ","
                 << proposed << ","
                 << accepted << ","
                 << fixed << setprecision(6) << accRate << "\n";
        }
    }

    globalIter += maxIter;
    waveData.routes = best;
    waveData.bestScore = bestScore;

    auto t1 = chrono::high_resolution_clock::now();
    double runtime = chrono::duration<double>(t1 - t0).count();

    WaveSAStats stats;
    stats.wave = waveData.wave;
    stats.orders = nOrders;
    stats.routesAfter = (int)best.size();
    stats.startScore = waveData.startScore;
    stats.bestScore = bestScore;
    stats.runtime = runtime;
    stats.iterations = maxIter;
    stats.proposed = proposed;
    stats.accepted = accepted;
    stats.improvingAccepted = improvingAccepted;
    return stats;
}

// ============================================================
// Validation / output
// ============================================================

static void validate_wave(const WaveInstance& w, const Config& cfg) {
    vector<int> seen(w.orders.size(), 0);

    for (const Route& r : w.routes) {
        if (r.wave_id != w.wave) throw runtime_error("Route met verkeerde wave gevonden.");
        if ((int)r.orderIdx.size() > cfg.nmax) throw runtime_error("NMAX overtreden in wave " + w.wave);
        for (int idx : r.orderIdx) {
            if (idx < 0 || idx >= (int)w.orders.size()) throw runtime_error("Ongeldige order index in wave " + w.wave);
            seen[idx]++;
        }
    }

    for (int i = 0; i < (int)w.orders.size(); i++) {
        if (seen[i] == 0) throw runtime_error("Order ontbreekt in wave " + w.wave + ": " + w.orders[i].order_id);
        if (seen[i] > 1) throw runtime_error("Order dubbel toegewezen in wave " + w.wave + ": " + w.orders[i].order_id);
    }
}

static void write_submission(const vector<WaveInstance>& waves, const string& submissionFile) {
    ofstream out(submissionFile);
    if (!out.is_open()) throw runtime_error("Kon submission file niet schrijven: " + submissionFile);

    out << ",WAVE_ID,ORDER_ID,LIST_ID\n";
    long long rowIndex = 0;

    for (const WaveInstance& w : waves) {
        int batch_num = 0;
        for (const Route& r : w.routes) {
            string list_id = make_list_id(w.wave, batch_num++);
            for (int idx : r.orderIdx) {
                out << rowIndex++ << "," << w.wave << "," << w.orders[idx].order_id << "," << list_id << "\n";
            }
        }
    }
}

static void appendRunSummary(const string& summaryFile, const string& timestamp, const Config& cfg, const RunResult& res, const string& pickFile, const string& distFile) {
    bool exists = fileExists(summaryFile);
    ofstream out(summaryFile, ios::app);
    if (!out.is_open()) {
        cerr << "ERROR: kon summary CSV niet openen: " << summaryFile << "\n";
        return;
    }

    if (!exists) {
        out << "timestamp,tag,preset,start_method,input_submission,cooling,neighbor,initial_score,final_score,improvement,"
            << "runtime_seconds,routes,orders,nmax,iterations_per_order,min_iterations_per_wave,log_every,"
            << "start_accept_probability,final_temp_ratio,temp_sample_moves,greedy_candidates,hard_candidates,"
            << "savings_window,pair_sample,split_trials,p_relocate,p_swap,p_pairsplit,"
            << "w_delta,w_span,w_center,w_shared,w_jaccard,w_saving,w_hard,"
            << "seed,pick_file,dist_file,submission_file,log_file,convergence_file,wave_stats_file\n";
    }

    double improvement = res.initialScore - res.finalScore;
    out << timestamp << ","
        << res.tag << ","
        << cfg.preset << ","
        << cfg.startMethod << ","
        << cfg.inputSubmission << ","
        << cfg.cooling << ","
        << cfg.neighbor << ","
        << fixed << setprecision(5) << res.initialScore << ","
        << fixed << setprecision(5) << res.finalScore << ","
        << fixed << setprecision(5) << improvement << ","
        << fixed << setprecision(6) << res.runtime << ","
        << res.routes << ","
        << res.orders << ","
        << cfg.nmax << ","
        << cfg.iterationsPerOrder << ","
        << cfg.minIterationsPerWave << ","
        << cfg.logEvery << ","
        << cfg.startAcceptProbability << ","
        << cfg.finalTempRatio << ","
        << cfg.tempSampleMoves << ","
        << cfg.greedyCandidates << ","
        << cfg.hardFallbackCandidates << ","
        << cfg.savingsWindow << ","
        << cfg.pairSample << ","
        << cfg.splitTrials << ","
        << cfg.pRelocate << ","
        << cfg.pSwap << ","
        << cfg.pPairSplit << ","
        << cfg.wDelta << ","
        << cfg.wSpan << ","
        << cfg.wCenter << ","
        << cfg.wShared << ","
        << cfg.wJaccard << ","
        << cfg.wSaving << ","
        << cfg.wHard << ","
        << cfg.randomSeed << ","
        << pickFile << ","
        << distFile << ","
        << res.submissionFile << ","
        << res.logFile << ","
        << res.convergenceFile << ","
        << res.waveStatsFile << "\n";
}

// ============================================================
// Run one config
// ============================================================

static RunResult run_one(const Config& cfg, const string& timestamp, int runIndex, const map<string, vector<OrderData>>& raw_by_wave, const DistData& dist, const string& pickFile, const string& distFile) {
    auto T0 = chrono::high_resolution_clock::now();

    string tag = safeName(cfg.preset + "_" + cfg.startMethod + "_" + cfg.cooling + "_" + cfg.neighbor + "_seed" + to_string(cfg.randomSeed) + "_run" + to_string(runIndex));
    string submissionFile = OUTPUT_PREFIX + "_" + timestamp + "_" + tag + ".csv";
    string logFile = RUN_DIR + "/sa_" + timestamp + "_" + tag + ".log";
    string convergenceFile = RUN_DIR + "/sa_" + timestamp + "_" + tag + "_convergence.csv";
    string waveStatsFile = RUN_DIR + "/sa_" + timestamp + "_" + tag + "_wave_stats.csv";

    ofstream log(logFile);
    ofstream conv(convergenceFile);
    ofstream waveStats(waveStatsFile);
    if (!conv.is_open()) throw runtime_error("Kon convergence CSV niet aanmaken: " + convergenceFile);
    if (!waveStats.is_open()) throw runtime_error("Kon wave stats CSV niet aanmaken: " + waveStatsFile);

    conv << "global_iteration,wave,wave_iteration,temperature,current_wave_score,best_wave_score,total_best_projection,proposed,accepted,acceptance_rate\n";
    waveStats << "wave,orders,routes_before,routes_after,start_score,best_score,improvement,runtime_seconds,iterations,proposed,accepted,improving_accepted,acceptance_rate\n";

    logLine(log, "========================================");
    logLine(log, "SA RUN START");
    logLine(log, "========================================");
    logLine(log, "Timestamp: " + timestamp);
    logLine(log, "Tag: " + tag);
    logLine(log, "Preset: " + cfg.preset);
    logLine(log, "Start method: " + cfg.startMethod);
    logLine(log, "Input submission: " + (cfg.inputSubmission.empty() ? string("none") : cfg.inputSubmission));
    logLine(log, "Cooling: " + cfg.cooling);
    logLine(log, "Neighbourhood: " + cfg.neighbor);
    logLine(log, "Seed: " + to_string(cfg.randomSeed));
    logLine(log, "Pick data file: " + pickFile);
    logLine(log, "Distance matrix file: " + distFile);
    logLine(log, "Submission file: " + submissionFile);
    logLine(log, "");
    logLine(log, "Parameters:");
    logLine(log, "  nmax = " + to_string(cfg.nmax));
    logLine(log, "  iterationsPerOrder = " + to_string(cfg.iterationsPerOrder));
    logLine(log, "  minIterationsPerWave = " + to_string(cfg.minIterationsPerWave));
    logLine(log, "  startAcceptProbability = " + to_string(cfg.startAcceptProbability));
    logLine(log, "  finalTempRatio = " + to_string(cfg.finalTempRatio));
    logLine(log, "  greedyCandidates = " + to_string(cfg.greedyCandidates));
    logLine(log, "  savingsWindow = " + to_string(cfg.savingsWindow));
    logLine(log, "  pairSample = " + to_string(cfg.pairSample));
    logLine(log, "  splitTrials = " + to_string(cfg.splitTrials));
    logLine(log, "");

    mt19937 rng(cfg.randomSeed + 1000003 * runIndex);

    vector<WaveInstance> waves;
    waves.reserve(raw_by_wave.size());

    double initialTotal = 0.0;
    int totalOrders = 0;

    logLine(log, "Building start solution per wave...");

    for (const auto& wp : raw_by_wave) {
        WaveInstance w;
        w.wave = wp.first;
        w.orders = prepare_orders(wp.second, dist);
        w.routes = build_start_solution(w.orders, dist, cfg, w.wave);
        w.startScore = solution_score(w.routes);
        w.bestScore = w.startScore;
        validate_wave(w, cfg);

        initialTotal += w.startScore;
        totalOrders += (int)w.orders.size();

        stringstream ss;
        ss << fixed << setprecision(5)
           << "Start " << w.wave
           << " | orders=" << w.orders.size()
           << " | routes=" << w.routes.size()
           << " | score=" << w.startScore;
        logLine(log, ss.str());

        waves.push_back(move(w));
    }

    double currentTotal = initialTotal;
    long long globalIter = 0;

    logLine(log, "");
    logLine(log, "Running SA per wave...");

    for (WaveInstance& w : waves) {
        double baseWithoutWave = currentTotal - solution_score(w.routes);
        int routesBefore = (int)w.routes.size();

        WaveSAStats st = sa_wave(w, dist, cfg, rng, conv, globalIter, baseWithoutWave);
        st.routesBefore = routesBefore;
        st.routesAfter = (int)w.routes.size();

        validate_wave(w, cfg);
        currentTotal = baseWithoutWave + w.bestScore;

        double accRate = st.proposed > 0 ? (double)st.accepted / st.proposed : 0.0;
        double improvement = st.startScore - st.bestScore;

        waveStats << w.wave << ","
                  << st.orders << ","
                  << st.routesBefore << ","
                  << st.routesAfter << ","
                  << fixed << setprecision(5) << st.startScore << ","
                  << fixed << setprecision(5) << st.bestScore << ","
                  << fixed << setprecision(5) << improvement << ","
                  << fixed << setprecision(6) << st.runtime << ","
                  << st.iterations << ","
                  << st.proposed << ","
                  << st.accepted << ","
                  << st.improvingAccepted << ","
                  << fixed << setprecision(6) << accRate << "\n";

        stringstream ss;
        ss << fixed << setprecision(5)
           << "SA " << w.wave
           << " | start=" << st.startScore
           << " | best=" << st.bestScore
           << " | improvement=" << improvement
           << " | routes " << st.routesBefore << " -> " << st.routesAfter
           << " | accepted=" << st.accepted << "/" << st.proposed
           << " | time=" << setprecision(3) << st.runtime << "s";
        logLine(log, ss.str());
    }

    conv.close();
    waveStats.close();

    write_submission(waves, submissionFile);

    int finalRoutes = 0;
    int finalOrders = 0;
    double finalScore = 0.0;
    for (const auto& w : waves) {
        finalRoutes += (int)w.routes.size();
        finalOrders += (int)w.orders.size();
        finalScore += solution_score(w.routes);
    }

    auto T1 = chrono::high_resolution_clock::now();
    double runtime = chrono::duration<double>(T1 - T0).count();

    RunResult res;
    res.tag = tag;
    res.submissionFile = submissionFile;
    res.logFile = logFile;
    res.convergenceFile = convergenceFile;
    res.waveStatsFile = waveStatsFile;
    res.initialScore = initialTotal;
    res.finalScore = finalScore;
    res.runtime = runtime;
    res.routes = finalRoutes;
    res.orders = finalOrders;

    logLine(log, "");
    logLine(log, "========================================");
    logLine(log, "RESULTS");
    logLine(log, "========================================");
    {
        stringstream ss;
        ss << fixed << setprecision(5) << initialTotal;
        logLine(log, "INITIAL_SCORE: " + ss.str());
    }
    {
        stringstream ss;
        ss << fixed << setprecision(5) << finalScore;
        logLine(log, "LOCAL_SCORE_SA: " + ss.str());
    }
    {
        stringstream ss;
        ss << fixed << setprecision(5) << (initialTotal - finalScore);
        logLine(log, "IMPROVEMENT: " + ss.str());
    }
    {
        stringstream ss;
        ss << fixed << setprecision(6) << runtime;
        logLine(log, "Runtime_seconds: " + ss.str());
    }
    logLine(log, "Routes: " + to_string(finalRoutes));
    logLine(log, "Orders geschreven: " + to_string(finalOrders));
    logLine(log, "Kaggle submission written: " + submissionFile);
    logLine(log, "Convergence CSV: " + convergenceFile);
    logLine(log, "Wave stats CSV: " + waveStatsFile);
    logLine(log, "Run log file: " + logFile);
    logLine(log, "Summary CSV: " + RUN_SUMMARY_FILE);
    logLine(log, "========================================");
    logLine(log, "SA RUN END");
    logLine(log, "========================================");
    if (log.is_open()) log.close();

    appendRunSummary(RUN_SUMMARY_FILE, timestamp, cfg, res, pickFile, distFile);
    return res;
}

// ============================================================
// Batch configs
// ============================================================

static vector<Config> buildBatchConfigs(const Config& base, int argc, char** argv) {
    vector<Config> configs;
    int runs = stoi(argValue(argc, argv, "--runs", "3"));
    int seedBase = stoi(argValue(argc, argv, "--seed", "1"));

    vector<string> starts = {"greedy_left", "savings"};
    if (!base.inputSubmission.empty()) starts.push_back("input");

    vector<string> coolings = {"geometric", "rational"};
    vector<string> neighbors = {"relocate", "mixed"};

    for (const string& start : starts) {
        for (const string& cooling : coolings) {
            for (const string& neigh : neighbors) {
                for (int r = 0; r < runs; r++) {
                    Config c = base;
                    c.startMethod = start;
                    c.cooling = cooling;
                    c.neighbor = neigh;
                    c.randomSeed = seedBase + r;
                    applyCliOverrides(c, argc, argv);
                    c.startMethod = start;
                    c.cooling = cooling;
                    c.neighbor = neigh;
                    c.randomSeed = seedBase + r;
                    configs.push_back(c);
                }
            }
        }
    }
    return configs;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char** argv) {
    try {
        ios::sync_with_stdio(false);
        cin.tie(nullptr);

        if (argExists(argc, argv, "--help") || argExists(argc, argv, "-h")) {
            printHelp();
            return 0;
        }

        ensureRunDirectory();
        string timestamp = currentTimestamp();

        string pickFile = chooseExistingFile(PICK_DATA_FILE_1, PICK_DATA_FILE_2);
        string distFile = chooseExistingFile(DIST_MATRIX_FILE_1, DIST_MATRIX_FILE_2);

        cout << "Reading distance matrix: " << distFile << "\n";
        DistData dist = load_dist_matrix(distFile);

        cout << "Reading pick data: " << pickFile << "\n";
        auto raw_by_wave = load_orders_by_wave(pickFile, dist);
        cout << "Waves loaded: " << raw_by_wave.size() << "\n";

        string preset = argValue(argc, argv, "--preset", "balanced");
        Config base = makePreset(preset);
        applyCliOverrides(base, argc, argv);

        vector<Config> configs;
        if (argExists(argc, argv, "--batch")) {
            configs = buildBatchConfigs(base, argc, argv);
        } else {
            for (int r = 0; r < base.runs; r++) {
                Config c = base;
                c.randomSeed = base.randomSeed + r;
                configs.push_back(c);
            }
        }

        vector<RunResult> results;
        results.reserve(configs.size());

        for (int i = 0; i < (int)configs.size(); i++) {
            cout << "\n========================================\n";
            cout << "Starting SA run " << (i + 1) << "/" << configs.size() << "\n";
            cout << "preset=" << configs[i].preset
                 << " start=" << configs[i].startMethod
                 << " cooling=" << configs[i].cooling
                 << " neighbor=" << configs[i].neighbor
                 << " seed=" << configs[i].randomSeed << "\n";
            cout << "========================================\n";

            RunResult r = run_one(configs[i], timestamp, i + 1, raw_by_wave, dist, pickFile, distFile);
            results.push_back(r);
        }

        auto bestIt = min_element(results.begin(), results.end(), [](const RunResult& a, const RunResult& b) {
            return a.finalScore < b.finalScore;
        });

        cout << "\n========================================\n";
        cout << "ALL SA RUNS FINISHED\n";
        cout << "========================================\n";
        for (const auto& r : results) {
            cout << fixed << setprecision(5)
                 << r.tag
                 << " | initial=" << r.initialScore
                 << " | final=" << r.finalScore
                 << " | improvement=" << (r.initialScore - r.finalScore)
                 << " | time=" << setprecision(3) << r.runtime << "s"
                 << " | file=" << r.submissionFile << "\n";
        }

        if (bestIt != results.end()) {
            cout << "\nBEST LOCAL SA SCORE:\n";
            cout << fixed << setprecision(5) << bestIt->finalScore << " -> " << bestIt->submissionFile << "\n";
            cout << "Upload deze file op Kaggle.\n";
        }

    } catch (const exception& e) {
        cerr << "Fout: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
