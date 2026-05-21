#include <bits/stdc++.h>
using namespace std;

/*
    GREEDY PLUS - Optioryx Order Batching
    ------------------------------------
    Verbeterde greedy met correcte lokale score:
        START -> picks volgens ASIS_SEQUENCE -> END

    Wat zit erin?
      - Correct Kaggle submission format: ,WAVE_ID,ORDER_ID,LIST_ID
      - Unieke submission per run met timestamp + presetnaam
      - Run-specifiek logbestand in runs/
      - Algemene experiment-CSV run_results_greedy.csv
      - Parameters via command line
      - Batchmodus voor meerdere greedy-configuraties
      - Twee constructieheuristieken:
          1) insert: snake-aware greedy insertion met overlap/savings-score
          2) savings: Clarke-Wright-achtige greedy savings baseline
      - Lokale verbeteringen:
          merge, relocate, swap, merge+split/pair-rebuild

    Compile:
        g++ -O3 -std=c++17 main_greedy_plus.cpp -o greedy_plus

    Voorbeelden:
        ./greedy_plus --preset balanced
        ./greedy_plus --preset quality --max-candidates 300 --local-rounds 3
        ./greedy_plus --preset overlap --w-shared 100 --w-jaccard 900
        ./greedy_plus --batch
*/


// ============================================================
// CONSTANTS
// ============================================================

static const string PICK_DATA_FILE_1 = "data/pick_data.csv";
static const string PICK_DATA_FILE_2 = "pick_data.csv";
static const string DIST_MATRIX_FILE_1 = "data/dist_matrix.csv";
static const string DIST_MATRIX_FILE_2 = "dist_matrix.csv";

static const string OUTPUT_PREFIX = "submission_greedy_plus";
static const string RUN_DIR = "runs";
static const string RUN_SUMMARY_FILE = "run_results_greedy.csv";


// ============================================================
// CONFIG
// ============================================================

struct Config {
    string preset = "balanced";
    string construction = "insert";     // insert | savings
    string seedMode = "hard";           // hard | maxspan | left | right | random | hybrid

    int nmax = 20;
    int randomSeed = 1;

    // Greedy insertion
    int maxCandidates = 180;
    int hardFallbackCandidates = 35;

    // Savings mode
    int savingsWindow = 180;
    double minRouteMergeSaving = 0.0;

    // Local improvement
    int localRounds = 2;
    int routeNeighborWindow = 4;
    int pairRebuildRounds = 1;
    bool useMerge = true;
    bool useRelocate = true;
    bool useSwap = true;
    bool usePairRebuild = true;

    // Scoring weights, lower score is better
    double wDelta = 1.00;
    double wSpan = 0.02;
    double wCenter = 0.010;
    double wShared = 55.0;
    double wJaccard = 600.0;
    double wSaving = 0.12;
    double wHard = 0.006;
    double noise = 0.0;

    // Seed score
    double seedSingleCost = 1.0;
    double seedSpan = 0.20;
    double seedLocs = 0.50;
};


// ============================================================
// DATA STRUCTURES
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

    vector<pair<int, int>> locs; // (ASIS_SEQUENCE, locId), sorted
    vector<int> locIds;          // locId sorted ascending for overlap

    int firstSeq = 0;
    int lastSeq = 0;
    int span = 0;
    double center = 0.0;

    double singleCost = 0.0;
    double hardness = 0.0;
};

struct Route {
    string wave_id;
    vector<int> orderIdx;
    vector<pair<int, int>> locs;
    vector<int> locIds;

    double cost = 0.0;
    double center = 0.0;
};

struct RunResult {
    string preset;
    string submissionFile;
    string logFile;
    double score = 0.0;
    double runtime = 0.0;
    int routes = 0;
    int orders = 0;
};


// ============================================================
// BASIC HELPERS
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
        if (!isalnum((unsigned char)c) && c != '_' && c != '-') {
            c = '_';
        }
    }

    return s;
}

static string make_list_id(const string& wave, int batch_num) {
    string batch_id;

    if (batch_num < 10) {
        batch_id = "L00" + to_string(batch_num);
    } else if (batch_num < 100) {
        batch_id = "L0" + to_string(batch_num);
    } else {
        batch_id = "L" + to_string(batch_num);
    }

    return wave + "-MULTI-" + batch_id;
}


// ============================================================
// CONFIG PRESETS AND CLI
// ============================================================

static Config makePreset(const string& name) {
    Config c;
    c.preset = name;

    if (name == "fast") {
        c.construction = "insert";
        c.seedMode = "hard";
        c.maxCandidates = 100;
        c.hardFallbackCandidates = 20;
        c.localRounds = 1;
        c.routeNeighborWindow = 3;
        c.pairRebuildRounds = 0;
        c.usePairRebuild = false;
        c.wShared = 35.0;
        c.wJaccard = 350.0;
        c.wSaving = 0.08;
    } else if (name == "balanced") {
        c.construction = "insert";
        c.seedMode = "hard";
        c.maxCandidates = 180;
        c.hardFallbackCandidates = 35;
        c.localRounds = 2;
        c.routeNeighborWindow = 4;
        c.pairRebuildRounds = 1;
        c.wSpan = 0.020;
        c.wCenter = 0.010;
        c.wShared = 55.0;
        c.wJaccard = 600.0;
        c.wSaving = 0.12;
        c.wHard = 0.006;
    } else if (name == "overlap") {
        c.construction = "insert";
        c.seedMode = "hard";
        c.maxCandidates = 240;
        c.hardFallbackCandidates = 45;
        c.localRounds = 2;
        c.routeNeighborWindow = 5;
        c.pairRebuildRounds = 1;
        c.wSpan = 0.010;
        c.wCenter = 0.006;
        c.wShared = 95.0;
        c.wJaccard = 950.0;
        c.wSaving = 0.10;
        c.wHard = 0.004;
    } else if (name == "span") {
        c.construction = "insert";
        c.seedMode = "maxspan";
        c.maxCandidates = 220;
        c.hardFallbackCandidates = 40;
        c.localRounds = 2;
        c.routeNeighborWindow = 5;
        c.pairRebuildRounds = 1;
        c.wSpan = 0.055;
        c.wCenter = 0.012;
        c.wShared = 45.0;
        c.wJaccard = 450.0;
        c.wSaving = 0.10;
    } else if (name == "quality") {
        c.construction = "insert";
        c.seedMode = "hybrid";
        c.maxCandidates = 320;
        c.hardFallbackCandidates = 60;
        c.localRounds = 3;
        c.routeNeighborWindow = 6;
        c.pairRebuildRounds = 2;
        c.wSpan = 0.018;
        c.wCenter = 0.008;
        c.wShared = 75.0;
        c.wJaccard = 800.0;
        c.wSaving = 0.16;
        c.wHard = 0.006;
    } else if (name == "savings") {
        c.construction = "savings";
        c.seedMode = "hard";
        c.savingsWindow = 220;
        c.localRounds = 2;
        c.routeNeighborWindow = 5;
        c.pairRebuildRounds = 1;
        c.wShared = 70.0;
        c.wJaccard = 700.0;
        c.wCenter = 0.006;
        c.minRouteMergeSaving = 0.0;
    } else {
        c = makePreset("balanced");
        c.preset = name;
    }

    return c;
}

static bool argExists(int argc, char** argv, const string& key) {
    for (int i = 1; i < argc; i++) {
        if (string(argv[i]) == key) return true;
    }

    return false;
}

static string argValue(int argc, char** argv, const string& key, const string& def) {
    for (int i = 1; i + 1 < argc; i++) {
        if (string(argv[i]) == key) return string(argv[i + 1]);
    }

    return def;
}

static void applyCliOverrides(Config& c, int argc, char** argv) {
    c.construction = argValue(argc, argv, "--construction", c.construction);
    c.seedMode = argValue(argc, argv, "--seed-mode", c.seedMode);

    c.nmax = stoi(argValue(argc, argv, "--nmax", to_string(c.nmax)));
    c.randomSeed = stoi(argValue(argc, argv, "--seed", to_string(c.randomSeed)));
    c.maxCandidates = stoi(argValue(argc, argv, "--max-candidates", to_string(c.maxCandidates)));
    c.hardFallbackCandidates = stoi(argValue(argc, argv, "--hard-candidates", to_string(c.hardFallbackCandidates)));
    c.savingsWindow = stoi(argValue(argc, argv, "--savings-window", to_string(c.savingsWindow)));
    c.localRounds = stoi(argValue(argc, argv, "--local-rounds", to_string(c.localRounds)));
    c.routeNeighborWindow = stoi(argValue(argc, argv, "--neighbor-window", to_string(c.routeNeighborWindow)));
    c.pairRebuildRounds = stoi(argValue(argc, argv, "--pair-rebuild-rounds", to_string(c.pairRebuildRounds)));

    c.wDelta = stod(argValue(argc, argv, "--w-delta", to_string(c.wDelta)));
    c.wSpan = stod(argValue(argc, argv, "--w-span", to_string(c.wSpan)));
    c.wCenter = stod(argValue(argc, argv, "--w-center", to_string(c.wCenter)));
    c.wShared = stod(argValue(argc, argv, "--w-shared", to_string(c.wShared)));
    c.wJaccard = stod(argValue(argc, argv, "--w-jaccard", to_string(c.wJaccard)));
    c.wSaving = stod(argValue(argc, argv, "--w-saving", to_string(c.wSaving)));
    c.wHard = stod(argValue(argc, argv, "--w-hard", to_string(c.wHard)));
    c.noise = stod(argValue(argc, argv, "--noise", to_string(c.noise)));
    c.minRouteMergeSaving = stod(argValue(argc, argv, "--min-merge-saving", to_string(c.minRouteMergeSaving)));

    if (argExists(argc, argv, "--no-merge")) c.useMerge = false;
    if (argExists(argc, argv, "--no-relocate")) c.useRelocate = false;
    if (argExists(argc, argv, "--no-swap")) c.useSwap = false;
    if (argExists(argc, argv, "--no-pair-rebuild")) c.usePairRebuild = false;
}

static void printHelp() {
    cout << "Gebruik:\n";
    cout << "  ./greedy_plus --preset balanced\n";
    cout << "  ./greedy_plus --preset quality --max-candidates 300 --local-rounds 3\n";
    cout << "  ./greedy_plus --preset overlap --w-shared 100 --w-jaccard 900\n";
    cout << "  ./greedy_plus --preset savings\n";
    cout << "  ./greedy_plus --batch\n\n";
    cout << "Presets: fast, balanced, overlap, span, quality, savings\n";
    cout << "Belangrijkste parameters:\n";
    cout << "  --construction insert|savings\n";
    cout << "  --seed-mode hard|maxspan|left|right|random|hybrid\n";
    cout << "  --max-candidates N\n";
    cout << "  --local-rounds N\n";
    cout << "  --neighbor-window N\n";
    cout << "  --pair-rebuild-rounds N\n";
    cout << "  --w-shared X --w-jaccard X --w-saving X --w-span X --w-center X\n";
}


// ============================================================
// LOADING DATA
// ============================================================

static DistData load_dist_matrix(const string& filename) {
    ifstream file(filename);

    if (!file.is_open()) {
        throw runtime_error("Kon dist_matrix.csv niet openen: " + filename);
    }

    string line;

    if (!getline(file, line)) {
        throw runtime_error("dist_matrix.csv is leeg.");
    }

    DistData dist;
    vector<string> header = split_csv_line(line);
    vector<int> colIds;

    for (size_t i = 1; i < header.size(); i++) {
        colIds.push_back(dist.getId(header[i]));
    }

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        vector<string> row = split_csv_line(line);

        if (row.size() < 2) continue;

        int rowId = dist.getId(row[0]);

        for (size_t j = 1; j < row.size() && j <= colIds.size(); j++) {
            if (!row[j].empty()) {
                int colId = colIds[j - 1];
                dist.d[rowId][colId] = stod(row[j]);
            }
        }
    }

    if (!dist.id.count("START")) {
        throw runtime_error("dist_matrix bevat geen START.");
    }

    if (!dist.id.count("END")) {
        throw runtime_error("dist_matrix bevat geen END.");
    }

    dist.startId = dist.id.at("START");
    dist.endId = dist.id.at("END");

    return dist;
}

static map<string, vector<OrderData>> load_orders_by_wave(const string& filename, DistData& dist) {
    ifstream file(filename);

    if (!file.is_open()) {
        throw runtime_error("Kon pick_data.csv niet openen: " + filename);
    }

    string line;

    if (!getline(file, line)) {
        throw runtime_error("pick_data.csv is leeg.");
    }

    // Dataset: WAVE_ID, ORDER_ID, LOCATION_ID, ..., ASIS_SEQUENCE op kolom 4.
    map<string, map<string, OrderData>> temp;

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        vector<string> row = split_csv_line(line);

        if (row.size() < 5) continue;

        string wave_id = row[0];
        string order_id = row[1];
        string location_id = row[2];

        if (wave_id.empty() || order_id.empty() || location_id.empty()) {
            continue;
        }

        int asis_seq = stoi(row[4]);
        int locId = dist.getId(location_id);

        OrderData& order = temp[wave_id][order_id];
        order.wave_id = wave_id;
        order.order_id = order_id;

        auto it = order.loc_to_seq.find(locId);

        if (it == order.loc_to_seq.end()) {
            order.loc_to_seq[locId] = asis_seq;
        } else {
            it->second = min(it->second, asis_seq);
        }
    }

    map<string, vector<OrderData>> orders_by_wave;

    for (auto& wp : temp) {
        for (auto& op : wp.second) {
            orders_by_wave[wp.first].push_back(op.second);
        }
    }

    return orders_by_wave;
}


// ============================================================
// COST AND LOCATION HELPERS
// ============================================================

static vector<int> locIdsFromLocs(const vector<pair<int, int>>& locs) {
    vector<int> ids;
    ids.reserve(locs.size());

    for (auto& x : locs) {
        ids.push_back(x.second);
    }

    sort(ids.begin(), ids.end());
    ids.erase(unique(ids.begin(), ids.end()), ids.end());

    return ids;
}

static double route_cost_locs(const vector<pair<int, int>>& locs, const DistData& dist) {
    if (locs.empty()) return 0.0;

    double cost = dist.dist(dist.startId, locs.front().second);

    for (size_t i = 1; i < locs.size(); i++) {
        cost += dist.dist(locs[i - 1].second, locs[i].second);
    }

    cost += dist.dist(locs.back().second, dist.endId);

    return cost;
}

static vector<pair<int, int>> make_sorted_locs(const OrderData& o) {
    vector<pair<int, int>> v;
    v.reserve(o.loc_to_seq.size());

    for (auto& p : o.loc_to_seq) {
        v.push_back({p.second, p.first});
    }

    sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });

    vector<pair<int, int>> uniqueLocs;

    for (auto& x : v) {
        if (uniqueLocs.empty() || uniqueLocs.back().second != x.second) {
            uniqueLocs.push_back(x);
        }
    }

    return uniqueLocs;
}

static vector<pair<int, int>> merge_locs(
    const vector<pair<int, int>>& a,
    const vector<pair<int, int>>& b
) {
    vector<pair<int, int>> r;
    r.reserve(a.size() + b.size());

    size_t i = 0;
    size_t j = 0;

    auto push_unique = [&](const pair<int, int>& x) {
        if (r.empty() || r.back().second != x.second) {
            r.push_back(x);
        }
    };

    while (i < a.size() && j < b.size()) {
        if (a[i].second == b[j].second) {
            push_unique(a[i]);
            i++;
            j++;
        } else if (
            a[i].first < b[j].first ||
            (a[i].first == b[j].first && a[i].second < b[j].second)
        ) {
            push_unique(a[i++]);
        } else {
            push_unique(b[j++]);
        }
    }

    while (i < a.size()) {
        push_unique(a[i++]);
    }

    while (j < b.size()) {
        push_unique(b[j++]);
    }

    return r;
}

static int intersectionCountSorted(const vector<int>& a, const vector<int>& b) {
    int i = 0;
    int j = 0;
    int cnt = 0;

    while (i < (int)a.size() && j < (int)b.size()) {
        if (a[i] == b[j]) {
            cnt++;
            i++;
            j++;
        } else if (a[i] < b[j]) {
            i++;
        } else {
            j++;
        }
    }

    return cnt;
}

static double jaccardSorted(const vector<int>& a, const vector<int>& b) {
    if (a.empty() && b.empty()) return 0.0;

    int inter = intersectionCountSorted(a, b);
    int uni = (int)a.size() + (int)b.size() - inter;

    if (uni <= 0) return 0.0;

    return (double)inter / (double)uni;
}

static double route_cost_from_orders(
    const vector<int>& orderIdx,
    const vector<OrderInfo>& orders,
    const DistData& dist
) {
    vector<pair<int, int>> merged;

    for (int idx : orderIdx) {
        merged = merge_locs(merged, orders[idx].locs);
    }

    return route_cost_locs(merged, dist);
}

static void recompute_route(
    Route& r,
    const vector<OrderInfo>& orders,
    const DistData& dist
) {
    vector<pair<int, int>> merged;

    for (int idx : r.orderIdx) {
        merged = merge_locs(merged, orders[idx].locs);
    }

    r.locs = move(merged);
    r.locIds = locIdsFromLocs(r.locs);
    r.cost = route_cost_locs(r.locs, dist);

    if (r.locs.empty()) {
        r.center = 0.0;
    } else {
        r.center = 0.5 * (r.locs.front().first + r.locs.back().first);
    }
}


// ============================================================
// ORDER PREPARATION
// ============================================================

static vector<OrderInfo> prepare_orders(
    const vector<OrderData>& raw,
    const DistData& dist,
    const Config& cfg
) {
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

        info.hardness = cfg.seedSingleCost * info.singleCost
                      + cfg.seedSpan * info.span
                      + cfg.seedLocs * (double)info.locs.size();

        orders.push_back(move(info));
    }

    return orders;
}


// ============================================================
// GREEDY INSERTION CONSTRUCTION
// ============================================================

static double insertion_score(
    const Route& r,
    const OrderInfo& o,
    const vector<pair<int, int>>& merged,
    double newCost,
    const Config& cfg,
    mt19937& rng
) {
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

    double score = cfg.wDelta * delta
                 + cfg.wSpan * spanInc
                 + cfg.wCenter * centerDist
                 - cfg.wShared * shared
                 - cfg.wJaccard * jac
                 - cfg.wSaving * saving
                 - cfg.wHard * o.hardness;

    if (cfg.noise > 0.0) {
        uniform_real_distribution<double> U(-cfg.noise, cfg.noise);
        score += U(rng);
    }

    return score;
}

static int choose_seed(
    const vector<OrderInfo>& orders,
    const vector<char>& alive,
    const Config& cfg,
    int routeCounter,
    mt19937& rng
) {
    int n = (int)orders.size();

    if (cfg.seedMode == "random") {
        vector<int> aliveIdx;

        for (int i = 0; i < n; i++) {
            if (alive[i]) aliveIdx.push_back(i);
        }

        uniform_int_distribution<int> U(0, (int)aliveIdx.size() - 1);
        return aliveIdx[U(rng)];
    }

    string mode = cfg.seedMode;

    if (mode == "hybrid") {
        int m = routeCounter % 4;

        if (m == 0) mode = "hard";
        else if (m == 1) mode = "maxspan";
        else if (m == 2) mode = "left";
        else mode = "right";
    }

    int best = -1;
    double bestScore = -1e100;

    for (int i = 0; i < n; i++) {
        if (!alive[i]) continue;

        double sc;

        if (mode == "left") {
            sc = -orders[i].center;
        } else if (mode == "right") {
            sc = orders[i].center;
        } else if (mode == "maxspan") {
            sc = orders[i].span + 0.05 * orders[i].singleCost;
        } else {
            sc = orders[i].hardness;
        }

        if (sc > bestScore) {
            bestScore = sc;
            best = i;
        }
    }

    return best;
}

static vector<int> candidate_orders_insert(
    const vector<OrderInfo>& orders,
    const vector<char>& alive,
    const vector<int>& byHard,
    double routeCenter,
    const Config& cfg
) {
    vector<pair<double, int>> scored;
    scored.reserve(orders.size());

    for (int i = 0; i < (int)orders.size(); i++) {
        if (!alive[i]) continue;

        scored.push_back({fabs(orders[i].center - routeCenter), i});
    }

    if ((int)scored.size() > cfg.maxCandidates) {
        nth_element(scored.begin(), scored.begin() + cfg.maxCandidates, scored.end());
        scored.resize(cfg.maxCandidates);
    }

    vector<int> cand;
    cand.reserve(scored.size() + cfg.hardFallbackCandidates);

    for (auto& p : scored) {
        cand.push_back(p.second);
    }

    int addedHard = 0;

    for (int idx : byHard) {
        if (addedHard >= cfg.hardFallbackCandidates) break;

        if (alive[idx]) {
            cand.push_back(idx);
            addedHard++;
        }
    }

    sort(cand.begin(), cand.end());
    cand.erase(unique(cand.begin(), cand.end()), cand.end());

    return cand;
}

static vector<Route> greedy_insert_wave(
    const vector<OrderInfo>& orders,
    const DistData& dist,
    const Config& cfg,
    mt19937& rng
) {
    int n = (int)orders.size();

    vector<char> alive(n, 1);
    int remaining = n;

    vector<int> byHard(n);
    iota(byHard.begin(), byHard.end(), 0);

    sort(byHard.begin(), byHard.end(), [&](int a, int b) {
        return orders[a].hardness > orders[b].hardness;
    });

    vector<Route> routes;
    routes.reserve((n + cfg.nmax - 1) / cfg.nmax);

    int routeCounter = 0;

    while (remaining > 0) {
        int seed = choose_seed(orders, alive, cfg, routeCounter, rng);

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
            vector<int> cand = candidate_orders_insert(
                orders,
                alive,
                byHard,
                r.center,
                cfg
            );

            int best = -1;
            double bestScore = numeric_limits<double>::infinity();
            double bestCost = 0.0;

            vector<pair<int, int>> bestLocs;

            for (int idx : cand) {
                vector<pair<int, int>> merged = merge_locs(r.locs, orders[idx].locs);
                double newCost = route_cost_locs(merged, dist);

                double sc = insertion_score(
                    r,
                    orders[idx],
                    merged,
                    newCost,
                    cfg,
                    rng
                );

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

            if (r.locs.empty()) {
                r.center = 0.0;
            } else {
                r.center = 0.5 * (r.locs.front().first + r.locs.back().first);
            }

            alive[best] = 0;
            remaining--;
        }

        routes.push_back(move(r));
        routeCounter++;
    }

    return routes;
}


// ============================================================
// SAVINGS CONSTRUCTION
// ============================================================

struct SavingPair {
    double score;
    int a;
    int b;

    bool operator<(const SavingPair& other) const {
        return score > other.score;
    }
};

static vector<Route> greedy_savings_wave(
    const vector<OrderInfo>& orders,
    const DistData& dist,
    const Config& cfg
) {
    int n = (int)orders.size();

    vector<int> byCenter(n);
    iota(byCenter.begin(), byCenter.end(), 0);

    sort(byCenter.begin(), byCenter.end(), [&](int a, int b) {
        return orders[a].center < orders[b].center;
    });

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

            double score = saving
                         + cfg.wShared * shared
                         + cfg.wJaccard * jac
                         - cfg.wCenter * centerDist;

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

        if ((int)routes[ra].orderIdx.size() + (int)routes[rb].orderIdx.size() > cfg.nmax) {
            continue;
        }

        vector<int> combined = routes[ra].orderIdx;
        combined.insert(combined.end(), routes[rb].orderIdx.begin(), routes[rb].orderIdx.end());

        double oldCost = routes[ra].cost + routes[rb].cost;
        double newCost = route_cost_from_orders(combined, orders, dist);
        double gain = oldCost - newCost;

        if (gain + 1e-9 >= cfg.minRouteMergeSaving) {
            routes[ra].orderIdx = move(combined);
            recompute_route(routes[ra], orders, dist);

            for (int oi : routes[ra].orderIdx) {
                orderRoute[oi] = ra;
            }

            routes[rb].orderIdx.clear();
            routes[rb].locs.clear();
            routes[rb].locIds.clear();
            routes[rb].cost = 0.0;
        }
    }

    vector<Route> clean;

    for (auto& r : routes) {
        if (!r.orderIdx.empty()) {
            clean.push_back(move(r));
        }
    }

    return clean;
}


// ============================================================
// LOCAL IMPROVEMENT
// ============================================================

static bool try_merge_pair(
    Route& A,
    Route& B,
    const vector<OrderInfo>& orders,
    const DistData& dist,
    const Config& cfg
) {
    if (A.orderIdx.empty() || B.orderIdx.empty()) return false;

    if ((int)A.orderIdx.size() + (int)B.orderIdx.size() > cfg.nmax) {
        return false;
    }

    vector<int> combined = A.orderIdx;
    combined.insert(combined.end(), B.orderIdx.begin(), B.orderIdx.end());

    double oldCost = A.cost + B.cost;
    double newCost = route_cost_from_orders(combined, orders, dist);

    if (oldCost - newCost > 1e-9) {
        A.orderIdx = move(combined);
        recompute_route(A, orders, dist);

        B.orderIdx.clear();
        B.locs.clear();
        B.locIds.clear();
        B.cost = 0.0;

        return true;
    }

    return false;
}

static bool try_best_relocate_pair(
    Route& A,
    Route& B,
    const vector<OrderInfo>& orders,
    const DistData& dist,
    const Config& cfg
) {
    double base = A.cost + B.cost;

    double bestGain = 1e-9;
    int direction = 0;
    int bestPos = -1;

    auto testMove = [&](const Route& From, const Route& To, int dir) {
        if (From.orderIdx.size() <= 1) return;
        if ((int)To.orderIdx.size() >= cfg.nmax) return;

        for (int i = 0; i < (int)From.orderIdx.size(); i++) {
            vector<int> f = From.orderIdx;
            vector<int> t = To.orderIdx;

            int oi = f[i];

            f.erase(f.begin() + i);
            t.push_back(oi);

            double nc = route_cost_from_orders(f, orders, dist)
                      + route_cost_from_orders(t, orders, dist);

            double gain = base - nc;

            if (gain > bestGain) {
                bestGain = gain;
                direction = dir;
                bestPos = i;
            }
        }
    };

    testMove(A, B, 1);
    testMove(B, A, 2);

    if (direction == 1) {
        int oi = A.orderIdx[bestPos];

        A.orderIdx.erase(A.orderIdx.begin() + bestPos);
        B.orderIdx.push_back(oi);

        recompute_route(A, orders, dist);
        recompute_route(B, orders, dist);

        return true;
    }

    if (direction == 2) {
        int oi = B.orderIdx[bestPos];

        B.orderIdx.erase(B.orderIdx.begin() + bestPos);
        A.orderIdx.push_back(oi);

        recompute_route(A, orders, dist);
        recompute_route(B, orders, dist);

        return true;
    }

    return false;
}

static bool try_best_swap_pair(
    Route& A,
    Route& B,
    const vector<OrderInfo>& orders,
    const DistData& dist
) {
    if (A.orderIdx.empty() || B.orderIdx.empty()) return false;

    double base = A.cost + B.cost;

    double bestGain = 1e-9;
    int bestI = -1;
    int bestJ = -1;

    for (int i = 0; i < (int)A.orderIdx.size(); i++) {
        for (int j = 0; j < (int)B.orderIdx.size(); j++) {
            vector<int> ao = A.orderIdx;
            vector<int> bo = B.orderIdx;

            swap(ao[i], bo[j]);

            double nc = route_cost_from_orders(ao, orders, dist)
                      + route_cost_from_orders(bo, orders, dist);

            double gain = base - nc;

            if (gain > bestGain) {
                bestGain = gain;
                bestI = i;
                bestJ = j;
            }
        }
    }

    if (bestI >= 0) {
        swap(A.orderIdx[bestI], B.orderIdx[bestJ]);

        recompute_route(A, orders, dist);
        recompute_route(B, orders, dist);

        return true;
    }

    return false;
}

static vector<int> build_subset_route(
    const vector<int>& subset,
    int seedOrder,
    int targetSize,
    const vector<OrderInfo>& orders,
    const DistData& dist,
    const Config& cfg,
    mt19937& rng
) {
    vector<char> used(subset.size(), 0);

    int seedPos = -1;

    for (int i = 0; i < (int)subset.size(); i++) {
        if (subset[i] == seedOrder) seedPos = i;
    }

    if (seedPos < 0) seedPos = 0;

    vector<int> routeOrders;
    routeOrders.reserve(targetSize);

    routeOrders.push_back(subset[seedPos]);
    used[seedPos] = 1;

    Route temp;
    temp.wave_id = orders[subset[seedPos]].wave_id;
    temp.orderIdx = routeOrders;
    temp.locs = orders[subset[seedPos]].locs;
    temp.locIds = orders[subset[seedPos]].locIds;
    temp.cost = orders[subset[seedPos]].singleCost;
    temp.center = orders[subset[seedPos]].center;

    while ((int)routeOrders.size() < targetSize) {
        int bestPos = -1;
        double bestScore = numeric_limits<double>::infinity();
        double bestCost = 0.0;

        vector<pair<int, int>> bestLocs;

        for (int p = 0; p < (int)subset.size(); p++) {
            if (used[p]) continue;

            int idx = subset[p];

            vector<pair<int, int>> merged = merge_locs(temp.locs, orders[idx].locs);
            double nc = route_cost_locs(merged, dist);

            double sc = insertion_score(
                temp,
                orders[idx],
                merged,
                nc,
                cfg,
                rng
            );

            if (sc < bestScore) {
                bestScore = sc;
                bestPos = p;
                bestCost = nc;
                bestLocs = move(merged);
            }
        }

        if (bestPos < 0) break;

        used[bestPos] = 1;

        int idx = subset[bestPos];

        routeOrders.push_back(idx);

        temp.orderIdx = routeOrders;
        temp.locs = move(bestLocs);
        temp.locIds = locIdsFromLocs(temp.locs);
        temp.cost = bestCost;

        if (temp.locs.empty()) {
            temp.center = 0.0;
        } else {
            temp.center = 0.5 * (temp.locs.front().first + temp.locs.back().first);
        }
    }

    return routeOrders;
}

static bool try_pair_rebuild(
    Route& A,
    Route& B,
    const vector<OrderInfo>& orders,
    const DistData& dist,
    const Config& cfg,
    mt19937& rng
) {
    if (A.orderIdx.empty() || B.orderIdx.empty()) return false;

    vector<int> combined = A.orderIdx;
    combined.insert(combined.end(), B.orderIdx.begin(), B.orderIdx.end());

    int m = (int)combined.size();

    if (m <= 1 || m > 2 * cfg.nmax) return false;

    double base = A.cost + B.cost;

    if (m <= cfg.nmax) {
        double nc = route_cost_from_orders(combined, orders, dist);

        if (base - nc > 1e-9) {
            A.orderIdx = move(combined);
            recompute_route(A, orders, dist);

            B.orderIdx.clear();
            B.locs.clear();
            B.locIds.clear();
            B.cost = 0.0;

            return true;
        }

        return false;
    }

    vector<int> seeds = combined;

    sort(seeds.begin(), seeds.end(), [&](int a, int b) {
        return orders[a].hardness > orders[b].hardness;
    });

    if ((int)seeds.size() > 8) {
        seeds.resize(8);
    }

    auto minCenterIt = min_element(combined.begin(), combined.end(), [&](int a, int b) {
        return orders[a].center < orders[b].center;
    });

    auto maxCenterIt = max_element(combined.begin(), combined.end(), [&](int a, int b) {
        return orders[a].center < orders[b].center;
    });

    seeds.push_back(*minCenterIt);
    seeds.push_back(*maxCenterIt);

    sort(seeds.begin(), seeds.end());
    seeds.erase(unique(seeds.begin(), seeds.end()), seeds.end());

    vector<int> targetSizes;

    int minSize = max(1, m - cfg.nmax);
    int maxSize = min(cfg.nmax, m - 1);

    targetSizes.push_back((int)A.orderIdx.size());
    targetSizes.push_back(cfg.nmax);
    targetSizes.push_back(m / 2);
    targetSizes.push_back((m + 1) / 2);
    targetSizes.push_back(minSize);
    targetSizes.push_back(maxSize);

    sort(targetSizes.begin(), targetSizes.end());
    targetSizes.erase(unique(targetSizes.begin(), targetSizes.end()), targetSizes.end());

    double bestCost = base;

    vector<int> bestA;
    vector<int> bestB;

    for (int target : targetSizes) {
        if (target < minSize || target > maxSize) continue;

        for (int seed : seeds) {
            vector<int> aOrders = build_subset_route(
                combined,
                seed,
                target,
                orders,
                dist,
                cfg,
                rng
            );

            unordered_set<int> inA(aOrders.begin(), aOrders.end());

            vector<int> bOrders;

            for (int x : combined) {
                if (!inA.count(x)) {
                    bOrders.push_back(x);
                }
            }

            if (aOrders.empty() || bOrders.empty()) continue;
            if ((int)aOrders.size() > cfg.nmax || (int)bOrders.size() > cfg.nmax) continue;

            double nc = route_cost_from_orders(aOrders, orders, dist)
                      + route_cost_from_orders(bOrders, orders, dist);

            if (nc + 1e-9 < bestCost) {
                bestCost = nc;
                bestA = move(aOrders);
                bestB = move(bOrders);
            }
        }
    }

    if (!bestA.empty() && base - bestCost > 1e-9) {
        A.orderIdx = move(bestA);
        B.orderIdx = move(bestB);

        recompute_route(A, orders, dist);
        recompute_route(B, orders, dist);

        return true;
    }

    return false;
}

static void clean_empty_routes(vector<Route>& routes) {
    vector<Route> clean;
    clean.reserve(routes.size());

    for (auto& r : routes) {
        if (!r.orderIdx.empty()) {
            clean.push_back(move(r));
        }
    }

    routes.swap(clean);
}

static void local_improve_wave(
    vector<Route>& routes,
    const vector<OrderInfo>& orders,
    const DistData& dist,
    const Config& cfg,
    mt19937& rng,
    ofstream& log
) {
    if (cfg.localRounds <= 0) return;

    for (int round = 0; round < cfg.localRounds; round++) {
        bool any = false;

        sort(routes.begin(), routes.end(), [](const Route& a, const Route& b) {
            if (a.wave_id != b.wave_id) return a.wave_id < b.wave_id;
            return a.center < b.center;
        });

        int pairRebuildUsed = 0;

        for (int i = 0; i < (int)routes.size(); i++) {
            if (routes[i].orderIdx.empty()) continue;

            for (int d = 1; d <= cfg.routeNeighborWindow; d++) {
                int j = i + d;

                if (j >= (int)routes.size()) break;
                if (routes[j].orderIdx.empty()) continue;
                if (routes[i].wave_id != routes[j].wave_id) break;

                bool improved = false;

                if (cfg.useMerge) {
                    if (try_merge_pair(routes[i], routes[j], orders, dist, cfg)) {
                        improved = true;
                    }
                }

                if (
                    !improved &&
                    cfg.usePairRebuild &&
                    pairRebuildUsed < cfg.pairRebuildRounds * max(1, (int)routes.size())
                ) {
                    if (try_pair_rebuild(routes[i], routes[j], orders, dist, cfg, rng)) {
                        improved = true;
                        pairRebuildUsed++;
                    }
                }

                if (!improved && cfg.useRelocate) {
                    if (try_best_relocate_pair(routes[i], routes[j], orders, dist, cfg)) {
                        improved = true;
                    }
                }

                if (!improved && cfg.useSwap) {
                    if (try_best_swap_pair(routes[i], routes[j], orders, dist)) {
                        improved = true;
                    }
                }

                if (improved) {
                    any = true;
                }
            }
        }

        clean_empty_routes(routes);

        string msg = "  Local improvement round " + to_string(round + 1) + " done";

        if (!any) {
            msg += " (no improvement)";
        }

        logLine(log, msg);

        if (!any) break;
    }
}


// ============================================================
// VALIDATION AND OUTPUT
// ============================================================

static void validate_wave_routes(
    const string& wave,
    const vector<OrderInfo>& orders,
    const vector<Route>& routes,
    const Config& cfg
) {
    vector<int> seen(orders.size(), 0);

    for (const Route& r : routes) {
        if (r.wave_id != wave) {
            throw runtime_error("Route met verkeerde wave gevonden.");
        }

        if ((int)r.orderIdx.size() > cfg.nmax) {
            throw runtime_error("NMAX overtreden in wave " + wave);
        }

        for (int idx : r.orderIdx) {
            if (idx < 0 || idx >= (int)orders.size()) {
                throw runtime_error("Ongeldige order index.");
            }

            seen[idx]++;
        }
    }

    for (int i = 0; i < (int)orders.size(); i++) {
        if (seen[i] == 0) {
            throw runtime_error("Order ontbreekt in wave " + wave + ": " + orders[i].order_id);
        }

        if (seen[i] > 1) {
            throw runtime_error("Order dubbel toegewezen in wave " + wave + ": " + orders[i].order_id);
        }
    }
}

static void appendRunSummary(
    const string& summaryFile,
    const string& timestamp,
    const Config& cfg,
    const RunResult& res,
    const string& pickFile,
    const string& distFile
) {
    bool exists = fileExists(summaryFile);

    ofstream out(summaryFile, ios::app);

    if (!out.is_open()) {
        cerr << "ERROR: kon summary CSV niet openen: " << summaryFile << "\n";
        return;
    }

    if (!exists) {
        out << "timestamp,preset,construction,seed_mode,score,runtime_seconds,routes,orders,"
            << "nmax,max_candidates,hard_candidates,savings_window,local_rounds,neighbor_window,pair_rebuild_rounds,"
            << "w_delta,w_span,w_center,w_shared,w_jaccard,w_saving,w_hard,noise,"
            << "pick_file,dist_file,submission_file,log_file\n";
    }

    out << timestamp << ","
        << cfg.preset << ","
        << cfg.construction << ","
        << cfg.seedMode << ","
        << fixed << setprecision(5) << res.score << ","
        << fixed << setprecision(6) << res.runtime << ","
        << res.routes << ","
        << res.orders << ","
        << cfg.nmax << ","
        << cfg.maxCandidates << ","
        << cfg.hardFallbackCandidates << ","
        << cfg.savingsWindow << ","
        << cfg.localRounds << ","
        << cfg.routeNeighborWindow << ","
        << cfg.pairRebuildRounds << ","
        << cfg.wDelta << ","
        << cfg.wSpan << ","
        << cfg.wCenter << ","
        << cfg.wShared << ","
        << cfg.wJaccard << ","
        << cfg.wSaving << ","
        << cfg.wHard << ","
        << cfg.noise << ","
        << pickFile << ","
        << distFile << ","
        << res.submissionFile << ","
        << res.logFile << "\n";
}


// ============================================================
// RUN ONE CONFIG
// ============================================================

static RunResult runOneConfig(
    const Config& cfg,
    const string& timestamp,
    int runIndex,
    map<string, vector<OrderData>>& orders_by_wave_raw,
    const DistData& dist,
    const string& pickFile,
    const string& distFile
) {
    auto t0 = chrono::high_resolution_clock::now();

    string tag = safeName(
        cfg.preset + "_" +
        cfg.construction + "_" +
        cfg.seedMode + "_" +
        to_string(runIndex)
    );

    string submissionFile = OUTPUT_PREFIX + "_" + timestamp + "_" + tag + ".csv";
    string logFile = RUN_DIR + "/greedy_plus_" + timestamp + "_" + tag + ".log";

    ofstream log(logFile);

    logLine(log, "========================================");
    logLine(log, "RUN START");
    logLine(log, "========================================");
    logLine(log, "Timestamp: " + timestamp);
    logLine(log, "Preset: " + cfg.preset);
    logLine(log, "Construction: " + cfg.construction);
    logLine(log, "Seed mode: " + cfg.seedMode);
    logLine(log, "Pick data file: " + pickFile);
    logLine(log, "Distance matrix file: " + distFile);
    logLine(log, "Submission file: " + submissionFile);
    logLine(log, "");

    logLine(log, "Parameters:");
    logLine(log, "  nmax = " + to_string(cfg.nmax));
    logLine(log, "  maxCandidates = " + to_string(cfg.maxCandidates));
    logLine(log, "  hardFallbackCandidates = " + to_string(cfg.hardFallbackCandidates));
    logLine(log, "  savingsWindow = " + to_string(cfg.savingsWindow));
    logLine(log, "  localRounds = " + to_string(cfg.localRounds));
    logLine(log, "  routeNeighborWindow = " + to_string(cfg.routeNeighborWindow));
    logLine(log, "  pairRebuildRounds = " + to_string(cfg.pairRebuildRounds));
    logLine(log, "  wDelta = " + to_string(cfg.wDelta));
    logLine(log, "  wSpan = " + to_string(cfg.wSpan));
    logLine(log, "  wCenter = " + to_string(cfg.wCenter));
    logLine(log, "  wShared = " + to_string(cfg.wShared));
    logLine(log, "  wJaccard = " + to_string(cfg.wJaccard));
    logLine(log, "  wSaving = " + to_string(cfg.wSaving));
    logLine(log, "  wHard = " + to_string(cfg.wHard));
    logLine(log, "");

    ofstream out(submissionFile);

    if (!out.is_open()) {
        throw runtime_error("Kon submission file niet aanmaken: " + submissionFile);
    }

    out << ",WAVE_ID,ORDER_ID,LIST_ID\n";

    mt19937 rng(cfg.randomSeed + 10007 * runIndex);

    int global_idx = 0;
    int total_orders = 0;
    int total_routes = 0;

    double total_score = 0.0;

    for (auto& wp : orders_by_wave_raw) {
        const string& wave = wp.first;

        auto wave_t0 = chrono::high_resolution_clock::now();

        vector<OrderInfo> orders = prepare_orders(wp.second, dist, cfg);
        vector<Route> routes;

        if (cfg.construction == "savings") {
            routes = greedy_savings_wave(orders, dist, cfg);
        } else {
            routes = greedy_insert_wave(orders, dist, cfg, rng);
        }

        local_improve_wave(routes, orders, dist, cfg, rng, log);

        validate_wave_routes(wave, orders, routes, cfg);

        int batch_num = 0;
        double wave_score = 0.0;

        for (const Route& r : routes) {
            string list_id = make_list_id(wave, batch_num++);

            wave_score += r.cost;
            total_score += r.cost;
            total_routes++;

            for (int idx : r.orderIdx) {
                out << global_idx++ << ","
                    << wave << ","
                    << orders[idx].order_id << ","
                    << list_id << "\n";

                total_orders++;
            }
        }

        auto wave_t1 = chrono::high_resolution_clock::now();
        double wave_runtime = chrono::duration<double>(wave_t1 - wave_t0).count();

        stringstream ss;
        ss << fixed << setprecision(5);
        ss << "Wave " << wave
           << " | orders=" << orders.size()
           << " | routes=" << routes.size()
           << " | score=" << wave_score
           << " | time=" << setprecision(3) << wave_runtime << "s";

        logLine(log, ss.str());
    }

    out.close();

    auto t1 = chrono::high_resolution_clock::now();
    double runtime = chrono::duration<double>(t1 - t0).count();

    RunResult res;
    res.preset = cfg.preset;
    res.submissionFile = submissionFile;
    res.logFile = logFile;
    res.score = total_score;
    res.runtime = runtime;
    res.routes = total_routes;
    res.orders = total_orders;

    logLine(log, "");
    logLine(log, "========================================");
    logLine(log, "RESULTS");
    logLine(log, "========================================");

    {
        stringstream ss;
        ss << fixed << setprecision(5) << total_score;
        logLine(log, "LOCAL_SCORE_GREEDY_PLUS: " + ss.str());
    }

    logLine(log, "Routes: " + to_string(total_routes));
    logLine(log, "Orders geschreven: " + to_string(total_orders));

    {
        stringstream ss;
        ss << fixed << setprecision(6) << runtime;
        logLine(log, "Runtime_seconds: " + ss.str());
    }

    logLine(log, "Kaggle submission written: " + submissionFile);
    logLine(log, "Submission rows: " + to_string(global_idx));
    logLine(log, "Run log file: " + logFile);
    logLine(log, "Summary CSV: " + RUN_SUMMARY_FILE);
    logLine(log, "========================================");
    logLine(log, "RUN END");
    logLine(log, "========================================");

    if (log.is_open()) {
        log.close();
    }

    appendRunSummary(
        RUN_SUMMARY_FILE,
        timestamp,
        cfg,
        res,
        pickFile,
        distFile
    );

    return res;
}


// ============================================================
// MAIN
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
        auto orders_by_wave_raw = load_orders_by_wave(pickFile, dist);

        cout << "Waves loaded: " << orders_by_wave_raw.size() << "\n";

        vector<Config> configs;

        if (argExists(argc, argv, "--batch")) {
            vector<string> presetNames = {
                "fast",
                "balanced",
                "overlap",
                "span",
                "savings",
                "quality"
            };

            int seed = 1;

            for (const string& p : presetNames) {
                Config c = makePreset(p);
                c.randomSeed = seed++;
                configs.push_back(c);
            }

            Config c1 = makePreset("balanced");
            c1.preset = "balanced_left";
            c1.seedMode = "left";
            c1.randomSeed = 11;
            configs.push_back(c1);

            Config c2 = makePreset("balanced");
            c2.preset = "balanced_right";
            c2.seedMode = "right";
            c2.randomSeed = 12;
            configs.push_back(c2);

            Config c3 = makePreset("overlap");
            c3.preset = "overlap_strong";
            c3.wShared = 130.0;
            c3.wJaccard = 1200.0;
            c3.randomSeed = 13;
            configs.push_back(c3);

            Config c4 = makePreset("quality");
            c4.preset = "quality_more_candidates";
            c4.maxCandidates = 420;
            c4.localRounds = 3;
            c4.randomSeed = 14;
            configs.push_back(c4);
        } else {
            string preset = argValue(argc, argv, "--preset", "balanced");

            Config c = makePreset(preset);
            applyCliOverrides(c, argc, argv);

            configs.push_back(c);
        }

        vector<RunResult> results;
        results.reserve(configs.size());

        for (int i = 0; i < (int)configs.size(); i++) {
            cout << "\n========================================\n";
            cout << "Starting config " << (i + 1) << "/" << configs.size()
                 << ": " << configs[i].preset << "\n";
            cout << "========================================\n";

            RunResult r = runOneConfig(
                configs[i],
                timestamp,
                i + 1,
                orders_by_wave_raw,
                dist,
                pickFile,
                distFile
            );

            results.push_back(r);
        }

        auto bestIt = min_element(results.begin(), results.end(), [](const RunResult& a, const RunResult& b) {
            return a.score < b.score;
        });

        cout << "\n========================================\n";
        cout << "ALL RUNS FINISHED\n";
        cout << "========================================\n";

        for (const auto& r : results) {
            cout << fixed << setprecision(5)
                 << r.preset
                 << " | score=" << r.score
                 << " | time=" << setprecision(3) << r.runtime << "s"
                 << " | file=" << r.submissionFile << "\n";
        }

        if (bestIt != results.end()) {
            cout << "\nBEST LOCAL SCORE:\n";
            cout << fixed << setprecision(5)
                 << bestIt->score << " -> " << bestIt->submissionFile << "\n";
            cout << "Upload deze file op Kaggle als je maar één submission wil testen.\n";
        }

    } catch (const exception& e) {
        cerr << "Fout: " << e.what() << "\n";
        return 1;
    }

    return 0;
}