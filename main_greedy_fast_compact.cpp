#include <bits/stdc++.h>
using namespace std;

/*
    FAST GREEDY - CORRECT LOCAL SCORE VERSION

    Belangrijk:
    Deze versie gebruikt dezelfde scorelogica als de oude correcte file:
        START -> eerste picklocatie -> ... -> laatste picklocatie -> END

    Input:
        data/dist_matrix.csv
        data/pick_data.csv

    Output:
        1) submission_greedy_fast_TIMESTAMP.csv
           -> Kaggle submission met kolommen:
              ,WAVE_ID,ORDER_ID,LIST_ID

        2) runs/greedy_fast_TIMESTAMP.log
           -> uitgebreid logbestand van deze run

        3) run_results_greedy.csv
           -> algemene CSV met kerninfo per run

    Compile:
        g++ -O3 -std=c++17 main_greedy_fast.cpp -o greedy_fast

    Run:
        ./greedy_fast
*/


// ============================================================
// PARAMETERS
// ============================================================

static const int NMAX = 20;

// Kandidaten per invoegstap.
// Hoger = iets betere greedy, maar trager.
static const int MAX_CANDIDATES = 120;

// 0 = geen swap repair, snelst.
// 1 = meestal nog snel en soms duidelijk beter.
// 2 = trager.
static const int LOCAL_SWAP_ROUNDS = 1;

// Vergelijk enkel naburige routes binnen dezelfde wave.
static const int ROUTE_NEIGHBOR_WINDOW = 3;

// Input paths.
// Eerst probeert hij data/..., als dat niet bestaat probeert hij gewone bestandsnaam.
static const string PICK_DATA_FILE_1 = "data/pick_data.csv";
static const string PICK_DATA_FILE_2 = "pick_data.csv";
static const string DIST_MATRIX_FILE_1 = "data/dist_matrix.csv";
static const string DIST_MATRIX_FILE_2 = "dist_matrix.csv";

// Output
static const string OUTPUT_PREFIX = "submission_greedy_fast";
static const string RUN_DIR = "runs";
static const string RUN_SUMMARY_FILE = "run_results_greedy.csv";


// ============================================================
// DATA STRUCTURES
// ============================================================

struct OrderData {
    string wave_id;
    string order_id;
    map<string, int> loc_to_seq;
};

struct OrderInfo {
    string wave_id;
    string order_id;

    // unique locations sorted by ASIS_SEQUENCE / snake sequence
    vector<pair<int, string>> locs;

    int firstSeq = 0;
    int lastSeq = 0;
    double center = 0.0;
    int span = 0;

    double singleCost = 0.0;
    double hardness = 0.0;
};

struct Route {
    string wave_id;

    // indices into vector<OrderInfo> of this wave
    vector<int> orderIdx;

    // merged unique sorted locations
    vector<pair<int, string>> locs;

    double cost = 0.0;
    double center = 0.0;
};

using DistMatrix = unordered_map<string, unordered_map<string, double>>;


// ============================================================
// SMALL HELPERS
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

static string trim(const string& s) {
    size_t a = 0;
    while (a < s.size() && isspace((unsigned char)s[a])) a++;

    size_t b = s.size();
    while (b > a && isspace((unsigned char)s[b - 1])) b--;

    return s.substr(a, b - a);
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
// DISTANCE MATRIX
// ============================================================

static DistMatrix load_dist_matrix(const string& filename) {
    ifstream file(filename);

    if (!file.is_open()) {
        throw runtime_error("Kon dist_matrix.csv niet openen: " + filename);
    }

    string line;

    if (!getline(file, line)) {
        throw runtime_error("dist_matrix.csv is leeg.");
    }

    vector<string> header = split_csv_line(line);
    vector<string> col_names;

    for (size_t i = 1; i < header.size(); i++) {
        col_names.push_back(header[i]);
    }

    DistMatrix dist;

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        vector<string> row = split_csv_line(line);
        if (row.size() < 2) continue;

        string row_name = row[0];

        for (size_t j = 1; j < row.size() && j <= col_names.size(); j++) {
            if (!row[j].empty()) {
                dist[row_name][col_names[j - 1]] = stod(row[j]);
            }
        }
    }

    if (!dist.count("START")) {
        throw runtime_error("dist_matrix bevat geen rij 'START'. Deze versie verwacht START/END zoals in de oude correcte score.");
    }

    bool hasEndCol = false;
    for (const auto& kv : dist) {
        if (kv.second.count("END")) {
            hasEndCol = true;
            break;
        }
    }

    if (!hasEndCol) {
        throw runtime_error("dist_matrix bevat geen kolom 'END'. Deze versie verwacht START/END zoals in de oude correcte score.");
    }

    return dist;
}

static inline double dlookup(const DistMatrix& dist, const string& a, const string& b) {
    auto itA = dist.find(a);

    if (itA == dist.end()) {
        throw runtime_error("Afstandsmatrix mist rij: " + a);
    }

    auto itB = itA->second.find(b);

    if (itB == itA->second.end()) {
        throw runtime_error("Afstandsmatrix mist waarde: " + a + " -> " + b);
    }

    return itB->second;
}


// ============================================================
// PICK DATA
// ============================================================

static map<string, vector<OrderData>> load_orders_by_wave(const string& filename) {
    ifstream file(filename);

    if (!file.is_open()) {
        throw runtime_error("Kon pick_data.csv niet openen: " + filename);
    }

    string line;

    if (!getline(file, line)) {
        throw runtime_error("pick_data.csv is leeg.");
    }

    /*
        Oude correcte file ging uit van:
            row[0] = WAVE_ID
            row[1] = ORDER_ID
            row[2] = LOCATION_ID
            row[4] = ASIS_SEQUENCE

        We behouden dit exact omdat dat blijkbaar overeenkomt met de dataset.
    */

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

        OrderData& order = temp[wave_id][order_id];
        order.wave_id = wave_id;
        order.order_id = order_id;

        auto it = order.loc_to_seq.find(location_id);

        if (it == order.loc_to_seq.end()) {
            order.loc_to_seq[location_id] = asis_seq;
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
// COST FUNCTIONS - CORRECT VERSION
// ============================================================

static double route_cost_locs(
    const vector<pair<int, string>>& locs,
    const DistMatrix& dist
) {
    if (locs.empty()) return 0.0;

    double cost = 0.0;

    // Correcte oude score:
    // START -> first location
    cost += dlookup(dist, "START", locs.front().second);

    // Consecutive locations in fixed ASIS_SEQUENCE / snake order
    for (size_t i = 1; i < locs.size(); i++) {
        cost += dlookup(dist, locs[i - 1].second, locs[i].second);
    }

    // Last location -> END
    cost += dlookup(dist, locs.back().second, "END");

    return cost;
}

static vector<pair<int, string>> make_sorted_locs(const OrderData& o) {
    vector<pair<int, string>> v;
    v.reserve(o.loc_to_seq.size());

    for (auto& p : o.loc_to_seq) {
        v.push_back({p.second, p.first});
    }

    sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });

    vector<pair<int, string>> uniqueLocs;

    for (auto& x : v) {
        if (uniqueLocs.empty() || uniqueLocs.back().second != x.second) {
            uniqueLocs.push_back(x);
        }
    }

    return uniqueLocs;
}

static vector<pair<int, string>> merge_locs(
    const vector<pair<int, string>>& a,
    const vector<pair<int, string>>& b
) {
    vector<pair<int, string>> r;
    r.reserve(a.size() + b.size());

    size_t i = 0;
    size_t j = 0;

    auto push_unique = [&](const pair<int, string>& x) {
        if (r.empty() || r.back().second != x.second) {
            r.push_back(x);
        }
    };

    while (i < a.size() && j < b.size()) {
        if (a[i].second == b[j].second) {
            push_unique(a[i]);
            i++;
            j++;
        } else if (a[i].first < b[j].first ||
                  (a[i].first == b[j].first && a[i].second < b[j].second)) {
            push_unique(a[i]);
            i++;
        } else {
            push_unique(b[j]);
            j++;
        }
    }

    while (i < a.size()) {
        push_unique(a[i]);
        i++;
    }

    while (j < b.size()) {
        push_unique(b[j]);
        j++;
    }

    return r;
}

static double route_cost_from_orders(
    const vector<int>& orderIdx,
    const vector<OrderInfo>& orders,
    const DistMatrix& dist
) {
    vector<pair<int, string>> merged;

    for (int idx : orderIdx) {
        merged = merge_locs(merged, orders[idx].locs);
    }

    return route_cost_locs(merged, dist);
}

static void recompute_route(
    Route& r,
    const vector<OrderInfo>& orders,
    const DistMatrix& dist
) {
    vector<pair<int, string>> merged;

    for (int idx : r.orderIdx) {
        merged = merge_locs(merged, orders[idx].locs);
    }

    r.locs = move(merged);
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
    const DistMatrix& dist
) {
    vector<OrderInfo> orders;
    orders.reserve(raw.size());

    for (const auto& o : raw) {
        OrderInfo info;

        info.wave_id = o.wave_id;
        info.order_id = o.order_id;
        info.locs = make_sorted_locs(o);

        if (!info.locs.empty()) {
            info.firstSeq = info.locs.front().first;
            info.lastSeq = info.locs.back().first;
            info.center = 0.5 * (info.firstSeq + info.lastSeq);
            info.span = info.lastSeq - info.firstSeq;
        }

        info.singleCost = route_cost_locs(info.locs, dist);

        // Hardness: dure en brede orders eerst plaatsen.
        info.hardness = info.singleCost
                      + 0.20 * info.span
                      + 0.50 * (double)info.locs.size();

        orders.push_back(move(info));
    }

    return orders;
}


// ============================================================
// GREEDY CONSTRUCTION
// ============================================================

static vector<int> nearest_center_candidates(
    const vector<OrderInfo>& orders,
    const vector<char>& alive,
    double center
) {
    vector<pair<double, int>> scored;
    scored.reserve(orders.size());

    for (int i = 0; i < (int)orders.size(); i++) {
        if (!alive[i]) continue;
        scored.push_back({fabs(orders[i].center - center), i});
    }

    if ((int)scored.size() > MAX_CANDIDATES) {
        nth_element(
            scored.begin(),
            scored.begin() + MAX_CANDIDATES,
            scored.end()
        );
        scored.resize(MAX_CANDIDATES);
    }

    sort(scored.begin(), scored.end());

    vector<int> cand;
    cand.reserve(scored.size());

    for (auto& p : scored) {
        cand.push_back(p.second);
    }

    return cand;
}

static vector<Route> fast_greedy_wave(
    const vector<OrderInfo>& orders,
    const DistMatrix& dist
) {
    int n = (int)orders.size();

    vector<char> alive(n, 1);
    int remaining = n;

    vector<Route> routes;
    routes.reserve((n + NMAX - 1) / NMAX);

    while (remaining > 0) {
        int seed = -1;
        double bestSeedScore = -1e100;

        for (int i = 0; i < n; i++) {
            if (!alive[i]) continue;

            // Expensive/wide orders are placed first.
            double score = orders[i].hardness;

            if (score > bestSeedScore) {
                bestSeedScore = score;
                seed = i;
            }
        }

        if (seed < 0) break;

        Route r;
        r.wave_id = orders[seed].wave_id;
        r.orderIdx.push_back(seed);
        r.locs = orders[seed].locs;
        r.cost = orders[seed].singleCost;

        if (!r.locs.empty()) {
            r.center = 0.5 * (r.locs.front().first + r.locs.back().first);
        }

        alive[seed] = 0;
        remaining--;

        while ((int)r.orderIdx.size() < NMAX && remaining > 0) {
            double center = r.locs.empty()
                          ? orders[seed].center
                          : 0.5 * (r.locs.front().first + r.locs.back().first);

            vector<int> cand = nearest_center_candidates(orders, alive, center);

            int best = -1;
            double bestScore = numeric_limits<double>::infinity();
            double bestNewCost = 0.0;
            vector<pair<int, string>> bestLocs;

            for (int idx : cand) {
                vector<pair<int, string>> merged = merge_locs(r.locs, orders[idx].locs);
                double newCost = route_cost_locs(merged, dist);
                double delta = newCost - r.cost;

                int newFirst = merged.empty() ? 0 : merged.front().first;
                int newLast = merged.empty() ? 0 : merged.back().first;
                int oldFirst = r.locs.empty() ? newFirst : r.locs.front().first;
                int oldLast = r.locs.empty() ? newLast : r.locs.back().first;

                double spanInc = (newLast - newFirst) - (oldLast - oldFirst);
                double centerDist = fabs(orders[idx].center - center);

                int overlapL = max(oldFirst, orders[idx].firstSeq);
                int overlapR = min(oldLast, orders[idx].lastSeq);
                double overlap = max(0, overlapR - overlapL);

                // Delta blijft de hoofdterm.
                // De extra termen helpen compacte routes te bouwen.
                double score = delta
                             + 0.03 * spanInc
                             + 0.02 * centerDist
                             - 0.04 * overlap
                             - 0.010 * orders[idx].hardness;

                if (score < bestScore) {
                    bestScore = score;
                    best = idx;
                    bestNewCost = newCost;
                    bestLocs = move(merged);
                }
            }

            if (best == -1) break;

            r.orderIdx.push_back(best);
            r.locs = move(bestLocs);
            r.cost = bestNewCost;

            if (!r.locs.empty()) {
                r.center = 0.5 * (r.locs.front().first + r.locs.back().first);
            }

            alive[best] = 0;
            remaining--;
        }

        routes.push_back(move(r));
    }

    return routes;
}


// ============================================================
// LIGHT LOCAL SWAP REPAIR
// ============================================================

static bool improve_route_pair(
    Route& A,
    Route& B,
    const vector<OrderInfo>& orders,
    const DistMatrix& dist
) {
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

static void light_local_swap(
    vector<Route>& routes,
    const vector<OrderInfo>& orders,
    const DistMatrix& dist,
    ofstream& log
) {
    if (LOCAL_SWAP_ROUNDS <= 0) return;

    for (int round = 0; round < LOCAL_SWAP_ROUNDS; round++) {
        bool any = false;

        sort(routes.begin(), routes.end(), [](const Route& a, const Route& b) {
            if (a.wave_id != b.wave_id) return a.wave_id < b.wave_id;
            return a.center < b.center;
        });

        for (int i = 0; i < (int)routes.size(); i++) {
            for (int d = 1; d <= ROUTE_NEIGHBOR_WINDOW; d++) {
                int j = i + d;

                if (j >= (int)routes.size()) break;
                if (routes[i].wave_id != routes[j].wave_id) break;

                if (improve_route_pair(routes[i], routes[j], orders, dist)) {
                    any = true;
                }
            }
        }

        string msg = "  Local swap round " + to_string(round + 1) + " done";
        if (!any) msg += " (no improvement)";
        logLine(log, msg);

        if (!any) break;
    }
}


// ============================================================
// VALIDATION
// ============================================================

static void validate_wave_routes(
    const string& wave,
    const vector<OrderInfo>& orders,
    const vector<Route>& routes
) {
    vector<int> seen(orders.size(), 0);

    for (const Route& r : routes) {
        if (r.wave_id != wave) {
            throw runtime_error("Route met verkeerde wave gevonden.");
        }

        if ((int)r.orderIdx.size() > NMAX) {
            throw runtime_error("NMAX overtreden in wave " + wave);
        }

        for (int idx : r.orderIdx) {
            if (idx < 0 || idx >= (int)orders.size()) {
                throw runtime_error("Ongeldige order index in route.");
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


// ============================================================
// SUMMARY CSV
// ============================================================

static void appendRunSummary(
    const string& summaryFile,
    const string& timestamp,
    const string& algorithmName,
    double score,
    double runtimeSeconds,
    int numberOfRoutes,
    int numberOfOrders,
    const string& submissionFile,
    const string& logFile,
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
        out << "timestamp,"
            << "algorithm,"
            << "score,"
            << "runtime_seconds,"
            << "routes,"
            << "orders,"
            << "nmax,"
            << "max_candidates,"
            << "local_swap_rounds,"
            << "route_neighbor_window,"
            << "pick_file,"
            << "dist_file,"
            << "submission_file,"
            << "log_file\n";
    }

    out << timestamp << ","
        << algorithmName << ","
        << fixed << setprecision(5) << score << ","
        << fixed << setprecision(6) << runtimeSeconds << ","
        << numberOfRoutes << ","
        << numberOfOrders << ","
        << NMAX << ","
        << MAX_CANDIDATES << ","
        << LOCAL_SWAP_ROUNDS << ","
        << ROUTE_NEIGHBOR_WINDOW << ","
        << pickFile << ","
        << distFile << ","
        << submissionFile << ","
        << logFile << "\n";
}


// ============================================================
// MAIN
// ============================================================

int main() {
    try {
        ios::sync_with_stdio(false);
        cin.tie(nullptr);

        auto t0 = chrono::high_resolution_clock::now();

        ensureRunDirectory();

        string timestamp = currentTimestamp();
        string algorithmName = "FAST_GREEDY_CORRECT_SCORE";

        string submissionFile = OUTPUT_PREFIX + "_" + timestamp + ".csv";
        string logFile = RUN_DIR + "/greedy_fast_" + timestamp + ".log";

        ofstream runLog(logFile);

        string pickFile = chooseExistingFile(PICK_DATA_FILE_1, PICK_DATA_FILE_2);
        string distFile = chooseExistingFile(DIST_MATRIX_FILE_1, DIST_MATRIX_FILE_2);

        logLine(runLog, "========================================");
        logLine(runLog, "RUN START");
        logLine(runLog, "========================================");
        logLine(runLog, "Timestamp: " + timestamp);
        logLine(runLog, "Algorithm: " + algorithmName);
        logLine(runLog, "Pick data file: " + pickFile);
        logLine(runLog, "Distance matrix file: " + distFile);
        logLine(runLog, "Submission file: " + submissionFile);
        logLine(runLog, "");
        logLine(runLog, "Parameters:");
        logLine(runLog, "  NMAX = " + to_string(NMAX));
        logLine(runLog, "  MAX_CANDIDATES = " + to_string(MAX_CANDIDATES));
        logLine(runLog, "  LOCAL_SWAP_ROUNDS = " + to_string(LOCAL_SWAP_ROUNDS));
        logLine(runLog, "  ROUTE_NEIGHBOR_WINDOW = " + to_string(ROUTE_NEIGHBOR_WINDOW));
        logLine(runLog, "");

        logLine(runLog, "Reading distance matrix...");
        DistMatrix dist = load_dist_matrix(distFile);

        logLine(runLog, "Reading pick data...");
        auto orders_by_wave_raw = load_orders_by_wave(pickFile);

        ofstream out(submissionFile);

        if (!out.is_open()) {
            throw runtime_error("Kon submission file niet aanmaken: " + submissionFile);
        }

        out << ",WAVE_ID,ORDER_ID,LIST_ID\n";

        int global_idx = 0;
        int total_orders = 0;
        int total_routes = 0;
        double total_score = 0.0;

        logLine(runLog, "");
        logLine(runLog, "Building solution per wave...");

        for (auto& wp : orders_by_wave_raw) {
            const string& wave = wp.first;

            auto wave_t0 = chrono::high_resolution_clock::now();

            vector<OrderInfo> orders = prepare_orders(wp.second, dist);
            vector<Route> routes = fast_greedy_wave(orders, dist);

            light_local_swap(routes, orders, dist, runLog);

            validate_wave_routes(wave, orders, routes);

            int batch_num = 0;
            double wave_score = 0.0;
            int wave_orders_written = 0;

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
                    wave_orders_written++;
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

            logLine(runLog, ss.str());
        }

        out.close();

        auto t1 = chrono::high_resolution_clock::now();
        double runtime = chrono::duration<double>(t1 - t0).count();

        logLine(runLog, "");
        logLine(runLog, "========================================");
        logLine(runLog, "RESULTS");
        logLine(runLog, "========================================");

        {
            stringstream ss;
            ss << fixed << setprecision(5) << total_score;
            logLine(runLog, "LOCAL_SCORE_FAST_GREEDY: " + ss.str());
        }

        logLine(runLog, "Routes: " + to_string(total_routes));
        logLine(runLog, "Orders geschreven: " + to_string(total_orders));

        {
            stringstream ss;
            ss << fixed << setprecision(6) << runtime;
            logLine(runLog, "Runtime_seconds: " + ss.str());
        }

        logLine(runLog, "Kaggle submission written: " + submissionFile);
        logLine(runLog, "Submission rows: " + to_string(global_idx));
        logLine(runLog, "Run log file: " + logFile);
        logLine(runLog, "Summary CSV: " + RUN_SUMMARY_FILE);

        appendRunSummary(
            RUN_SUMMARY_FILE,
            timestamp,
            algorithmName,
            total_score,
            runtime,
            total_routes,
            total_orders,
            submissionFile,
            logFile,
            pickFile,
            distFile
        );

        logLine(runLog, "");
        logLine(runLog, "========================================");
        logLine(runLog, "RUN END");
        logLine(runLog, "========================================");

        if (runLog.is_open()) {
            runLog.close();
        }

    } catch (const exception& e) {
        cerr << "Fout: " << e.what() << "\n";
        return 1;
    }

    return 0;
}