#include <bits/stdc++.h>
using namespace std;

/*
    GREEDY REGRET INSERTION HEURISTIC
    ---------------------------------
    Input files expected in the same folder:
        - pick_data.csv
        - dist_matrix.csv

    Output:
        - submission_greedy_regret.csv

    Compile:
        g++ -O2 -std=c++17 main_greedy_regret.cpp -o greedy_regret

    Run:
        ./greedy_regret

    Main idea:
        Per wave:
        1. Compute features per order.
        2. Start routes from difficult orders.
        3. Insert orders that add the smallest marginal route cost.
        4. Add a regret component so difficult-to-place orders are inserted earlier.
        5. Improve with relocate and swap repair.
*/


// ============================================================
// PARAMETERS
// ============================================================

static const int NMAX = 20;

// Greedy parameters
static const double ALPHA_SPAN = 0.15;
static const double BETA_OVERLAP = 0.05;
static const double RHO_REGRET = 0.35;
static const double HARDNESS_LAMBDA = 0.25;

// Repair parameters
static const int MAX_REPAIR_ROUNDS = 5;

// File names
static const string PICK_DATA_FILE = "pick_data.csv";
static const string DIST_MATRIX_FILE = "dist_matrix.csv";
static const string OUTPUT_FILE = "submission_greedy_regret.csv";

// Set this to true if your Kaggle submission requires wave_id as a column.
// Most likely false if sample_submission has only order_id,route_id.
static const bool WRITE_WAVE_COLUMN = false;


// ============================================================
// BASIC CSV PARSER
// ============================================================

static string trim(const string& s) {
    size_t a = 0;
    while (a < s.size() && isspace((unsigned char)s[a])) a++;

    size_t b = s.size();
    while (b > a && isspace((unsigned char)s[b - 1])) b--;

    return s.substr(a, b - a);
}

static vector<string> splitCSVLine(const string& line) {
    vector<string> result;
    string cur;
    bool inQuotes = false;

    for (size_t i = 0; i < line.size(); i++) {
        char c = line[i];

        if (c == '"') {
            if (inQuotes && i + 1 < line.size() && line[i + 1] == '"') {
                cur.push_back('"');
                i++;
            } else {
                inQuotes = !inQuotes;
            }
        } else if (c == ',' && !inQuotes) {
            result.push_back(trim(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }

    result.push_back(trim(cur));
    return result;
}

static vector<vector<string>> readCSVRaw(const string& filename) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "ERROR: could not open file: " << filename << "\n";
        exit(1);
    }

    vector<vector<string>> rows;
    string line;

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        rows.push_back(splitCSVLine(line));
    }

    return rows;
}

static string lowerString(string s) {
    for (char& c : s) c = (char)tolower((unsigned char)c);
    return s;
}

static int findColumn(const vector<string>& header, const vector<string>& candidates) {
    vector<string> lowered;
    for (auto h : header) lowered.push_back(lowerString(trim(h)));

    for (const string& cand : candidates) {
        string c = lowerString(cand);
        for (int i = 0; i < (int)lowered.size(); i++) {
            if (lowered[i] == c) return i;
        }
    }

    // Partial fallback
    for (const string& cand : candidates) {
        string c = lowerString(cand);
        for (int i = 0; i < (int)lowered.size(); i++) {
            if (lowered[i].find(c) != string::npos) return i;
        }
    }

    return -1;
}

static bool isNumberLike(const string& s) {
    if (s.empty()) return false;
    char* endptr = nullptr;
    strtod(s.c_str(), &endptr);
    return endptr != s.c_str() && *endptr == '\0';
}


// ============================================================
// DATA STRUCTURES
// ============================================================

struct Order {
    string order_id;
    string wave_id;

    vector<int> locs;          // location indices in distance matrix
    vector<int> unique_locs;   // unique location indices

    double single_cost = 0.0;
    int first_pos = 0;
    int last_pos = 0;
    int span = 0;
    double center = 0.0;
};

struct Route {
    string wave_id;
    vector<int> orders;        // indices into global orders vector

    vector<int> merged_locs;   // unique locations in snake order
    double cost = 0.0;

    int first_pos = 0;
    int last_pos = 0;
};

struct ProblemData {
    vector<Order> orders;

    unordered_map<string, int> locToIdx;
    vector<string> idxToLoc;

    vector<vector<double>> dist;

    // rank used for snake-order sorting
    vector<int> snakeRank;

    // wave -> order indices
    map<string, vector<int>> waveOrders;
};


// ============================================================
// DISTANCE MATRIX READING
// ============================================================

static ProblemData readDistanceMatrixOnly(const string& filename) {
    ProblemData data;
    auto rows = readCSVRaw(filename);

    if (rows.empty()) {
        cerr << "ERROR: empty dist_matrix.csv\n";
        exit(1);
    }

    /*
        Supported formats:

        Format A:
            ,LOC1,LOC2,LOC3
            LOC1,0,5,7
            LOC2,5,0,3
            LOC3,7,3,0

        Format B:
            LOC1,LOC2,LOC3
            0,5,7
            5,0,3
            7,3,0

        Format C:
            0,5,7
            5,0,3
            7,3,0
    */

    bool firstRowAllNumeric = true;
    for (string cell : rows[0]) {
        if (!isNumberLike(cell)) {
            firstRowAllNumeric = false;
            break;
        }
    }

    if (firstRowAllNumeric) {
        // Pure numeric matrix, locations are 0..n-1
        int n = (int)rows.size();
        data.dist.assign(n, vector<double>(n, 0.0));
        data.idxToLoc.resize(n);

        for (int i = 0; i < n; i++) {
            data.idxToLoc[i] = to_string(i);
            data.locToIdx[to_string(i)] = i;
        }

        for (int i = 0; i < n; i++) {
            if ((int)rows[i].size() < n) {
                cerr << "ERROR: numeric distance matrix row too short at row " << i << "\n";
                exit(1);
            }
            for (int j = 0; j < n; j++) {
                data.dist[i][j] = stod(rows[i][j]);
            }
        }
    } else {
        // Matrix has some kind of header
        vector<string> header = rows[0];

        bool hasEmptyCorner = false;
        if (!header.empty()) {
            string first = lowerString(trim(header[0]));
            hasEmptyCorner = first.empty() || first == "loc" || first == "location" || first == "location_id" || first == "id";
        }

        int colStart = hasEmptyCorner ? 1 : 0;
        int n = (int)header.size() - colStart;

        if (n <= 0) {
            cerr << "ERROR: could not parse distance matrix header\n";
            exit(1);
        }

        data.idxToLoc.resize(n);
        for (int j = 0; j < n; j++) {
            string loc = header[j + colStart];
            data.idxToLoc[j] = loc;
            data.locToIdx[loc] = j;
        }

        data.dist.assign(n, vector<double>(n, 0.0));

        int rowStart = 1;
        for (int i = 0; i < n; i++) {
            int r = rowStart + i;
            if (r >= (int)rows.size()) {
                cerr << "ERROR: distance matrix has fewer rows than expected\n";
                exit(1);
            }

            int valueStart = colStart;

            // If first column is row label, skip it
            if ((int)rows[r].size() == n + 1) {
                valueStart = 1;
            }

            if ((int)rows[r].size() < valueStart + n) {
                cerr << "ERROR: distance matrix row too short at row " << r << "\n";
                exit(1);
            }

            for (int j = 0; j < n; j++) {
                data.dist[i][j] = stod(rows[r][j + valueStart]);
            }
        }
    }

    int n = (int)data.dist.size();
    data.snakeRank.assign(n, 0);
    for (int i = 0; i < n; i++) data.snakeRank[i] = i;

    cerr << "Loaded distance matrix: " << n << " locations\n";
    return data;
}


// ============================================================
// PICK DATA READING
// ============================================================

static void readPickDataIntoProblem(ProblemData& data, const string& filename) {
    auto rows = readCSVRaw(filename);

    if (rows.size() <= 1) {
        cerr << "ERROR: pick_data.csv empty or missing data\n";
        exit(1);
    }

    vector<string> header = rows[0];

    int waveCol = findColumn(header, {
        "wave_id", "wave", "Wave", "WaveID", "waveid"
    });

    int orderCol = findColumn(header, {
        "order_id", "order", "Order", "OrderID", "orderid"
    });

    int locCol = findColumn(header, {
        "location_id", "location", "loc", "loc_id", "pick_location",
        "item_location", "storage_location", "location_name"
    });

    int snakeCol = findColumn(header, {
        "snake_position", "snake_pos", "pick_sequence", "pick_seq",
        "sequence", "seq", "loc_idx", "idx", "index"
    });

    if (waveCol < 0 || orderCol < 0 || locCol < 0) {
        cerr << "ERROR: Could not detect required columns in pick_data.csv\n";
        cerr << "Detected header:\n";
        for (int i = 0; i < (int)header.size(); i++) {
            cerr << i << ": " << header[i] << "\n";
        }
        cerr << "Need columns for wave_id, order_id and location_id.\n";
        exit(1);
    }

    // Temporary map: (wave_id + order_id) -> order index
    unordered_map<string, int> orderKeyToIndex;

    for (int r = 1; r < (int)rows.size(); r++) {
        auto& row = rows[r];
        if ((int)row.size() <= max({waveCol, orderCol, locCol})) continue;

        string wave = row[waveCol];
        string orderId = row[orderCol];
        string locId = row[locCol];

        if (wave.empty() || orderId.empty() || locId.empty()) continue;

        auto itLoc = data.locToIdx.find(locId);

        // fallback: if locId is numeric and matrix uses numeric labels
        if (itLoc == data.locToIdx.end()) {
            string locTrim = trim(locId);
            if (data.locToIdx.count(locTrim)) {
                itLoc = data.locToIdx.find(locTrim);
            }
        }

        if (itLoc == data.locToIdx.end()) {
            cerr << "WARNING: location not found in dist_matrix: " << locId << "\n";
            continue;
        }

        int locIdx = itLoc->second;

        // Optional: overwrite snake rank if pick_data contains a useful sequence column
        if (snakeCol >= 0 && snakeCol < (int)row.size() && isNumberLike(row[snakeCol])) {
            int rank = (int)stod(row[snakeCol]);
            if (locIdx >= 0 && locIdx < (int)data.snakeRank.size()) {
                data.snakeRank[locIdx] = rank;
            }
        }

        string key = wave + "||" + orderId;

        int oi;
        if (!orderKeyToIndex.count(key)) {
            oi = (int)data.orders.size();
            orderKeyToIndex[key] = oi;

            Order o;
            o.wave_id = wave;
            o.order_id = orderId;
            data.orders.push_back(o);
        } else {
            oi = orderKeyToIndex[key];
        }

        data.orders[oi].locs.push_back(locIdx);
    }

    // Compute unique locs and wave groups
    for (int i = 0; i < (int)data.orders.size(); i++) {
        auto& o = data.orders[i];

        sort(o.locs.begin(), o.locs.end());
        o.locs.erase(unique(o.locs.begin(), o.locs.end()), o.locs.end());

        o.unique_locs = o.locs;

        data.waveOrders[o.wave_id].push_back(i);
    }

    cerr << "Loaded orders: " << data.orders.size() << "\n";
    cerr << "Loaded waves: " << data.waveOrders.size() << "\n";
}


// ============================================================
// COST AND FEATURES
// ============================================================

static vector<int> mergeLocationsSnakeOrder(
    const vector<int>& orderIndices,
    const vector<Order>& orders,
    const vector<int>& snakeRank
) {
    vector<int> locs;

    for (int oi : orderIndices) {
        for (int loc : orders[oi].unique_locs) {
            locs.push_back(loc);
        }
    }

    sort(locs.begin(), locs.end());
    locs.erase(unique(locs.begin(), locs.end()), locs.end());

    sort(locs.begin(), locs.end(), [&](int a, int b) {
        if (snakeRank[a] != snakeRank[b]) return snakeRank[a] < snakeRank[b];
        return a < b;
    });

    return locs;
}

static double costOfMergedLocs(
    const vector<int>& locs,
    const vector<vector<double>>& dist
) {
    if (locs.empty()) return 0.0;
    if (locs.size() == 1) return 0.0;

    double c = 0.0;
    for (int i = 1; i < (int)locs.size(); i++) {
        c += dist[locs[i - 1]][locs[i]];
    }
    return c;
}

static double routeCost(
    const vector<int>& orderIndices,
    const vector<Order>& orders,
    const vector<int>& snakeRank,
    const vector<vector<double>>& dist
) {
    vector<int> locs = mergeLocationsSnakeOrder(orderIndices, orders, snakeRank);
    return costOfMergedLocs(locs, dist);
}

static void recomputeRoute(
    Route& r,
    const vector<Order>& orders,
    const vector<int>& snakeRank,
    const vector<vector<double>>& dist
) {
    r.merged_locs = mergeLocationsSnakeOrder(r.orders, orders, snakeRank);
    r.cost = costOfMergedLocs(r.merged_locs, dist);

    if (r.merged_locs.empty()) {
        r.first_pos = 0;
        r.last_pos = 0;
    } else {
        r.first_pos = snakeRank[r.merged_locs.front()];
        r.last_pos = snakeRank[r.merged_locs.back()];
    }
}

static void computeOrderFeatures(ProblemData& data) {
    for (auto& o : data.orders) {
        sort(o.unique_locs.begin(), o.unique_locs.end(), [&](int a, int b) {
            if (data.snakeRank[a] != data.snakeRank[b]) return data.snakeRank[a] < data.snakeRank[b];
            return a < b;
        });

        o.single_cost = costOfMergedLocs(o.unique_locs, data.dist);

        if (o.unique_locs.empty()) {
            o.first_pos = 0;
            o.last_pos = 0;
            o.span = 0;
            o.center = 0.0;
        } else {
            o.first_pos = data.snakeRank[o.unique_locs.front()];
            o.last_pos = data.snakeRank[o.unique_locs.back()];
            o.span = o.last_pos - o.first_pos;

            double sum = 0.0;
            for (int loc : o.unique_locs) sum += data.snakeRank[loc];
            o.center = sum / max(1, (int)o.unique_locs.size());
        }
    }
}


// ============================================================
// GREEDY SCORING
// ============================================================

static double hardnessScore(const Order& o) {
    return o.single_cost + HARDNESS_LAMBDA * (double)o.span;
}

static double insertionScore(
    const Route& r,
    const Order& o,
    double newCost
) {
    double delta = newCost - r.cost;

    int newFirst = min(r.first_pos, o.first_pos);
    int newLast = max(r.last_pos, o.last_pos);

    int oldSpan = r.last_pos - r.first_pos;
    int newSpan = newLast - newFirst;
    double spanIncrease = (double)(newSpan - oldSpan);

    int overlapLeft = max(r.first_pos, o.first_pos);
    int overlapRight = min(r.last_pos, o.last_pos);
    double overlap = (double)max(0, overlapRight - overlapLeft);

    return delta + ALPHA_SPAN * spanIncrease - BETA_OVERLAP * overlap;
}

static double costIfAddOrder(
    const Route& r,
    int orderIdx,
    const vector<Order>& orders,
    const vector<int>& snakeRank,
    const vector<vector<double>>& dist
) {
    vector<int> temp = r.orders;
    temp.push_back(orderIdx);
    return routeCost(temp, orders, snakeRank, dist);
}


// ============================================================
// BUILD GREEDY SOLUTION PER WAVE
// ============================================================

static vector<Route> buildGreedyForWave(
    const string& waveId,
    const vector<int>& waveOrderIndices,
    const ProblemData& data
) {
    vector<Route> routes;

    vector<int> unassigned = waveOrderIndices;

    sort(unassigned.begin(), unassigned.end(), [&](int a, int b) {
        return hardnessScore(data.orders[a]) > hardnessScore(data.orders[b]);
    });

    unordered_set<int> remaining(unassigned.begin(), unassigned.end());

    while (!remaining.empty()) {
        // Pick hardest remaining order as seed
        int seed = -1;
        double bestHardness = -1e100;

        for (int oi : remaining) {
            double h = hardnessScore(data.orders[oi]);
            if (h > bestHardness) {
                bestHardness = h;
                seed = oi;
            }
        }

        Route r;
        r.wave_id = waveId;
        r.orders.push_back(seed);
        recomputeRoute(r, data.orders, data.snakeRank, data.dist);
        remaining.erase(seed);

        // Fill route greedily
        while ((int)r.orders.size() < NMAX && !remaining.empty()) {
            int bestOrder = -1;
            double bestPriority = 1e100;

            for (int oi : remaining) {
                const Order& o = data.orders[oi];

                double newCost = costIfAddOrder(r, oi, data.orders, data.snakeRank, data.dist);
                double score = insertionScore(r, o, newCost);

                // Approximate regret:
                // Compare insertion into current route with starting a new route alone.
                // If alone is much worse than insertion here, regret is high.
                double alternative = o.single_cost;
                double regret = alternative - score;

                double priority = score - RHO_REGRET * regret;

                if (priority < bestPriority) {
                    bestPriority = priority;
                    bestOrder = oi;
                }
            }

            if (bestOrder == -1) break;

            r.orders.push_back(bestOrder);
            recomputeRoute(r, data.orders, data.snakeRank, data.dist);
            remaining.erase(bestOrder);
        }

        routes.push_back(r);
    }

    return routes;
}


// ============================================================
// REPAIR: RELOCATE
// ============================================================

static bool tryBestRelocate(
    vector<Route>& routes,
    const ProblemData& data
) {
    double bestImprovement = 1e-9;
    int bestFrom = -1;
    int bestTo = -1;
    int bestPos = -1;

    for (int a = 0; a < (int)routes.size(); a++) {
        if (routes[a].orders.size() <= 1) continue;

        for (int pos = 0; pos < (int)routes[a].orders.size(); pos++) {
            int oi = routes[a].orders[pos];

            for (int b = 0; b < (int)routes.size(); b++) {
                if (a == b) continue;
                if ((int)routes[b].orders.size() >= NMAX) continue;
                if (routes[a].wave_id != routes[b].wave_id) continue;

                vector<int> newA = routes[a].orders;
                vector<int> newB = routes[b].orders;

                newA.erase(newA.begin() + pos);
                newB.push_back(oi);

                double oldCost = routes[a].cost + routes[b].cost;
                double newCostA = routeCost(newA, data.orders, data.snakeRank, data.dist);
                double newCostB = routeCost(newB, data.orders, data.snakeRank, data.dist);
                double newCost = newCostA + newCostB;

                double improvement = oldCost - newCost;

                if (improvement > bestImprovement) {
                    bestImprovement = improvement;
                    bestFrom = a;
                    bestTo = b;
                    bestPos = pos;
                }
            }
        }
    }

    if (bestFrom == -1) return false;

    int oi = routes[bestFrom].orders[bestPos];
    routes[bestFrom].orders.erase(routes[bestFrom].orders.begin() + bestPos);
    routes[bestTo].orders.push_back(oi);

    recomputeRoute(routes[bestFrom], data.orders, data.snakeRank, data.dist);
    recomputeRoute(routes[bestTo], data.orders, data.snakeRank, data.dist);

    return true;
}


// ============================================================
// REPAIR: SWAP
// ============================================================

static bool tryBestSwap(
    vector<Route>& routes,
    const ProblemData& data
) {
    double bestImprovement = 1e-9;
    int bestA = -1;
    int bestB = -1;
    int bestPosA = -1;
    int bestPosB = -1;

    for (int a = 0; a < (int)routes.size(); a++) {
        for (int b = a + 1; b < (int)routes.size(); b++) {
            if (routes[a].wave_id != routes[b].wave_id) continue;

            for (int pa = 0; pa < (int)routes[a].orders.size(); pa++) {
                for (int pb = 0; pb < (int)routes[b].orders.size(); pb++) {
                    vector<int> newA = routes[a].orders;
                    vector<int> newB = routes[b].orders;

                    swap(newA[pa], newB[pb]);

                    double oldCost = routes[a].cost + routes[b].cost;
                    double newCostA = routeCost(newA, data.orders, data.snakeRank, data.dist);
                    double newCostB = routeCost(newB, data.orders, data.snakeRank, data.dist);
                    double newCost = newCostA + newCostB;

                    double improvement = oldCost - newCost;

                    if (improvement > bestImprovement) {
                        bestImprovement = improvement;
                        bestA = a;
                        bestB = b;
                        bestPosA = pa;
                        bestPosB = pb;
                    }
                }
            }
        }
    }

    if (bestA == -1) return false;

    swap(routes[bestA].orders[bestPosA], routes[bestB].orders[bestPosB]);

    recomputeRoute(routes[bestA], data.orders, data.snakeRank, data.dist);
    recomputeRoute(routes[bestB], data.orders, data.snakeRank, data.dist);

    return true;
}


// ============================================================
// FULL REPAIR
// ============================================================

static void repairSolution(vector<Route>& routes, const ProblemData& data) {
    for (int round = 0; round < MAX_REPAIR_ROUNDS; round++) {
        bool improved = false;

        // Relocate first
        while (tryBestRelocate(routes, data)) {
            improved = true;
        }

        // Then swap
        while (tryBestSwap(routes, data)) {
            improved = true;
        }

        if (!improved) break;

        cerr << "Repair round " << (round + 1) << " completed\n";
    }

    // Remove empty routes if any
    vector<Route> cleaned;
    for (auto& r : routes) {
        if (!r.orders.empty()) cleaned.push_back(r);
    }
    routes.swap(cleaned);
}


// ============================================================
// SOLUTION BUILDING
// ============================================================

static vector<Route> buildFullGreedySolution(const ProblemData& data) {
    vector<Route> allRoutes;

    for (const auto& kv : data.waveOrders) {
        const string& waveId = kv.first;
        const vector<int>& orderIndices = kv.second;

        cerr << "Building wave " << waveId << " with " << orderIndices.size() << " orders\n";

        vector<Route> waveRoutes = buildGreedyForWave(waveId, orderIndices, data);

        cerr << "  initial routes: " << waveRoutes.size() << "\n";

        repairSolution(waveRoutes, data);

        cerr << "  repaired routes: " << waveRoutes.size() << "\n";

        for (auto& r : waveRoutes) allRoutes.push_back(r);
    }

    return allRoutes;
}

static double totalCost(const vector<Route>& routes) {
    double s = 0.0;
    for (const auto& r : routes) s += r.cost;
    return s;
}


// ============================================================
// VALIDATION
// ============================================================

static void validateSolution(
    const vector<Route>& routes,
    const ProblemData& data
) {
    unordered_map<string, int> seen;

    for (int ri = 0; ri < (int)routes.size(); ri++) {
        const Route& r = routes[ri];

        if ((int)r.orders.size() > NMAX) {
            cerr << "ERROR: route exceeds NMAX at route " << ri << "\n";
            exit(1);
        }

        for (int oi : r.orders) {
            const Order& o = data.orders[oi];

            if (o.wave_id != r.wave_id) {
                cerr << "ERROR: route contains order from wrong wave\n";
                exit(1);
            }

            string key = o.wave_id + "||" + o.order_id;
            seen[key]++;
        }
    }

    for (const Order& o : data.orders) {
        string key = o.wave_id + "||" + o.order_id;

        if (!seen.count(key)) {
            cerr << "ERROR: missing order: " << o.order_id << " wave " << o.wave_id << "\n";
            exit(1);
        }

        if (seen[key] > 1) {
            cerr << "ERROR: duplicate order: " << o.order_id << " wave " << o.wave_id << "\n";
            exit(1);
        }
    }

    cerr << "Validation OK\n";
}


// ============================================================
// OUTPUT
// ============================================================

static string makeRouteId(const string& waveId, int localRouteNumber) {
    stringstream ss;
    ss << waveId << "_R" << setw(5) << setfill('0') << localRouteNumber;
    return ss.str();
}

static void writeSubmission(
    const vector<Route>& routes,
    const ProblemData& data,
    const string& filename
) {
    ofstream out(filename);

    if (!out.is_open()) {
        cerr << "ERROR: could not write output file: " << filename << "\n";
        exit(1);
    }

    if (WRITE_WAVE_COLUMN) {
        out << "wave_id,order_id,route_id\n";
    } else {
        out << "order_id,route_id\n";
    }

    map<string, int> routeCounterPerWave;

    for (const Route& r : routes) {
        int routeNumber = ++routeCounterPerWave[r.wave_id];
        string routeId = makeRouteId(r.wave_id, routeNumber);

        for (int oi : r.orders) {
            const Order& o = data.orders[oi];

            if (WRITE_WAVE_COLUMN) {
                out << o.wave_id << "," << o.order_id << "," << routeId << "\n";
            } else {
                out << o.order_id << "," << routeId << "\n";
            }
        }
    }

    cerr << "Wrote output: " << filename << "\n";
}


// ============================================================
// MAIN
// ============================================================

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    auto startTime = chrono::high_resolution_clock::now();

    cerr << "Reading input files...\n";

    ProblemData data = readDistanceMatrixOnly(DIST_MATRIX_FILE);
    readPickDataIntoProblem(data, PICK_DATA_FILE);

    cerr << "Computing order features...\n";
    computeOrderFeatures(data);

    cerr << "Building greedy regret solution...\n";
    vector<Route> routes = buildFullGreedySolution(data);

    cerr << "Validating solution...\n";
    validateSolution(routes, data);

    double score = totalCost(routes);

    cerr << fixed << setprecision(5);
    cerr << "LOCAL_GREEDY_SCORE: " << score << "\n";
    cerr << "Number of routes: " << routes.size() << "\n";
    cerr << "Number of orders: " << data.orders.size() << "\n";

    writeSubmission(routes, data, OUTPUT_FILE);

    auto endTime = chrono::high_resolution_clock::now();
    double seconds = chrono::duration<double>(endTime - startTime).count();

    cerr << "Runtime_seconds: " << seconds << "\n";
    cerr << "Done.\n";

    return 0;
}