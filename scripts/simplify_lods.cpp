#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Id = uint32_t;
constexpr Id invalid = std::numeric_limits<Id>::max();

struct Vec {
    double x = 0, y = 0, z = 0;
    Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double s) const { return {x * s, y * s, z * s}; }
};

double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double norm2(Vec a) { return dot(a, a); }
Vec floatPoint(Vec p) { return {float(p.x), float(p.y), float(p.z)}; }

struct Quadric {
    // Upper triangle of the symmetric homogeneous plane-error matrix.
    double xx = 0, xy = 0, xz = 0, xw = 0, yy = 0, yz = 0, yw = 0, zz = 0, zw = 0, ww = 0;

    static Quadric plane(Vec n, Vec p, double w) {
        const double a = n.x, b = n.y, c = n.z, d = -dot(n, p);
        return {w*a*a, w*a*b, w*a*c, w*a*d, w*b*b, w*b*c, w*b*d, w*c*c, w*c*d, w*d*d};
    }

    Quadric operator+(const Quadric& b) const {
        return {xx+b.xx, xy+b.xy, xz+b.xz, xw+b.xw, yy+b.yy,
                yz+b.yz, yw+b.yw, zz+b.zz, zw+b.zw, ww+b.ww};
    }

    double error(Vec p) const {
        const auto [x, y, z] = p;
        return std::max(0.0, x*(xx*x + 2*(xy*y + xz*z + xw)) +
                             y*(yy*y + 2*(yz*z + yw)) + z*(zz*z + 2*zw) + ww);
    }

    bool optimal(Vec& p) const {
        double m[3][4] = {{xx, xy, xz, -xw}, {xy, yy, yz, -yw}, {xz, yz, zz, -zw}};
        const double tolerance = std::max({xx, yy, zz}) * 1e-12;
        for (int i = 0; i < 3; ++i) {
            int pivot = i;
            for (int j = i + 1; j < 3; ++j)
                if (std::abs(m[j][i]) > std::abs(m[pivot][i])) pivot = j;
            if (std::abs(m[pivot][i]) <= tolerance) return false;
            if (pivot != i) std::swap(m[i], m[pivot]);
            for (int j = i + 1; j < 3; ++j) {
                const double s = m[j][i] / m[i][i];
                for (int k = i + 1; k < 4; ++k) m[j][k] -= s * m[i][k];
            }
        }
        const double z = m[2][3] / m[2][2], y = (m[1][3] - m[1][2]*z) / m[1][1];
        p = {(m[0][3] - m[0][1]*y - m[0][2]*z) / m[0][0], y, z};
        return true;
    }
};

struct Vertex {
    Vec p;
    Quadric q;
    std::vector<Id> faces;
    Id version = 0;
    bool alive = true, boundary = false, singular = false, fixed = false;
};

struct Face {
    std::array<Id, 3> v;
    Vec areaNormal;
    double quality2;
    bool alive = true;
};

struct Mesh {
    std::vector<Vertex> verts;
    std::vector<Face> faces;
    Id faceCount = 0;
    Vec lo, hi;

    Vec normal(const std::array<Id, 3>& ids) const {
        return cross(verts[ids[1]].p - verts[ids[0]].p, verts[ids[2]].p - verts[ids[0]].p);
    }
};

double quality2(Vec a, Vec b, Vec c, Vec n) {
    const double longest2 = std::max({norm2(b - a), norm2(c - b), norm2(a - c)});
    return norm2(n) / (longest2 * longest2);
}

uint32_t u32(const unsigned char* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

float f32(const unsigned char* p) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto bits = u32(p);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint64_t edgeKey(Id a, Id b) { return (uint64_t(std::min(a, b)) << 32) | std::max(a, b); }
Id edgeA(uint64_t key) { return Id(key >> 32); }
Id edgeB(uint64_t key) { return Id(key); }

struct TripleHash {
    template<class T> size_t operator()(const std::array<T, 3>& p) const {
        size_t h = 0;
        for (T x : p) h ^= std::hash<T>{}(x) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

Id stlCount(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    unsigned char header[84];
    if (!in.read(reinterpret_cast<char*>(header), sizeof(header)))
        throw std::runtime_error("truncated STL header");
    const Id count = u32(header + 80);
    if (!count || count >= invalid / 3 || fs::file_size(path) != 84 + 50ull * count)
        throw std::runtime_error("invalid binary STL size");
    return count;
}

Mesh readStl(const fs::path& path, Id count) {
    Mesh m;
    m.verts.reserve(count / 2);
    m.faces.reserve(count);
    std::ifstream in(path, std::ios::binary);
    in.seekg(84);
    std::vector<unsigned char> data(size_t(count) * 50);
    if (!in.read(reinterpret_cast<char*>(data.data()), data.size()))
        throw std::runtime_error("truncated STL records");
    std::unordered_map<std::array<int64_t, 3>, Id, TripleHash> weld;
    std::unordered_set<std::array<Id, 3>, TripleHash> unique;
    weld.reserve(count / 2);
    unique.reserve(count);
    for (Id i = 0; i < count; ++i) {
        std::array<Vec, 3> raw;
        for (int j = 0; j < 3; ++j) {
            const auto* p = data.data() + size_t(i)*50 + 12 + j*12;
            raw[j] = {f32(p), f32(p + 4), f32(p + 8)};
        }
        if (norm2(cross(raw[1] - raw[0], raw[2] - raw[0])) == 0) continue;
        std::array<Id, 3> ids;
        for (int j = 0; j < 3; ++j) {
            const Vec v = raw[j];
            std::array<int64_t, 3> key;
            const std::array<double, 3> meters{v.x, v.y, v.z};
            for (int axis = 0; axis < 3; ++axis) {
                const double scaled = meters[axis] * 1e5;
                if (!std::isfinite(scaled) || std::abs(scaled) >= 0x1p63)
                    throw std::runtime_error("invalid STL vertex");
                key[axis] = std::llround(scaled);
            }
            auto [it, added] = weld.try_emplace(key, Id(m.verts.size()));
            if (added) m.verts.emplace_back().p = v;
            ids[j] = it->second;
        }
        auto key = ids;
        std::sort(key.begin(), key.end());
        if (key[0] == key[1] || key[1] == key[2]) continue;
        const Vec n = m.normal(ids);
        if (norm2(n) == 0 || !unique.insert(key).second) continue;
        const auto p = [&](int j) { return m.verts[ids[j]].p; };
        const Id f = Id(m.faces.size());
        m.faces.push_back({ids, n, quality2(p(0), p(1), p(2), n)});
        for (Id v : ids) m.verts[v].faces.push_back(f);
    }
    m.faceCount = Id(m.faces.size());
    if (!m.faceCount) throw std::runtime_error("empty welded mesh");

    const auto coord = [&](Id v, int axis) {
        const auto p = m.verts[v].p;
        return axis == 0 ? p.x : axis == 1 ? p.y : p.z;
    };
    std::array<Id, 6> extrema;
    extrema.fill(m.faces.front().v.front());
    for (Id i = 0; i < m.verts.size(); ++i) {
        if (m.verts[i].faces.empty()) {
            m.verts[i].alive = false;
            continue;
        }
        for (int axis = 0; axis < 3; ++axis) {
            if (coord(i, axis) < coord(extrema[axis], axis)) extrema[axis] = i;
            if (coord(i, axis) > coord(extrema[axis + 3], axis)) extrema[axis + 3] = i;
        }
    }
    for (Id v : extrema) m.verts[v].fixed = true;
    m.lo = {coord(extrema[0], 0), coord(extrema[1], 1), coord(extrema[2], 2)};
    m.hi = {coord(extrema[3], 0), coord(extrema[4], 1), coord(extrema[5], 2)};
    return m;
}

class Simplifier {
    struct Edge {
        Id face, count = 1;
    };
    struct Candidate {
        double cost;
        Vec p;
        Id a, b, va, vb;
        Id fallback;
        bool operator<(const Candidate& other) const {
            if (cost != other.cost) return cost > other.cost;
            if (a != other.a) return a > other.a;
            return b > other.b;
        }
    };

    Mesh& m;
    std::priority_queue<Candidate> queue;
    std::unordered_map<uint64_t, Id> deferred;
    Id ticket = 0;
    std::vector<Id> neighborsA, neighborsB, opposite, adjacent, retry;

    bool allowed(Vec p, Vec a, Vec b) const {
        if (!(p.x >= m.lo.x && p.x <= m.hi.x && p.y >= m.lo.y && p.y <= m.hi.y &&
              p.z >= m.lo.z && p.z <= m.hi.z)) return false;
        const Vec ab = b - a;
        const double length2 = norm2(ab);
        const double t = length2 ? std::clamp(dot(p - a, ab) / length2, 0.0, 1.0) : 0;
        return norm2(p - (a + ab*t)) <= length2 * (0.25 * 0.25);
    }

    void gather(Id a, std::vector<Id>& neighbors) const {
        neighbors.clear();
        for (Id f : m.verts[a].faces)
            for (Id v : m.faces[f].v)
                if (a != v) neighbors.push_back(v);
        std::sort(neighbors.begin(), neighbors.end());
        neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    }

    Id edgeFaces(Id a, Id b) const {
        Id n = 0;
        for (Id f : m.verts[a].faces)
            n += contains(m.faces[f], b);
        return n;
    }

    static bool contains(const Face& f, Id v) {
        return f.v[0] == v || f.v[1] == v || f.v[2] == v;
    }

    bool topology(Id a, Id b, Id& removed) {
        opposite.clear();
        for (Id f : m.verts[a].faces) {
            const auto& face = m.faces[f];
            if (!contains(face, b)) continue;
            for (Id v : face.v)
                if (v != a && v != b) opposite.push_back(v);
        }
        const auto& x = m.verts[a];
        const auto& y = m.verts[b];
        removed = Id(opposite.size());
        if (!removed || (removed != 1 && x.boundary && y.boundary) ||
            (removed <= 2 && x.singular && y.singular) ||
            (removed > 2 && (x.boundary || y.boundary))) return false;
        const auto inEdgeLink = [&](Id v) {
            return std::find(opposite.begin(), opposite.end(), v) != opposite.end();
        };

        // The common link must be exactly the edge link, including its edges.
        gather(a, neighborsA);
        gather(b, neighborsB);
        size_t i = 0, j = 0;
        while (i < neighborsA.size() && j < neighborsB.size()) {
            if (neighborsA[i] < neighborsB[j]) ++i;
            else if (neighborsB[j] < neighborsA[i]) ++j;
            else {
                const Id v = neighborsA[i++];
                ++j;
                if (!inEdgeLink(v)) return false;
            }
        }
        // Shrink a seam only when merging its neighboring edges preserves their degree.
        if (removed != 2)
            for (Id v : opposite)
                if (edgeFaces(a, v) != 2 && edgeFaces(b, v) != 2) return false;
        if (removed == 1) return true;
        for (Id f : m.verts[a].faces) {
            const auto& v = m.faces[f].v;
            const int i = v[0] == a ? 0 : v[1] == a ? 1 : 2;
            const Id u = v[(i + 1) % 3], w = v[(i + 2) % 3];
            if (!inEdgeLink(u) || !inEdgeLink(w)) continue;
            for (Id g : m.verts[b].faces)
                if (contains(m.faces[g], u) && contains(m.faces[g], w)) return false;
        }
        return true;
    }

    bool shape(Id a, Id b, Vec p) const {
        const auto pos = [&](Id v) { return v == a || v == b ? p : m.verts[v].p; };
        for (Id v : {a, b}) {
            for (Id f : m.verts[v].faces) {
                const auto& old = m.faces[f];
                if (contains(old, v == a ? b : a)) continue;
                const Vec x = pos(old.v[0]), y = pos(old.v[1]), z = pos(old.v[2]);
                const Vec n = cross(y - x, z - x);
                const double nn = norm2(n), d = dot(old.areaNormal, n);
                if (!(nn > 0) || d <= 0 || d*d < 0.0625 * norm2(old.areaNormal) * nn ||
                    quality2(x, y, z, n) < std::min(1e-6, old.quality2)) return false;
            }
        }
        return true;
    }

    bool candidate(Id a, Id b, bool checkShape, Candidate& out) const {
        const auto& x = m.verts[a];
        const auto& y = m.verts[b];
        const bool holdX = x.fixed || (x.boundary && !y.boundary) || (x.singular && !y.singular);
        const bool holdY = y.fixed || (y.boundary && !x.boundary) || (y.singular && !x.singular);
        if (holdX && holdY) return false;
        const auto q = x.q + y.q;
        out = {std::numeric_limits<double>::infinity(), {}, a, b, x.version, y.version, 0};
        const auto offer = [&](Vec p) {
            const double cost = q.error(p);
            if (cost < out.cost && (!checkShape || shape(a, b, p))) {
                out.cost = cost;
                out.p = p;
            }
        };
        if (holdX || holdY) {
            offer(holdX ? x.p : y.p);
        } else {
            Vec optimal;
            if (q.optimal(optimal)) {
                optimal = floatPoint(optimal);
                if (allowed(optimal, x.p, y.p)) offer(optimal);
            }
            offer(x.p);
            offer(y.p);
            offer(floatPoint((x.p + y.p)*0.5));
        }
        return std::isfinite(out.cost);
    }

    void enqueue(Id a, Id b) {
        if (a > b) std::swap(a, b);
        Candidate c;
        if (candidate(a, b, false, c)) queue.push(c);
    }

    void collapse(const Candidate& c, Id removed) {
        auto& x = m.verts[c.a];
        auto& y = m.verts[c.b];
        adjacent = neighborsA;
        adjacent.insert(adjacent.end(), neighborsB.begin(), neighborsB.end());
        std::sort(adjacent.begin(), adjacent.end());
        adjacent.erase(std::unique(adjacent.begin(), adjacent.end()), adjacent.end());

        x.p = c.p;
        x.q = x.q + y.q;
        x.fixed |= y.fixed;
        x.boundary |= y.boundary;
        x.singular |= y.singular;
        ++x.version;
        y.alive = false;
        const auto refresh = [&](Face& f) {
            f.areaNormal = m.normal(f.v);
            f.quality2 = quality2(m.verts[f.v[0]].p, m.verts[f.v[1]].p, m.verts[f.v[2]].p, f.areaNormal);
        };
        const auto eraseFace = [&](Id f) {
            auto& face = m.faces[f];
            face.alive = false;
            for (Id v : face.v) {
                if (v == c.a || v == c.b) continue;
                auto& ring = m.verts[v].faces;
                *std::find(ring.begin(), ring.end(), f) = ring.back();
                ring.pop_back();
            }
        };
        auto& ring = x.faces;
        ring.erase(std::remove_if(ring.begin(), ring.end(), [&](Id f) {
            auto& face = m.faces[f];
            if (contains(face, c.b)) {
                eraseFace(f);
                return true;
            }
            refresh(face);
            return false;
        }), ring.end());
        for (Id f : y.faces) {
            auto& face = m.faces[f];
            if (!face.alive) continue;
            for (Id& v : face.v)
                if (v == c.b) v = c.a;
            refresh(face);
            ring.push_back(f);
        }
        y.faces.clear();
        m.faceCount -= removed;

        // Only endpoint quadrics change. Retry rejected edges whose one-ring changed.
        for (Id v : adjacent) {
            deferred.erase(edgeKey(c.a, v));
            deferred.erase(edgeKey(c.b, v));
        }
        gather(c.a, retry);
        for (Id v : retry) enqueue(c.a, v);
        if (!deferred.empty()) {
            for (Id v : adjacent) {
                if (v == c.a || v == c.b) continue;
                gather(v, retry);
                for (Id w : retry)
                    if (deferred.erase(edgeKey(v, w))) enqueue(v, w);
            }
        }
    }

public:
    explicit Simplifier(Mesh& mesh) : m(mesh) {
        std::unordered_map<uint64_t, Edge> edges;
        edges.reserve(m.faces.size() * 3 / 2);
        for (Id f = 0; f < m.faces.size(); ++f) {
            const auto& face = m.faces[f];
            const double area2 = std::sqrt(norm2(face.areaNormal));
            const auto q = Quadric::plane(face.areaNormal*(1 / area2), m.verts[face.v[0]].p, area2*0.5);
            for (int i = 0; i < 3; ++i) {
                const Id a = face.v[i], b = face.v[(i + 1) % 3];
                m.verts[a].q = m.verts[a].q + q;
                auto [it, added] = edges.try_emplace(edgeKey(a, b), Edge{f});
                if (!added) ++it->second.count;
            }
        }
        struct EdgeDegrees { Id boundary = 0, singular = 0, min = invalid, max = 0; };
        std::vector<EdgeDegrees> degrees(m.verts.size());
        for (const auto& [key, edge] : edges) {
            auto& a = m.verts[edgeA(key)];
            auto& b = m.verts[edgeB(key)];
            if (edge.count == 1) {
                ++degrees[edgeA(key)].boundary;
                ++degrees[edgeB(key)].boundary;
                const Vec face = m.faces[edge.face].areaNormal;
                const Vec n = cross(b.p - a.p, face);
                const auto q = Quadric::plane(n*(1 / std::sqrt(norm2(n))), a.p, 50 * std::sqrt(norm2(face)));
                a.q = a.q + q;
                b.q = b.q + q;
            } else if (edge.count > 2) {
                for (Id v : {edgeA(key), edgeB(key)}) {
                    auto& d = degrees[v];
                    ++d.singular;
                    d.min = std::min(d.min, edge.count);
                    d.max = std::max(d.max, edge.count);
                }
            }
        }
        for (Id i = 0; i < m.verts.size(); ++i) {
            auto& v = m.verts[i];
            const auto& d = degrees[i];
            v.boundary = d.boundary != 0;
            v.singular = d.singular != 0;
            v.fixed |= (v.boundary && d.boundary != 2) ||
                       (v.singular && (d.singular != 2 || d.min != d.max || v.boundary));
        }
        for (const auto& [key, edge] : edges) enqueue(edgeA(key), edgeB(key));
    }

    Id reduce(Id target) {
        while (m.faceCount > target && !queue.empty()) {
            const auto c = queue.top();
            queue.pop();
            const auto& x = m.verts[c.a];
            const auto& y = m.verts[c.b];
            if (!x.alive || !y.alive || x.version != c.va || y.version != c.vb) continue;
            const uint64_t key = edgeKey(c.a, c.b);
            if (c.fallback) {
                const auto it = deferred.find(key);
                if (it == deferred.end() || it->second != c.fallback) continue;
            }
            Id removed;
            if (!topology(c.a, c.b, removed)) {
                deferred[key] = 0;
                continue;
            }
            if (shape(c.a, c.b, c.p)) {
                collapse(c, removed);
            } else {
                Candidate next;
                if (!c.fallback && candidate(c.a, c.b, true, next)) {
                    deferred[key] = next.fallback = ++ticket;
                    queue.push(next);
                } else {
                    deferred[key] = 0;
                }
            }
        }
        return m.faceCount;
    }
};

struct Indexed {
    std::vector<Vec> positions, normals;
    std::vector<uint16_t> indices;

    uint16_t add(Vec p) {
        if (positions.size() == 65535) throw std::runtime_error("Uint16 vertex limit exceeded");
        positions.push_back(p);
        return uint16_t(positions.size() - 1);
    }
};

Indexed indexMesh(const Mesh& m, bool smooth) {
    Indexed out;
    out.indices.reserve(m.faceCount * 3);
    if (!smooth) {
        std::vector<Id> index(m.verts.size(), invalid);
        for (const auto& f : m.faces) {
            if (!f.alive) continue;
            for (Id v : f.v) {
                if (index[v] == invalid) index[v] = out.add(m.verts[v].p);
                out.indices.push_back(uint16_t(index[v]));
            }
        }
        return out;
    }

    struct CornerEdge {
        uint64_t edge;
        Id a, b;
    };
    std::vector<Id> verts, parent(m.faceCount * 3);
    std::vector<Vec> areas, units;
    std::vector<CornerEdge> edges;
    verts.reserve(parent.size());
    edges.reserve(parent.size());
    areas.reserve(m.faceCount);
    units.reserve(m.faceCount);
    std::iota(parent.begin(), parent.end(), Id{0});
    const auto root = [&](Id a) {
        while (a != parent[a]) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };
    for (const auto& f : m.faces) {
        if (!f.alive) continue;
        const Id base = Id(verts.size());
        areas.push_back(f.areaNormal);
        units.push_back(f.areaNormal*(1 / std::sqrt(norm2(f.areaNormal))));
        for (int i = 0; i < 3; ++i) {
            const Id j = (i + 1) % 3, a = f.v[i], b = f.v[j];
            verts.push_back(a);
            edges.push_back({edgeKey(a, b), base + (a < b ? i : j), base + (a < b ? j : i)});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const auto& a, const auto& b) {
        return a.edge != b.edge ? a.edge < b.edge : a.a < b.a;
    });
    const double crease = std::cos(42 * std::acos(-1.0) / 180);
    for (size_t i = 0; i < edges.size(); ++i) {
        const auto& a = edges[i];
        for (size_t j = i + 1; j < edges.size() && edges[j].edge == a.edge; ++j) {
            const auto& b = edges[j];
            if (dot(units[a.a / 3], units[b.a / 3]) < crease) continue;
            parent[root(b.a)] = root(a.a);
            parent[root(b.b)] = root(a.b);
        }
    }
    std::vector<Vec> sums(parent.size());
    std::vector<Id> index(parent.size(), invalid);
    for (Id i = 0; i < parent.size(); ++i) {
        const Id r = root(i);
        sums[r] = sums[r] + areas[i / 3];
    }
    for (Id i = 0; i < parent.size(); ++i) {
        const Id r = root(i);
        if (index[r] == invalid) {
            const double length = std::sqrt(norm2(sums[r]));
            if (!(length > 0) || !std::isfinite(length)) throw std::runtime_error("invalid crease normal");
            index[r] = out.add(m.verts[verts[i]].p);
            out.normals.push_back(sums[r]*(1 / length));
        }
        out.indices.push_back(uint16_t(index[r]));
    }
    return out;
}

class BinaryPack {
    std::ofstream out;
    uint64_t offset = 0;
    std::vector<char> chunk;

    void append(uint32_t bits, int bytes) {
        for (int i = 0; i < bytes; ++i) chunk.push_back(char((bits >> (i*8)) & 0xff));
    }

    uint64_t write() {
        while (chunk.size() % 4) chunk.push_back(0);
        if (!out.write(chunk.data(), chunk.size())) throw std::runtime_error("cannot write binary pack");
        const auto start = offset;
        offset += chunk.size();
        chunk.clear();
        return start;
    }

public:
    explicit BinaryPack(const fs::path& path) : out(path, std::ios::binary) {
        out.exceptions(std::ios::badbit | std::ios::failbit);
    }

    uint64_t vecs(const std::vector<Vec>& values) {
        chunk.reserve(values.size() * 12);
        for (auto [x, y, z] : values) {
            for (float f : {float(x), float(y), float(z)}) {
                uint32_t bits;
                std::memcpy(&bits, &f, sizeof(f));
                append(bits, 4);
            }
        }
        return write();
    }

    uint64_t indices(const std::vector<uint16_t>& values) {
        chunk.reserve((values.size() * 2 + 3) & ~size_t{3});
        for (uint16_t i : values) append(i, 2);
        return write();
    }

    void close() { out.close(); }
};

struct Budget {
    Id target, floor;
};

struct Input {
    fs::path path;
    std::string name;
    Id orig;
    Budget render, shadow;
};

bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

Input input(const fs::path& path) {
    const auto name = path.filename().string();
    const Id n = stlCount(path);
    const auto cap = [&](Id target) { return Budget{std::min(n, target), std::min(n, target)}; };
    const auto scaled = [&](Id percent, Id floor, Id ceiling) {
        return Budget{std::min(n, std::clamp(Id((uint64_t(n)*percent + 50) / 100), floor, ceiling)),
                      std::min(n, floor)};
    };
    Input in{path, name, n, scaled(35, 600, 3500), scaled(8, 120, 500)};
    const auto set = [&](Id r, Id s) { in.render = cap(r); in.shadow = cap(s); };
    if (name == "torso_link_rev_1_0.STL") set(9000, 1100);
    else if (name == "pelvis_contour_link.STL") set(6500, 800);
    else if (name == "head_link.STL") set(5500, 700);
    else if (name == "pelvis.STL") set(4000, 550);
    else if (endsWith(name, "_hand_palm_link.STL")) set(4200, 550);
    else if (name.find("_hand_") != std::string::npos && endsWith(name, "_link.STL")) set(1800, 260);
    else if (endsWith(name, "_knee_link.STL")) set(4000, 600);
    else if (endsWith(name, "_ankle_roll_link.STL")) set(2600, 420);
    else if (name == "waist_yaw_link_rev_1_0.STL") in.render = cap(2600);
    return in;
}

void balance(std::vector<Input>& files, Budget Input::*lod, Id limit) {
    Id total = 0, floor = 0;
    for (const auto& file : files) {
        total += (file.*lod).target;
        floor += (file.*lod).floor;
    }
    if (total <= limit) return;
    if (floor > limit) throw std::runtime_error("fixed LOD budgets exceed total limit");
    // Scale only the fallback headroom. Named budgets and small-mesh floors stay intact.
    for (auto& file : files) {
        auto& b = file.*lod;
        b.target = b.floor + Id(uint64_t(b.target - b.floor)*(limit - floor) / (total - floor));
    }
}

struct Entry {
    uint64_t renderPos, renderNorm, renderIdx, shadowPos, shadowIdx;
    size_t renderVerts, renderIndices, shadowVerts, shadowIndices;
};

Entry packMesh(const Input& file, BinaryPack& pack) {
    Mesh m = readStl(file.path, file.orig);
    Simplifier simplify(m);
    const auto reduce = [&](const char* lod, Id target) {
        const Id count = simplify.reduce(target);
        if (count > target)
            std::cerr << file.name << ' ' << lod << ": stopped at " << count
                      << " triangles (target " << target << ", no valid collapses)\n";
    };
    reduce("render", file.render.target);
    const Indexed render = indexMesh(m, true);
    reduce("shadow", file.shadow.target);
    const Indexed shadow = indexMesh(m, false);
    return {pack.vecs(render.positions), pack.vecs(render.normals), pack.indices(render.indices),
            pack.vecs(shadow.positions), pack.indices(shadow.indices),
            render.positions.size(), render.indices.size(), shadow.positions.size(), shadow.indices.size()};
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: simplify_lods MESH_DIR PACK_BIN PACK_JSON");
        std::vector<Input> files;
        for (const auto& dir : fs::directory_iterator(argv[1])) {
            const auto& path = dir.path();
            if (path.extension() != ".STL") continue;
            try {
                files.push_back(input(path));
            } catch (const std::exception& e) {
                throw std::runtime_error(path.filename().string() + ": " + e.what());
            }
        }
        if (files.size() != 49) throw std::runtime_error("expected 49 Unitree G1 STL meshes");
        std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
        balance(files, &Input::render, 95000);
        // Leave room for meshes that exhaust their topology-safe collapses.
        balance(files, &Input::shadow, 17750);

        BinaryPack pack(argv[2]);
        std::vector<Entry> entries;
        size_t renderTotal = 0, shadowTotal = 0;
        for (const auto& file : files) {
            try {
                const auto e = packMesh(file, pack);
                entries.push_back(e);
                renderTotal += e.renderIndices / 3;
                shadowTotal += e.shadowIndices / 3;
            } catch (const std::exception& e) {
                throw std::runtime_error(file.name + ": " + e.what());
            }
        }
        pack.close();
        std::ofstream json(argv[3]);
        json.exceptions(std::ios::badbit | std::ios::failbit);
        json << "{\n  \"version\": 1,\n  \"totalRenderTris\": " << renderTotal
             << ",\n  \"totalShadowTris\": " << shadowTotal << ",\n  \"meshes\": {\n";
        for (size_t i = 0; i < files.size(); ++i) {
            const auto& e = entries[i];
            const auto& f = files[i];
            if (f.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
                != std::string::npos) throw std::runtime_error("invalid mesh filename");
            json << "    \"" << f.name << "\": {\n"
                 << "      \"origTris\": " << f.orig << ",\n"
                 << "      \"renderVertCount\": " << e.renderVerts << ",\n"
                 << "      \"renderIdxCount\": " << e.renderIndices << ",\n"
                 << "      \"renderPosOff\": " << e.renderPos << ",\n"
                 << "      \"renderNormOff\": " << e.renderNorm << ",\n"
                 << "      \"renderIdxOff\": " << e.renderIdx << ",\n"
                 << "      \"shadowVertCount\": " << e.shadowVerts << ",\n"
                 << "      \"shadowIdxCount\": " << e.shadowIndices << ",\n"
                 << "      \"shadowPosOff\": " << e.shadowPos << ",\n"
                 << "      \"shadowIdxOff\": " << e.shadowIdx << "\n"
                 << (i + 1 < files.size() ? "    },\n" : "    }\n");
        }
        json << "  }\n}\n";
        json.close();
    } catch (const std::exception& e) {
        std::cerr << "simplify_lods: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
