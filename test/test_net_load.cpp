// Tests for network loading (nnue.hpp): the embedded default, runtime overrides, and the
// all-or-nothing size validation. Built WITH embedding; EVALFILE names the embedded file.
//
//   cmake --build build --target test_net_load && ./build/test_net_load
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../nnue.hpp"

namespace fs = std::filesystem;

static int failures = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "FAIL line " << __LINE__ << ": " #cond << std::endl;         \
            failures++;                                                               \
        }                                                                             \
    } while (0)

static std::vector<char> readAll(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::string writeTemp(const std::string& name, const char* data, size_t n) {
    std::string path = (fs::temp_directory_path() / ("test_net_load_" + name)).string();
    std::ofstream(path, std::ios::binary).write(data, (std::streamsize)n);
    return path;
}

static bool aligned64(const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; }

int main() {
    // The file the binary was built with — the reference for "is the embedded copy intact?".
    const std::vector<char> ref = readAll(EVALFILE);
    CHECK(nnueSizeOk(ref.size()));
    if (ref.empty()) { std::cerr << "cannot read " EVALFILE << std::endl; return 1; }

    // --- nothing loaded yet ---------------------------------------------------------------
    CHECK(!nnueLoaded);
    CHECK(nnueWeights == nullptr);

    // --- embedded default -----------------------------------------------------------------
    CHECK(hasEmbeddedNNUE());
    std::string err;
    CHECK(useEmbeddedNNUE(&err));
    CHECK(nnueLoaded);
    CHECK(nnueSource == "embedded");
    CHECK(aligned64(nnueWeights));
    CHECK(nnueOwned == nullptr);   // zero-copy: points straight at the embedded blob
    CHECK((const void*)nnueWeights == (const void*)gEmbeddedNNUEData);
    CHECK(gEmbeddedNNUESize == ref.size());
    CHECK(std::memcmp(nnueWeights, ref.data(), NNUE_PAYLOAD_BYTES) == 0);
    const NNUEWeights* embedded = nnueWeights;

    // Net ids: "nn-" + 12 hex digits, content-based.
    const std::string embeddedId = nnueEmbeddedId();
    CHECK(embeddedId.size() == 15 && embeddedId.rfind("nn-", 0) == 0);
    CHECK(nnueId() == embeddedId);
    CHECK(nnueDescription().find(embeddedId) != std::string::npos);
    CHECK(nnueDescription().find("from embedded") != std::string::npos);

    // --- override from a file ---------------------------------------------------------------
    CHECK(loadNNUE(EVALFILE, &err));
    CHECK(nnueSource == EVALFILE);
    CHECK(nnueOwned != nullptr);
    CHECK(nnueWeights == nnueOwned.get());
    CHECK(aligned64(nnueWeights));
    CHECK(nnueWeights != embedded);
    CHECK(std::memcmp(nnueWeights, ref.data(), NNUE_PAYLOAD_BYTES) == 0);
    CHECK(nnueId() == embeddedId);   // same weights, different origin -> same id
    const NNUEWeights* fromFile = nnueWeights;

    // --- rejected loads leave the active net untouched ----------------------------------------
    err.clear();
    CHECK(!loadNNUE("/nonexistent/dir/net.bin", &err));
    CHECK(err.find("/nonexistent/dir/net.bin") != std::string::npos);
    CHECK(nnueWeights == fromFile && nnueLoaded && nnueSource == EVALFILE);

    const std::string tooShort = writeTemp("short.bin", ref.data(), NNUE_PAYLOAD_BYTES - 1);
    err.clear();
    CHECK(!loadNNUE(tooShort, &err));
    CHECK(err.find("wrong architecture") != std::string::npos);
    CHECK(nnueWeights == fromFile && nnueSource == EVALFILE);

    std::vector<char> tooLong(ref);
    tooLong.resize(NNUE_PAYLOAD_BYTES + 64, 0);   // e.g. a bigger-hidden-layer net
    const std::string tooLongPath = writeTemp("long.bin", tooLong.data(), tooLong.size());
    CHECK(!loadNNUE(tooLongPath, &err));
    CHECK(nnueWeights == fromFile && nnueSource == EVALFILE);

    const std::string empty = writeTemp("empty.bin", "", 0);
    CHECK(!loadNNUE(empty, &err));
    CHECK(nnueWeights == fromFile);

    // --- trainer padding (0..63 bytes) is accepted ----------------------------------------------
    for (size_t pad : {size_t(0), size_t(1), size_t(63)}) {
        std::vector<char> v(ref.begin(), ref.begin() + NNUE_PAYLOAD_BYTES);
        v.resize(NNUE_PAYLOAD_BYTES + pad, 0);
        const std::string p = writeTemp("pad" + std::to_string(pad) + ".bin", v.data(), v.size());
        CHECK(loadNNUE(p, &err));
        CHECK(std::memcmp(nnueWeights, ref.data(), NNUE_PAYLOAD_BYTES) == 0);
        CHECK(nnueId() == embeddedId);   // trainer padding does not change the id
        fs::remove(p);
    }

    // --- one changed weight (first byte, last byte) changes the id -----------------------------
    for (size_t pos : {size_t(0), NNUE_PAYLOAD_BYTES - 1}) {
        std::vector<char> v(ref.begin(), ref.begin() + NNUE_PAYLOAD_BYTES);
        v[pos] ^= 1;
        const std::string p = writeTemp("flip.bin", v.data(), v.size());
        CHECK(loadNNUE(p, &err));
        CHECK(nnueId() != embeddedId);
        CHECK(nnueId().size() == 15);
        fs::remove(p);
    }

    // --- back to the embedded net releases the heap copy ----------------------------------------
    CHECK(useEmbeddedNNUE(&err));
    CHECK(nnueWeights == embedded);
    CHECK(nnueOwned == nullptr);
    CHECK(nnueSource == "embedded");

    fs::remove(tooShort);
    fs::remove(tooLongPath);
    fs::remove(empty);

    if (failures) { std::cerr << failures << " check(s) failed" << std::endl; return 1; }
    std::cout << "test_net_load: all checks passed" << std::endl;
    return 0;
}
