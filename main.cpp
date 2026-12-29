#include <iostream>
#include <string>
#include "uci.cpp"
#include "bench.cpp"

using namespace std;

int main(int argc, char* argv[]) {
    bool datagen = false;
    bool bench = false;
    int benchDepth = 10;
    string nnuePath;
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "datagen") {
            datagen = true;
        } else if (arg == "bench") {
            bench = true;
            // optional depth: `bench 12`
            if (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0])) benchDepth = stoi(argv[++i]);
        } else if (arg == "--nnue" && i + 1 < argc) {
            nnuePath = argv[++i];
        }
    }
    initLMR();  // must run once, single-threaded, before any Search worker threads spawn

    // Pick the network before any Board exists, so each Board builds its accumulator on
    // construction. --nnue <path> overrides the embedded default; a bad path is fatal.
    // A build without an embedded net (NNUE_EMBEDDING_OFF) starts empty and waits for
    // `setoption name NNUEPath`, as it always has.
    string nnueErr;
    if (!nnuePath.empty() ? !loadNNUE(nnuePath, &nnueErr)
                          : (hasEmbeddedNNUE() && !useEmbeddedNNUE(&nnueErr))) {
        cerr << "Error: NNUE: " << nnueErr << endl;
        return 1;
    }

    if (bench) return runBench(benchDepth);
    auto* uci = new Uci(datagen);
    string msg;
    while (getline(cin, msg)) {
        uci->handle(msg);
    }
}
