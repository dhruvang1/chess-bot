#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <vector>
#include <array>
#include <chrono>
#include <unistd.h>
#include "search.cpp"
#include "threadpool.cpp"

using namespace std;

class Uci {

    private:
    Board board;
    SearchThreadPool pool;
    int maxDepth = 64;
    int moves = 0;
    bool fromFen = false;
    bool chess960 = false;
    bool datagen = false;
    bool nnueAnnounced = false;   // `info string NNUE evaluation using ...` printed for the active net
    ofstream datagenFile;
    int gameCount = 0;
    string openingFen;
    static inline vector<string> openingsWhite{"e2e4", "d2d4", "c2c4"};
    static inline unordered_map<string, vector<string>> openingsBlack;

    // Stockfish-style: say which net is evaluating, once per (re)load, at the first isready/go.
    void announceNnue() {
        if (nnueAnnounced || !nnueLoaded) return;
        nnueAnnounced = true;
        cout << "info string NNUE evaluation using " << nnueDescription() << endl;
    }

    vector<string> tokenize(const string &msg) {
        stringstream ss(msg);
        vector<string> tokens;
        string word;
        while (ss >> word) {
            tokens.push_back(word);
        }
        return tokens;
    }

    inline bool isManual() {
        auto isManual = getenv("manual");
        return isManual != nullptr && strcmp(isManual, "1") == 0;
    }

    public:
    // The network must already be selected (main.cpp) so `board` builds its accumulator.
    Uci(bool datagen = false) : datagen(datagen) {
        srand(time(NULL));
        if (datagen) {
            auto ts = chrono::duration_cast<chrono::seconds>(chrono::system_clock::now().time_since_epoch()).count();
            string filename = "datagen_" + to_string(ts) + "_" + to_string(getpid()) + ".txt";
            datagenFile.open(filename, ios::app);
        }

        openingsBlack["e2e4"] = vector<string>{"e7e5", "c7c5"};
        openingsBlack["d2d4"] = vector<string>{"d7d5"};
        openingsBlack["c2c4"] = vector<string>{"e7e5"};

        // nf3 opening
        openingsBlack["g1f3"] = vector<string>{"d7d5"};
        // nc3 opening
        openingsBlack["b1c3"] = vector<string>{"d7d5", "e7e5"};
    }

    void handle(const string &msg) {
        vector<string> tokens = tokenize(msg);
        if (tokens.empty()) return;  // blank line -- tokens[0] below would be UB

        if (msg == "quit") {
            if (datagen) datagenFile.flush();
            exit(0);
        }
        else if (msg == "uci") {
            cout << "id name simple-bot" << endl;
            cout << "id author Dhruvang" << endl;
            cout << "option name MaxDepth type spin default 64 min 1 max 64" << endl;
            cout << "option name Hash type spin default " << DEFAULT_HASH_MB << " min 1 max 65536" << endl;
            cout << "option name Threads type spin default 1 min 1 max 128" << endl;
            // Default is the embedded net's id (Stockfish prints its EvalFile name the same way).
            cout << "option name NNUEPath type string default "
                 << (nnueEmbeddedId().empty() ? "<empty>" : nnueEmbeddedId()) << endl;
            cout << "option name UCI_Chess960 type check default false" << endl;
            cout << "uciok" << endl;
        } else if (msg == "isready") {
            announceNnue();
            cout << "readyok" << endl;
        } else if (tokens[0] == "setoption") {
            // setoption name <Name> value <Value>
            if (tokens.size() >= 5 && tokens[1] == "name" && tokens[3] == "value") {
                if (tokens[2] == "MaxDepth") {
                    maxDepth = stoi(tokens[4]);
                    pool.setMaxDepth(maxDepth);
                } else if (tokens[2] == "Hash") {
                    Search::resizeTT(stoi(tokens[4]));
                } else if (tokens[2] == "Threads") {
                    pool.setThreads(stoi(tokens[4]));
                } else if (tokens[2] == "UCI_Chess960") {
                    chess960 = (tokens[4] == "true");
                    board.setChess960(chess960);
                } else if (tokens[2] == "NNUEPath") {
                    // join remaining tokens to support paths with spaces
                    string path;
                    for (int i = 4; i < (int)tokens.size(); i++) {
                        if (i > 4) path += " ";
                        path += tokens[i];
                    }
                    // <empty>, a blank path, or the advertised default (the embedded net's id) → embedded net.
                    string err;
                    bool toEmbedded = path.empty() || path == "<empty>" || (hasEmbeddedNNUE() && path == nnueEmbeddedId());
                    bool ok = toEmbedded ? useEmbeddedNNUE(&err) : loadNNUE(path, &err);
                    if (!ok) {
                        // The previously active net stays in place.
                        cout << "info string NNUE error: " << err << endl;
                    } else {
                        board.rebuildAccumulator();
                        nnueAnnounced = false;
                        announceNnue();
                    }
                }
            }
        } else if (msg == "ucinewgame") {
            board = Board();
            board.setChess960(chess960); // UCI_Chess960 persists across ucinewgame
            pool.newGame();
            pool.setMaxDepth(maxDepth);
            moves = 0;
            fromFen = false;
            openingFen = "";
            if (datagen) {
                gameCount++;
                datagenFile << "GAME " << gameCount << "\n";
                datagenFile.flush();
            }
        } else if(tokens[0] == "position") {
            if (tokens[1] == "fen") {
                fromFen = true;
                // collect FEN fields (up to 6 tokens) then optional "moves"
                int movesIdx = tokens.size();
                for (int i = 2; i < (int)tokens.size(); i++) {
                    if (tokens[i] == "moves") { movesIdx = i; break; }
                }
                string fenStr;
                for (int i = 2; i < movesIdx; i++) {
                    if (i > 2) fenStr += ' ';
                    fenStr += tokens[i];
                }
                board.setupFromFen(fenStr);
                moves = 0;
                if (datagen && openingFen.empty()) {
                    openingFen = fenStr;
                    datagenFile << "OPENING " << fenStr << "\n";
                }
                for (int i = movesIdx + 1; i < (int)tokens.size(); i++) {
                    if (tokens[i] == "null") {
                        board.processNullMove();
                    } else {
                        board.processMove(tokens[i]);
                    }
                    moves++;
                }
            } else if (tokens[1] == "startpos") {
                fromFen = false;
                if (tokens.size() > 3) {
                    // compare positions and process the new move
                    for(int i = moves + 3; i < (int)tokens.size() ; i++) {
                        if (tokens[i] == "null") {
                            board.processNullMove();
                        } else{
                            board.processMove(tokens[i]);
                        }
                        moves++;
                    }
                }
            } else {
                // debug condition to process new moves
                fromFen = true;
                for(int i=1;i<(int)tokens.size(); i++) {
                    if (tokens[i] == "null") {
                        board.processNullMove();
                    } else{
                        board.processMove(tokens[i]);
                    }
                    moves++;
                }
            }

        } else if (tokens[0] == "go") {
            announceNnue();
            // "go selfplay depth N": engine maintains board state internally,
            // applies bestmove after search, and returns the pre-move FEN for datagen.
            bool isSelfplay = tokens.size() > 1 && tokens[1] == "selfplay";
            int ti = isSelfplay ? 2 : 1;  // token index offset past optional "selfplay"

            string bestMove;
            if (tokens.size() > ti + 1 && tokens[ti] == "depth") {
                bestMove = pool.search(board, stoi(tokens[ti + 1]));
            } else if (tokens.size() > ti + 1 && tokens[ti] == "nodes") {
                bestMove = pool.searchNodes(board, stoll(tokens[ti + 1]));
            } else if (!isSelfplay) {
                int whiteTime = 60 * 1000;
                int blackTime = 60 * 1000;
                int whiteInc = 0;
                int blackInc = 0;

                for (int i = 1; i + 1 < (int)tokens.size(); i++) {
                    if      (tokens[i] == "wtime") whiteTime = stoi(tokens[++i]);
                    else if (tokens[i] == "btime") blackTime = stoi(tokens[++i]);
                    else if (tokens[i] == "winc")  whiteInc  = stoi(tokens[++i]);
                    else if (tokens[i] == "binc")  blackInc  = stoi(tokens[++i]);
                }
                if (!fromFen && !board.hasMoves()) {
                    bestMove = openingsWhite[rand() % openingsWhite.size()];
                } else if (!fromFen && board.moveCount() == 1) {
                    string firstMove = board.getMoveStr(0);
                    if (openingsBlack.find(firstMove) != openingsBlack.end()) {
                        bestMove = openingsBlack[firstMove][rand() % openingsBlack[firstMove].size()];
                    } else {
                        bestMove = pool.search(board, whiteTime, blackTime, whiteInc, blackInc);
                    }
                } else {
                    bestMove = pool.search(board, whiteTime, blackTime, whiteInc, blackInc);
                }
            }

            if (isSelfplay) {
                // capture FEN before applying the move — this is the position Python records
                string posFen = board.getFen();
                board.processMove(bestMove);
                moves++;
                cout << "bestmove " << bestMove << "\n";
                cout << "fen " << posFen << "\n";
            } else {
                if (datagen) {
                    int eval = pool.lastEval();
                    if (board.turn == Board::BLACK) eval = -eval;
                    datagenFile << board.getFen() << " | " << eval << "\n";
                    board.processMove(bestMove);
                    moves++;
                }
                cout << "bestmove " << bestMove << endl;
            }
        } else if (tokens[0] == "undo") {
            if (board.getLastMoveStr() == "null") {
                board.undoNullMove();
            } else {
                board.undoMove();
            }
            moves--;
        } else if (tokens[0] == "eval") {
            if (tokens.size() > 1) {
                Board boardCpy = board;
                for(int i = 1; i < tokens.size();i++) {
                    boardCpy.processMove(tokens[i]);
                    cout << tokens[i] << " " << boardCpy.getBoardEval() << endl;
                }
            } else {
                cout << board.getBoardEval() << endl;
            }
        } else if (tokens[0] == "legal" || tokens[0] == "pseudolegal") {
            bool filterIllegal = (tokens[0] == "legal");
            MoveList moveList;
            board.getLegalMoves(moveList, filterIllegal);
            for(auto& m : moveList) {
                cout << format("mv:{} mp:{} cp:{} icp:{} ics:{} ipm:{}", moveToUci(m.move), m.movePiece, m.capturePiece, m.isCapture, m.isCastle, m.isPromotion) << endl;
            }

            cout << "----ordered moves----" << endl;
            uint16_t noMove = MOVE_NONE;
            pool.main().setBoard(board);
            pool.main().scoreMoves(moveList, noMove, noMove, noMove);
            for(auto& m : moveList) {
                cout << format("mv:{} mp:{} cp:{} icp:{} ics:{} ipm:{}", moveToUci(m.move), m.movePiece, m.capturePiece, m.isCapture, m.isCastle, m.isPromotion) << endl;
            }

            cout << endl;
        } else if (tokens[0] == "perft") {
            int d = (tokens.size() > 1) ? stoi(tokens[1]) : 5;
            uint64_t mismatches = 0;
            auto t0 = std::chrono::steady_clock::now();
            uint64_t nodes = board.perftDiff(d, mismatches);
            auto t1 = std::chrono::steady_clock::now();
            long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            cout << "perft(" << d << ") = " << nodes << "  mismatches=" << mismatches
                 << "  time=" << ms << "ms" << endl;
        } else if (tokens[0] == "fen") {
            cout << board.getFen() << endl;
        } else if (tokens[0] == "print") {
            cout << board.printBoard(board.turn == Board::WHITE);
            string stm = (board.turn == Board::WHITE) ? "White" : "Black";
            cout << "   Side to move: " << stm << "\n";
            try {
                int eval = board.getBoardEval();
                cout << format("   Eval: {:+d} cp ({})\n", eval, stm);
            } catch (...) {}
            cout << endl;
        } else if (tokens[0] == "lmr") {
            for (int d = 1; d < 64; d++) {
                for (int m = 1; m < 64; m++) {
                    cout << lmrTable[d][m] << ",";
                }
                cout << "\n";
            }
        }

        if(isManual()) {
            cout << board.printBoard() << endl;
            cout << board.getHash() << endl;
        }
    }
};