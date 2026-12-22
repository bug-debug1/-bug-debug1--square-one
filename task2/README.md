# Task 2 — Chess Bot

This is my chess bot for the Square One Task 2 bonus tournament. It is completely rule-based and built with pure Python and `python-chess`, so it runs completely offline without any neural network weights, external engines, or lookup tables.

## How the Bot Works&nbsp;

### 1\. Time Management & Iterative Deepening

Because there is a strict 1-second limit per move, I wanted to make sure the bot never times out or crashes. Instead of jumping straight into a deep search, it uses iterative deepening—searching depth 1, then 2, 3, and up to depth 4\. It keeps a soft limit of `0.25s` (it stops starting a new depth after this) and a hard limit of `0.62s` to leave plenty of safety room. If there is only one legal move on the board, it plays it right away.

### 2\. Search & Pruning

To look ahead efficiently without wasting time on bad moves, the bot uses alpha-beta search along with a few classic speedups:

* **Aspiration Windows:** From depth 3 onward, it searches inside a narrow score window (`±50.0`) around the previous depth's score, and only widens it if something unexpected happens.  
* **Principal Variation Search (PVS):** It searches the best candidate move normally first, then quickly checks the rest with a tighter window.  
* **Late Move Reductions (LMR):** For quiet moves late in the list, it reduces the search depth by 1 or 2 plies to save time, only re-searching at full depth if the move suddenly looks strong.  
* **Null Move Pruning & Check Extensions:** When it's safe to do so, it tests passing a turn to prune obviously losing lines faster. On the flip side, if a move gives check early in the search, it looks 1 ply deeper so it doesn't miss forced tactics.

### 3\. Quiescence Search (Avoiding Blind Trades)

Stopping a search right in the middle of a piece trade can make a terrible move look good. At the end of the main search, the bot runs a short quiescence search (up to 2 extra plies) looking at captures and promotions until things settle down. To keep it fast, it skips obviously losing captures (using a quick SEE check) and moves that can't realistically improve the position.

### 4\. Move Ordering

Alpha-beta pruning works way better when good moves are checked first. So before searching a position, the bot ranks moves in this order:

1. The best move saved from a previous search of the same position (from the transposition table).  
2. Promotions (higher-value pieces first).  
3. Good captures and recaptures, using MVV-LVA (most valuable victim, least valuable attacker).  
4. Castling, to encourage king safety early.  
5. Killer moves and countermoves (quiet moves that worked well recently in similar lines).  
6. Moves with a strong history score, which tracks quiet moves that caused cutoffs earlier.  
7. Advanced pawn pushes and shallow checks.

### 5\. Evaluating Positions (Middlegame & Endgame)

Since chess strategy shifts as pieces come off the board, the bot scores every position for both the middlegame and the endgame, then blends the two based on how much material is left:

* **Material & Piece Placement:** Uses standard piece values and piece-square tables to reward good positioning.  
* **King Safety:** Likes a pawn shield in front of a castled king and penalizes enemy pieces hovering around the king zone (even more when multiple pieces attack together).  
* **Pawn Structure:** Penalizes doubled and isolated pawns, rewards connected pawns, and gives extra credit to passed pawns—especially if the opponent's king is too far away to catch them.  
* **Piece Activity:** Rewards having the bishop pair, knight outposts, rooks on open files or the 7th rank, and connected rooks. It also penalizes trapped minor pieces, hanging pieces, and bringing the queen out too early.  
* **Draws:** Recognizes insufficient material draws and scales down scores in opposite-colored bishop endgames since those are often drawn.

### 6\. Caching & Memory Safety

To avoid doing the same work twice, the bot keeps two simple in-memory caches:

* A **Transposition Table (`TT`)** that stores searched positions, depths, and best moves (capped at `100,000` entries).  
* An **Eval Cache (`EVAL_CACHE`)** that remembers static board scores by Zobrist hash (capped at `40,000` entries).

If either cache hits its size limit, it simply clears itself so memory stays well within the 2 GB sandbox limit.

&nbsp;