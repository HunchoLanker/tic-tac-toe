package tictactoe

/**
 * Minimax: computes the game-theoretically optimal move for any
 * tic-tac-toe position, by exhaustively exploring every possible
 * way the rest of the game could play out.
 *
 * The core idea: X is the "maximizing" player (wants the final score
 * as high as possible, i.e. +1 = X wins), O is "minimizing" (wants
 * -1 = O wins). At every position, each player picks whichever move
 * leads to the best outcome FOR THEM, assuming the opponent will also
 * play perfectly against them from that point on.
 *
 * Tic-tac-toe's game tree is tiny (at most 9! = 362,880 branches),
 * so brute-force recursion is fast enough here - no need for
 * alpha-beta pruning or any other optimization.
 */
object Minimax {

    /**
     * Returns the optimal score of this position, assuming `player`
     * moves next and both sides play perfectly from here on.
     * +1.0 means X eventually wins, -1.0 means O wins, 0.0 is a draw.
     */
    fun score(board: Board, player: Int): Double {
        val winner = board.winner()
        if (winner != null) return winner.toDouble()
        if (board.isFull()) return 0.0

        val outcomes = board.availableMoves().map { move ->
            score(board.makeMove(move, player), -player)
        }

        return if (player == 1) outcomes.max() else outcomes.min()
    }

    /**
     * Returns the index of the best move for `player` in this position.
     * Ties (multiple equally-good moves) are broken by just taking the
     * first one found.
     */
    fun bestMove(board: Board, player: Int): Int {
        require(!board.isTerminal()) { "Game is already over, no move to make" }

        val scoredMoves = board.availableMoves().map { move ->
            move to score(board.makeMove(move, player), -player)
        }

        val best = if (player == 1) {
            scoredMoves.maxByOrNull { it.second }
        } else {
            scoredMoves.minByOrNull { it.second }
        }

        return best!!.first
    }
}