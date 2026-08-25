package tictactoe

/**
 * One training example: a board position, whose turn it is, and
 * minimax's score for every legal move from that position.
 *
 * moveScores only contains entries for AVAILABLE moves - there's no
 * meaningful "score" for playing in a cell that's already occupied,
 * so we don't invent one. The training loop will only compare the
 * network's predictions against the moves that actually appear here.
 */
data class TrainingExample(
    val board: Board,
    val player: Int,
    val moveScores: Map<Int, Double>
)

/**
 * Walks through every reachable, non-terminal board state - starting
 * from an empty board and trying every legal move at every turn, not
 * just the "optimal" line of play. This matters: when this network
 * eventually plays a human, the human might make a suboptimal move,
 * landing on a board state that perfect play would never reach. If we
 * only trained on optimal-play states, the network would have no idea
 * what to do there.
 *
 * `visited` deduplicates by board layout, since the same board can
 * often be reached through several different move orders (e.g. X
 * playing corner-then-center reaches the same position as
 * center-then-corner) - without this we'd waste time recomputing
 * minimax scores for boards we've already processed.
 */
object DataGenerator {

    fun generate(): List<TrainingExample> {
        val visited = mutableSetOf<List<Int>>()
        val examples = mutableListOf<TrainingExample>()

        fun explore(board: Board, player: Int) {
            if (board.isTerminal()) return
            if (!visited.add(board.cells)) return

            val moveScores = board.availableMoves().associateWith { move ->
                Minimax.score(board.makeMove(move, player), -player)
            }
            examples.add(TrainingExample(board, player, moveScores))

            for (move in board.availableMoves()) {
                explore(board.makeMove(move, player), -player)
            }
        }

        explore(Board(), 1) // X always moves first
        return examples
    }
}