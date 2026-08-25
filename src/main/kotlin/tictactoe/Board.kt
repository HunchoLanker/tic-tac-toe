package tictactoe

/**
 * Immutable tic-tac-toe board. Cells are indexed 0-8, laid out as:
 *
 *   0 | 1 | 2
 *   --+---+--
 *   3 | 4 | 5
 *   --+---+--
 *   6 | 7 | 8
 *
 * Cell values: 1 = X, -1 = O, 0 = empty.
 * Using -1/0/1 (not 0/1/2) because this maps directly onto the
 * -1..1 range that tanh outputs - no translation needed once this
 * board feeds into the neural network later.
 *
 * The board is immutable: makeMove returns a brand new Board rather
 * than mutating this one. That makes minimax much easier to reason
 * about, since exploring one branch of the game tree can never
 * accidentally corrupt another branch's board state.
 */
data class Board(val cells: List<Int> = List(9) { 0 }) {

    companion object {
        val WIN_LINES = listOf(
            listOf(0, 1, 2), listOf(3, 4, 5), listOf(6, 7, 8), // rows
            listOf(0, 3, 6), listOf(1, 4, 7), listOf(2, 5, 8), // columns
            listOf(0, 4, 8), listOf(2, 4, 6)                   // diagonals
        )
    }

    fun availableMoves(): List<Int> = cells.indices.filter { cells[it] == 0 }

    fun makeMove(index: Int, player: Int): Board {
        require(cells[index] == 0) { "Cell $index is already occupied" }
        val newCells = cells.toMutableList()
        newCells[index] = player
        return Board(newCells)
    }

    /** Returns 1 if X has won, -1 if O has won, or null if no winner yet. */
    fun winner(): Int? {
        for (line in WIN_LINES) {
            val (a, b, c) = line
            if (cells[a] != 0 && cells[a] == cells[b] && cells[b] == cells[c]) {
                return cells[a]
            }
        }
        return null
    }

    fun isFull(): Boolean = cells.none { it == 0 }

    fun isTerminal(): Boolean = winner() != null || isFull()

    override fun toString(): String {
        val symbols = cells.map { when (it) { 1 -> "X"; -1 -> "O"; else -> "." } }
        return """
            ${symbols[0]} ${symbols[1]} ${symbols[2]}
            ${symbols[3]} ${symbols[4]} ${symbols[5]}
            ${symbols[6]} ${symbols[7]} ${symbols[8]}
        """.trimIndent()
    }
}