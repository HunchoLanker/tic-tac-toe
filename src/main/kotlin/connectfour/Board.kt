package connectfour

/**
 * Immutable Connect Four board. Cells are indexed row-major, row 0 at
 * the top and row ROWS-1 at the bottom:
 *
 *   0  1  2  3  4  5  6
 *   7  8  9 10 11 12 13
 *   ...
 *
 * Cell values: 1 = X, -1 = O, 0 = empty - same encoding as
 * tictactoe.Board, for the same reason: it maps directly onto tanh's
 * -1..1 output range with no translation once this feeds a network.
 *
 * Unlike tic-tac-toe, a move is a column, not a cell: a dropped piece
 * falls to the lowest empty row in that column (gravity), so makeMove
 * takes a column index and works out where the piece actually lands.
 *
 * The board is immutable for the same reason as tictactoe.Board:
 * makeMove returns a new Board rather than mutating this one, so
 * exploring one branch of a game tree (minimax, or later MCTS) can
 * never corrupt another branch's state.
 */
data class Board(val cells: List<Int> = List(ROWS * COLS) { 0 }) {

    companion object {
        const val ROWS = 6
        const val COLS = 7
        const val WIN_LENGTH = 4

        /**
         * Every possible 4-in-a-row line, generated rather than
         * hand-listed: tic-tac-toe's 8 lines fit in a literal, but
         * Connect Four has 69 (24 horizontal + 21 vertical + 12 per
         * diagonal direction), and hand-listing that many index tuples
         * invites typos.
         *
         * For every cell, and each of the 4 "forward" directions
         * (right, down, down-right, down-left), a line is recorded if
         * a run of WIN_LENGTH cells starting there stays in bounds.
         * Only forward directions are used, so each line is generated
         * from exactly one (cell, direction) pair - no duplicates.
         */
        val WIN_LINES: List<List<Int>> = buildWinLines()

        private fun buildWinLines(): List<List<Int>> {
            val directions = listOf(0 to 1, 1 to 0, 1 to 1, 1 to -1)
            val lines = mutableListOf<List<Int>>()
            for (row in 0 until ROWS) {
                for (col in 0 until COLS) {
                    for ((dRow, dCol) in directions) {
                        val endRow = row + dRow * (WIN_LENGTH - 1)
                        val endCol = col + dCol * (WIN_LENGTH - 1)
                        if (endRow in 0 until ROWS && endCol in 0 until COLS) {
                            lines += (0 until WIN_LENGTH).map { i ->
                                (row + dRow * i) * COLS + (col + dCol * i)
                            }
                        }
                    }
                }
            }
            return lines
        }
    }

    private fun index(row: Int, col: Int) = row * COLS + col

    /** Columns that aren't full yet - i.e. their top cell is still empty. */
    fun availableMoves(): List<Int> = (0 until COLS).filter { col -> cells[index(0, col)] == 0 }

    /** The row a piece dropped into this column would land in, or null if the column is full. */
    private fun landingRow(column: Int): Int? =
        (ROWS - 1 downTo 0).firstOrNull { row -> cells[index(row, column)] == 0 }

    fun makeMove(column: Int, player: Int): Board {
        val row = landingRow(column)
        require(row != null) { "Column $column is full" }
        val newCells = cells.toMutableList()
        newCells[index(row, column)] = player
        return Board(newCells)
    }

    /** Returns 1 if X has won, -1 if O has won, or null if no winner yet. */
    fun winner(): Int? {
        for (line in WIN_LINES) {
            val first = cells[line[0]]
            if (first != 0 && line.all { cells[it] == first }) {
                return first
            }
        }
        return null
    }

    fun isFull(): Boolean = availableMoves().isEmpty()

    fun isTerminal(): Boolean = winner() != null || isFull()

    override fun toString(): String {
        val symbols = cells.map { when (it) { 1 -> "X"; -1 -> "O"; else -> "." } }
        return (0 until ROWS).joinToString("\n") { row ->
            (0 until COLS).joinToString(" ") { col -> symbols[index(row, col)] }
        }
    }
}
