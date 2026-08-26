package connectfour

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

class BoardTest {

    @Test
    fun `fresh board has 7 available moves and is not terminal`() {
        val board = Board()
        assertEquals((0 until 7).toList(), board.availableMoves())
        assertEquals(false, board.isTerminal())
        assertNull(board.winner())
    }

    @Test
    fun `dropping into a column lands in the lowest empty row and stacks upward`() {
        var board = Board()
        board = board.makeMove(3, player = 1)
        // Bottom row is row 5, so the first piece in column 3 lands at index 5*7+3 = 38.
        assertEquals(1, board.cells[5 * Board.COLS + 3])

        board = board.makeMove(3, player = -1)
        // The next piece in the same column stacks on top, one row up.
        assertEquals(-1, board.cells[4 * Board.COLS + 3])
    }

    @Test
    fun `a full column is no longer available and rejects further drops`() {
        var board = Board()
        repeat(Board.ROWS) { board = board.makeMove(2, player = 1) }

        assertEquals(false, board.availableMoves().contains(2))
        assertFailsWith<IllegalArgumentException> { board.makeMove(2, player = -1) }
    }

    @Test
    fun `detects a horizontal win`() {
        var board = Board()
        for (col in 0..3) board = board.makeMove(col, player = 1)
        assertEquals(1, board.winner())
    }

    @Test
    fun `detects a vertical win`() {
        var board = Board()
        repeat(4) { board = board.makeMove(0, player = -1) }
        assertEquals(-1, board.winner())
    }

    @Test
    fun `detects a down-left diagonal win`() {
        // X's pieces land at (row5,col0), (row4,col1), (row3,col2), (row2,col3) -
        // row increases as column decreases, i.e. a line running from top-right
        // down to bottom-left. Column 0 needs 0 fillers, column 1 needs 1,
        // column 2 needs 2, column 3 needs 3, to stack X at the right height.
        var board = Board()
        board = board.makeMove(0, player = 1) // row 5, col 0

        board = board.makeMove(1, player = -1) // filler, row 5, col 1
        board = board.makeMove(1, player = 1)  // row 4, col 1

        board = board.makeMove(2, player = -1) // filler, row 5, col 2
        board = board.makeMove(2, player = -1) // filler, row 4, col 2
        board = board.makeMove(2, player = 1)  // row 3, col 2

        board = board.makeMove(3, player = -1) // filler, row 5, col 3
        board = board.makeMove(3, player = -1) // filler, row 4, col 3
        board = board.makeMove(3, player = -1) // filler, row 3, col 3
        board = board.makeMove(3, player = 1)  // row 2, col 3

        assertEquals(1, board.winner())
    }

    @Test
    fun `detects a down-right diagonal win`() {
        // Mirror image of the down-left case: X's pieces land at (row2,col0),
        // (row3,col1), (row4,col2), (row5,col3) - row and column increase
        // together, a line running from top-left down to bottom-right. Column 0
        // needs 3 fillers to push X up to row 2, column 3 needs none.
        var board = Board()
        board = board.makeMove(3, player = 1) // row 5, col 3

        board = board.makeMove(2, player = -1) // filler, row 5, col 2
        board = board.makeMove(2, player = 1)  // row 4, col 2

        board = board.makeMove(1, player = -1) // filler, row 5, col 1
        board = board.makeMove(1, player = -1) // filler, row 4, col 1
        board = board.makeMove(1, player = 1)  // row 3, col 1

        board = board.makeMove(0, player = -1) // filler, row 5, col 0
        board = board.makeMove(0, player = -1) // filler, row 4, col 0
        board = board.makeMove(0, player = -1) // filler, row 3, col 0
        board = board.makeMove(0, player = 1)  // row 2, col 0

        assertEquals(1, board.winner())
    }

    @Test
    fun `a full board with no winner is a draw`() {
        // A hand-built draw: columns alternate starting player so no 4-in-a-row
        // ever forms, and every column is filled to the top.
        val pattern = listOf(1, 1, -1, -1, 1, 1, -1) // starting player per column, alternated
        var board = Board()
        for (col in 0 until Board.COLS) {
            var player = pattern[col]
            repeat(Board.ROWS) {
                board = board.makeMove(col, player)
                player = -player
            }
        }

        assertEquals(true, board.isFull())
        assertNull(board.winner())
        assertEquals(GameOutcome.Draw, board.outcome())
    }

    @Test
    fun `outcome is null mid-game`() {
        val board = Board().makeMove(0, player = 1)
        assertNull(board.outcome())
    }

    @Test
    fun `outcome wraps the winner once the game is won`() {
        var board = Board()
        for (col in 0..3) board = board.makeMove(col, player = 1)
        assertEquals(GameOutcome.Win(1), board.outcome())
    }

    @Test
    fun `WIN_LINES has exactly 69 lines - 24 horizontal, 21 vertical, 12 per diagonal`() {
        assertEquals(24 + 21 + 12 + 12, Board.WIN_LINES.size)
        assertEquals(69, Board.WIN_LINES.size)
    }
}
