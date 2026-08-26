package connectfour

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class MctsTest {

    @Test
    fun `root visit count equals the number of simulations run`() {
        val mcts = Mcts(random = Random(2))
        val root = mcts.search(Board(), playerToMove = 1, simulations = 200)
        assertEquals(200, root.visitCount)
    }

    @Test
    fun `finds the immediate winning move`() {
        // X already has three in a row at the bottom (cols 0-2); col 3 completes it.
        var board = Board()
        board = board.makeMove(0, player = 1)
        board = board.makeMove(1, player = 1)
        board = board.makeMove(2, player = 1)

        val mcts = Mcts(random = Random(2))
        val root = mcts.search(board, playerToMove = 1, simulations = 500)

        val mostVisited = root.children.maxBy { (_, child) -> child.visitCount }.key
        assertEquals(3, mostVisited)
    }

    @Test
    fun `finds the move that blocks an opponent's immediate win`() {
        // O has three in a row at the bottom (cols 0-2); X must take col 3 or O wins there next turn.
        var board = Board()
        board = board.makeMove(0, player = -1)
        board = board.makeMove(1, player = -1)
        board = board.makeMove(2, player = -1)

        val mcts = Mcts(random = Random(2))
        val root = mcts.search(board, playerToMove = 1, simulations = 500)

        val mostVisited = root.children.maxBy { (_, child) -> child.visitCount }.key
        assertEquals(3, mostVisited)
    }

    @Test
    fun `bestMove rejects an already-terminal board`() {
        var board = Board()
        for (col in 0..3) board = board.makeMove(col, player = 1)

        val mcts = Mcts()
        assertFailsWith<IllegalArgumentException> { mcts.bestMove(board, playerToMove = -1, simulations = 10) }
    }
}
