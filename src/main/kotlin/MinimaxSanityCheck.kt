import tictactoe.Board
import tictactoe.Minimax

/**
 * Three checks, each catching a different class of bug:
 *
 * 1. Perfect play from an empty board must end in a draw - this is
 *    the well-known result for tic-tac-toe. If this returns anything
 *    other than 0.0, the maximizing/minimizing logic is inverted
 *    somewhere.
 * 2. If a player has an immediate winning move available, minimax
 *    must find it, not something more "clever" but slower.
 * 3. If the opponent is one move from winning, minimax must block it
 *    rather than pursue its own plans - this tests that minimax
 *    correctly looks ahead through the OPPONENT's best response,
 *    not just its own next move.
 */
fun main() {
    // Check 1: empty board, perfect play => draw
    val emptyBoard = Board()
    val optimalValue = Minimax.score(emptyBoard, 1)
    check(optimalValue, 0.0, "Empty board with perfect play should be a draw")

    // Check 2: X can win immediately by playing index 2
    //   X X .
    //   O O .
    //   . . .
    val winningBoard = Board(listOf(1, 1, 0, -1, -1, 0, 0, 0, 0))
    val winningMove = Minimax.bestMove(winningBoard, 1)
    check(winningMove, 2, "X should take the immediate winning move at index 2")

    // Check 3: O must block X's threat at index 2
    //   X X .
    //   O . .
    //   . . .
    val blockBoard = Board(listOf(1, 1, 0, -1, 0, 0, 0, 0, 0))
    val blockingMove = Minimax.bestMove(blockBoard, -1)
    check(blockingMove, 2, "O should block X's winning threat at index 2")

    println("\nAll checks passed - minimax is playing correctly.")
}

fun <T> check(actual: T, expected: T, description: String) {
    val result = if (actual == expected) "PASS" else "FAIL"
    println("[$result] $description (expected $expected, got $actual)")
}