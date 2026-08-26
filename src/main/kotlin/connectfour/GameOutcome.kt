package connectfour

/**
 * The result of a finished game. A sealed class rather than an enum
 * because Win carries data (which player won) that Draw doesn't need -
 * each case shapes its own state instead of sharing one fixed set of
 * fields. Structurally identical to tictactoe.GameOutcome, but kept as
 * its own type in this package rather than shared: same call the
 * project already made keeping tensor/ alongside autograd/ in Phase 1
 * instead of generalizing early.
 */
sealed class GameOutcome {
    data class Win(val player: Int) : GameOutcome()
    object Draw : GameOutcome()
}

/** This board's outcome, or null if the game isn't over yet. */
fun Board.outcome(): GameOutcome? {
    winner()?.let { return GameOutcome.Win(it) }
    if (isFull()) return GameOutcome.Draw
    return null
}
