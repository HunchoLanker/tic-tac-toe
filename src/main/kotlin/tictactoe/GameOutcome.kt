package tictactoe

/**
 * The result of a finished game. A sealed class rather than an enum
 * because Win carries data (which player won) that Draw doesn't need -
 * each case shapes its own state instead of sharing one fixed set of
 * fields.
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
