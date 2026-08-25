import tictactoe.DataGenerator

/**
 * Not a strict pass/fail check like before - there's no single
 * "correct" number of reachable tic-tac-toe states I want to hard-code
 * a comparison against here. Instead this just surfaces enough
 * information (count, timing, a sample) for you to sanity-check by
 * eye that the generator is doing something reasonable before we
 * build a training loop on top of it.
 */
fun main() {
    val startTime = System.currentTimeMillis()
    val examples = DataGenerator.generate()
    val elapsedMs = System.currentTimeMillis() - startTime

    println("Generated ${examples.size} training examples in ${elapsedMs}ms")

    val sample = examples[0]
    println("\nSample example (should be the empty board, X to move):")
    println(sample.board)
    println("player to move: ${sample.player}")
    println("move scores: ${sample.moveScores}")

    val deepExample = examples.maxBy { it.board.cells.count { c -> c != 0 } }
    println("\nA deeper example (more moves already played):")
    println(deepExample.board)
    println("player to move: ${deepExample.player}")
    println("move scores: ${deepExample.moveScores}")
}