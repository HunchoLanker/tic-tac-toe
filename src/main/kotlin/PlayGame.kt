import autograd.Value
import nn.MLP
import tictactoe.Board
import tictactoe.DataGenerator
import tictactoe.GameOutcome
import tictactoe.outcome

fun main() {
    println("Training the model to play tic-tac-toe (this can take a couple of minutes)...")
    val allExamples = DataGenerator.generate().shuffled()
    val splitIndex = (allExamples.size * 0.9).toInt()
    val trainExamples = allExamples.subList(0, splitIndex)
    val valExamples = allExamples.subList(splitIndex, allExamples.size)

    val model = trainWithEarlyStopping(
        trainExamples, valExamples,
        hiddenLayerSizes = listOf(18, 9),
        learningRate = 0.001,
        maxEpochs = 1000,
        batchSize = 64
    )
    println("Done training. Let's play.")

    do {
        playGame(model)
    } while (askPlayAgain())
}

private fun playGame(model: MLP) {
    val humanPlayer = askHumanPlayer()
    var board = Board()
    var currentPlayer = 1 // X always moves first

    while (board.outcome() == null) {
        println()
        println(board)
        val move = if (currentPlayer == humanPlayer) {
            askHumanMove(board)
        } else {
            aiMove(model, board, currentPlayer)
        }
        board = board.makeMove(move, currentPlayer)
        currentPlayer = -currentPlayer
    }

    println()
    println(board)
    when (val outcome = board.outcome()!!) {
        is GameOutcome.Win -> println(if (outcome.player == humanPlayer) "You won!" else "The AI won!")
        GameOutcome.Draw -> println("It's a draw.")
    }
}

private fun askHumanPlayer(): Int {
    while (true) {
        print("\nPlay as X (goes first) or O? [x/o]: ")
        when (readlnOrNull()?.trim()?.lowercase()) {
            "x" -> return 1
            "o" -> return -1
            else -> println("Please type 'x' or 'o'.")
        }
    }
}

private fun askHumanMove(board: Board): Int {
    while (true) {
        print("Your move, available ${board.availableMoves()}: ")
        val move = readlnOrNull()?.trim()?.toIntOrNull()
        if (move != null && move in board.availableMoves()) return move
        println("That's not a valid move.")
    }
}

private fun aiMove(model: MLP, board: Board, player: Int): Int {
    val output = model.forward(board.cells.map { Value(it.toDouble()) })
    val available = board.availableMoves()
    // moveScores are absolute, X-favoring minimax values, not "value to
    // whoever moves next" - so X wants the highest predicted score here,
    // O wants the lowest.
    return if (player == 1) available.maxBy { output[it].data } else available.minBy { output[it].data }
}

private fun askPlayAgain(): Boolean {
    print("\nPlay again? [y/n]: ")
    return readlnOrNull()?.trim()?.lowercase() == "y"
}