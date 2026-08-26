import autograd.Value
import nn.MLP
import tictactoe.DataGenerator
import tictactoe.TrainingExample

/**
 * Trains the MLP to imitate minimax's move scores, using mini-batch
 * gradient descent (see the earlier explanation for why: a full-batch
 * graph over all examples would be far too large for a scalar
 * autograd engine).
 *
 * This version adds two things beyond the first pass:
 *
 * 1. A train/validation split. Without this, "loss went down" only
 *    proves the network memorized patterns in data it already saw -
 *    it says nothing about whether it generalizes to positions it
 *    wasn't trained on. Holding out 10% lets us check that honestly.
 *
 * 2. An ACCURACY metric, not just loss. Average squared error is
 *    useful for guiding gradient descent, but it's an abstract number
 *    - it doesn't directly answer "does this thing actually play
 *    good tic-tac-toe?" Accuracy does: for each validation position,
 *    does the network's favorite move match what minimax considers
 *    optimal (allowing for ties - several moves can be equally good)?
 */
fun main() {
    val allExamples = DataGenerator.generate().shuffled()
    val splitIndex = (allExamples.size * 0.9).toInt()
    val trainExamples = allExamples.subList(0, splitIndex)
    val valExamples = allExamples.subList(splitIndex, allExamples.size)

    // Positions where one available move wins/holds and another loses
    // outright - the "must get this right" cases behind both losses we've
    // seen in actual games. Tracked separately because blended accuracy
    // over ALL positions can look fine while this specific slice is weak.
    val highStakesValExamples = valExamples.filter { it.moveScores.values.max() - it.moveScores.values.min() == 2.0 }

    println("Training on ${trainExamples.size} examples, validating on ${valExamples.size}")
    println("(${highStakesValExamples.size} of which are high-stakes: a forced win/loss depending on the move)\n")

    // 0.05 was tuned for a bounded tanh output, which capped how far any one
    // step could move things. The output layer is now linear (unbounded), so
    // the same rate let error and weight updates compound geometrically until
    // it overflowed to NaN within epoch 1. Dropping it well below where that
    // divergence starts - slow-but-stable beats fast-but-broken.
    val learningRate = 0.001
    // Honest (player-aware) accuracy was still climbing at epoch 300, so
    // raise the ceiling - early stopping below decides the real stopping
    // point rather than us having to guess it up front.
    val maxEpochs = 1000
    val batchSize = 64

    trainWithEarlyStopping(
        trainExamples, valExamples,
        hiddenLayerSizes = listOf(18, 9),
        learningRate = learningRate,
        maxEpochs = maxEpochs,
        batchSize = batchSize
    ) { epoch, model, avgLoss, accuracy ->
        val highStakesAccuracy = evaluateAccuracy(model, highStakesValExamples)
        println(
            "epoch $epoch: avg loss = ${"%.4f".format(avgLoss)}, val accuracy = ${"%.1f".format(accuracy * 100)}%, " +
                "high-stakes accuracy = ${"%.1f".format(highStakesAccuracy * 100)}%"
        )
    }

    println("\nTraining complete.")
}

/**
 * For each example, checks whether the network's favorite legal move
 * matches one of minimax's actually-best moves (there can be more than
 * one equally good move in a given position - any of them counts as
 * correct).
 *
 * moveScores are absolute, X-favoring minimax values (+1 = X wins), not
 * "value to whoever moves next" - so "favorite" means highest score when
 * X is to move, but LOWEST score when O is to move. Comparing against
 * the wrong extreme here would silently grade O's moves against "best
 * for X" instead of "best for O".
 */
fun evaluateAccuracy(model: MLP, examples: List<TrainingExample>): Double {
    var correct = 0

    for (example in examples) {
        val input = example.board.cells.map { Value(it.toDouble()) }
        val output = model.forward(input)

        val predictedMove: Int
        val bestPossibleScore: Double
        if (example.player == 1) {
            predictedMove = example.moveScores.keys.maxByOrNull { output[it].data }!!
            bestPossibleScore = example.moveScores.values.max()
        } else {
            predictedMove = example.moveScores.keys.minByOrNull { output[it].data }!!
            bestPossibleScore = example.moveScores.values.min()
        }
        val predictedMoveScore = example.moveScores.getValue(predictedMove)

        if (predictedMoveScore == bestPossibleScore) {
            correct++
        }
    }

    return correct.toDouble() / examples.size
}