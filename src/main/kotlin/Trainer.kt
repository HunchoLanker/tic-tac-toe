import autograd.Value
import nn.MLP
import tictactoe.TrainingExample

/**
 * Trains an MLP via mini-batch gradient descent to imitate minimax's
 * per-move scores. Shared by Trainmlp.kt (which wants per-epoch
 * diagnostics and early stopping) and PlayGame.kt (which just wants a
 * finished model), so the training loop itself only exists in one place.
 *
 * onEpoch returns whether to keep training (true) or stop now (false),
 * so a caller can implement early stopping - e.g. tracking validation
 * accuracy and halting once it stops improving - without this function
 * needing to know anything about validation sets or accuracy metrics.
 */
fun trainModel(
    trainExamples: List<TrainingExample>,
    hiddenLayerSizes: List<Int>,
    learningRate: Double,
    epochs: Int,
    batchSize: Int,
    onEpoch: (epoch: Int, model: MLP, avgLoss: Double) -> Boolean = { _, _, _ -> true }
): MLP {
    val model = MLP(9, hiddenLayerSizes)

    for (epoch in 1..epochs) {
        val batches = trainExamples.shuffled().chunked(batchSize)

        var epochLossSum = 0.0
        var epochComparisons = 0

        for (batch in batches) {
            var batchLoss = Value(0.0)

            for (example in batch) {
                val input = example.board.cells.map { Value(it.toDouble()) }
                val output = model.forward(input)

                // How much this position's move choice actually matters: 0 if
                // every move scores the same (nothing to get wrong), up to 2 if
                // one move wins/holds and another loses outright. Weighting by
                // 1+stakes means a "must block or lose" position pulls harder
                // on the gradient than the far more common position where
                // several moves tie - otherwise the many low-stakes examples
                // drown out the rare high-stakes ones in a plain average.
                val stakes = example.moveScores.values.max() - example.moveScores.values.min()
                val weight = 1.0 + stakes

                for ((move, targetScore) in example.moveScores) {
                    val diff = output[move] - targetScore
                    batchLoss = batchLoss + diff.pow(2.0) * weight
                    epochComparisons++
                }
            }

            model.parameters().forEach { it.zeroGrad() }
            batchLoss.backward()
            for (param in model.parameters()) {
                param.data -= learningRate * param.grad
            }

            epochLossSum += batchLoss.data
        }

        val keepTraining = onEpoch(epoch, model, epochLossSum / epochComparisons)
        if (!keepTraining) break
    }

    return model
}

/**
 * trainModel, plus early stopping: every checkpointInterval epochs,
 * checks validation accuracy (evaluateAccuracy, from Trainmlp.kt - same
 * unnamed package, so no import needed). If it hasn't improved in
 * patienceCheckpoints checkpoints, restores the best weights seen and
 * stops, instead of training for a fixed epoch count and hoping that's
 * the right amount.
 *
 * onCheckpoint is purely for progress reporting - it doesn't influence
 * training or stopping, so a caller that doesn't care (PlayGame.kt) can
 * just omit it.
 */
fun trainWithEarlyStopping(
    trainExamples: List<TrainingExample>,
    valExamples: List<TrainingExample>,
    hiddenLayerSizes: List<Int>,
    learningRate: Double,
    maxEpochs: Int,
    batchSize: Int,
    checkpointInterval: Int = 25,
    patienceCheckpoints: Int = 8,
    onCheckpoint: (epoch: Int, model: MLP, avgLoss: Double, accuracy: Double) -> Unit = { _, _, _, _ -> }
): MLP {
    var bestAccuracy = 0.0
    var bestWeights: List<Double>? = null
    var checkpointsSinceImprovement = 0

    return trainModel(trainExamples, hiddenLayerSizes, learningRate, maxEpochs, batchSize) { epoch, model, avgLoss ->
        if (epoch == 1 || epoch % checkpointInterval == 0) {
            val accuracy = evaluateAccuracy(model, valExamples)
            onCheckpoint(epoch, model, avgLoss, accuracy)

            if (accuracy > bestAccuracy) {
                bestAccuracy = accuracy
                bestWeights = model.parameters().map { it.data }
                checkpointsSinceImprovement = 0
            } else {
                checkpointsSinceImprovement++
            }
        }

        if (checkpointsSinceImprovement >= patienceCheckpoints) {
            println(
                "No val accuracy improvement in ${patienceCheckpoints * checkpointInterval} epochs - " +
                    "stopping early at epoch $epoch, restoring best (${"%.1f".format(bestAccuracy * 100)}%)."
            )
            model.parameters().forEachIndexed { i, param -> param.data = bestWeights!![i] }
            false
        } else {
            true
        }
    }
}