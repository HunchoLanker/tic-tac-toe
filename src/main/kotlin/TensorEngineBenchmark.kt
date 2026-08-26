import autograd.Value
import nn.MLP
import tensor.Tensor
import tensornn.TensorMLP
import tensornn.copyWeights
import tictactoe.DataGenerator
import kotlin.system.measureTimeMillis

/**
 * Compares the old scalar, per-example autograd loop (same pattern as
 * Trainer.kt's trainModel) against the new batched tensor engine, on
 * identical weights and inputs - this is the entire point of Phase 1,
 * so the batched path should come out meaningfully faster.
 *
 * Uses a simplified dense squared-error-of-outputs loss (not
 * Trainer.kt's real stakes-weighted, moves-only loss) since this is
 * about comparing engine mechanics, not re-deriving the real training
 * objective. EngineEquivalenceTest already proves the two engines agree;
 * this just times them.
 */
fun main() {
    val numInputs = 9
    val layerSizes = listOf(16, 9)
    val batchSize = 32
    val numBatches = 50
    val learningRate = 0.001

    val inputBatch = DataGenerator.generate().shuffled().take(batchSize)
        .map { example -> example.board.cells.map { it.toDouble() } }

    val scalarModel = MLP(numInputs, layerSizes)
    val tensorModel = TensorMLP(numInputs, layerSizes)
    copyWeights(tensorModel, scalarModel, numInputs, layerSizes)

    val scalarMillis = measureTimeMillis {
        repeat(numBatches) {
            var batchLoss = Value(0.0)
            for (inputs in inputBatch) {
                val output = scalarModel.forward(inputs.map { Value(it) })
                for (v in output) {
                    batchLoss = batchLoss + v.pow(2.0)
                }
            }
            scalarModel.parameters().forEach { it.zeroGrad() }
            batchLoss.backward()
            for (param in scalarModel.parameters()) {
                param.data -= learningRate * param.grad
            }
        }
    }

    val flatData = DoubleArray(batchSize * numInputs)
    for ((row, inputs) in inputBatch.withIndex()) {
        for (col in inputs.indices) {
            flatData[row * numInputs + col] = inputs[col]
        }
    }
    val batchTensor = Tensor.of(batchSize, numInputs, flatData)

    val tensorMillis = measureTimeMillis {
        repeat(numBatches) {
            val loss = tensorModel.forward(batchTensor).pow(2.0).sum()
            tensorModel.parameters().forEach { it.zeroGrad() }
            loss.backward()
            for (param in tensorModel.parameters()) {
                for (i in param.data.indices) {
                    param.data[i] -= learningRate * param.grad[i]
                }
            }
        }
    }

    println("Scalar engine (per-example loop): ${scalarMillis}ms for $numBatches batches of $batchSize")
    println("Tensor engine (batched):          ${tensorMillis}ms for $numBatches batches of $batchSize")
    println("Speedup: ${"%.1f".format(scalarMillis.toDouble() / tensorMillis)}x")
}