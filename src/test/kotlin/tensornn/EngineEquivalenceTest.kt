package tensornn

import autograd.Value
import nn.MLP
import tensor.Tensor
import kotlin.test.Test
import kotlin.test.assertEquals

class EngineEquivalenceTest {

    @Test
    fun `forward pass matches the scalar engine after copying weights`() {
        val numInputs = 4
        val layerSizes = listOf(5, 3)

        val tensorMlp = TensorMLP(numInputs, layerSizes)
        val scalarMlp = MLP(numInputs, layerSizes)
        copyWeights(tensorMlp, scalarMlp, numInputs, layerSizes)

        val inputsData = doubleArrayOf(0.5, -0.3, 0.8, -0.1)
        val tensorInput = Tensor.of(1, numInputs, inputsData)
        val scalarInput = inputsData.map { Value(it) }

        val tensorOutput = tensorMlp.forward(tensorInput)
        val scalarOutput = scalarMlp.forward(scalarInput)

        for (j in scalarOutput.indices) {
            assertEquals(scalarOutput[j].data, tensorOutput[0, j], 1e-9, "mismatch at output $j")
        }
    }

    @Test
    fun `backward pass gradients match the scalar engine after copying weights`() {
        val numInputs = 3
        val layerSizes = listOf(4, 2)

        val tensorMlp = TensorMLP(numInputs, layerSizes)
        val scalarMlp = MLP(numInputs, layerSizes)
        copyWeights(tensorMlp, scalarMlp, numInputs, layerSizes)

        val inputsData = doubleArrayOf(1.0, -1.0, 0.5)

        // Tensor side: sum of outputs as the loss.
        val tensorInput = Tensor.of(1, numInputs, inputsData)
        tensorMlp.forward(tensorInput).sum().backward()

        // Scalar side: the identical loss formulation - sum of outputs.
        val scalarInput = inputsData.map { Value(it) }
        val scalarOutput = scalarMlp.forward(scalarInput)
        var scalarLoss = Value(0.0)
        for (v in scalarOutput) {
            scalarLoss = scalarLoss + v
        }
        scalarMlp.parameters().forEach { it.zeroGrad() }
        scalarLoss.backward()

        // Walk both parameter lists in the same order EngineBridge uses.
        val tensorParams = tensorMlp.parameters() // [weights0, bias0, weights1, bias1, ...]
        val scalarParams = scalarMlp.parameters()
        val sizes = listOf(numInputs) + layerSizes
        var tensorIndex = 0
        var scalarIndex = 0

        for (layer in layerSizes.indices) {
            val inSize = sizes[layer]
            val outSize = sizes[layer + 1]
            val weightsGrad = tensorParams[tensorIndex].grad
            val biasGrad = tensorParams[tensorIndex + 1].grad
            tensorIndex += 2

            for (j in 0 until outSize) {
                for (i in 0 until inSize) {
                    assertEquals(
                        scalarParams[scalarIndex].grad, weightsGrad[i * outSize + j], 1e-9,
                        "weight gradient mismatch at layer $layer, input $i, output $j"
                    )
                    scalarIndex++
                }
                assertEquals(
                    scalarParams[scalarIndex].grad, biasGrad[j], 1e-9,
                    "bias gradient mismatch at layer $layer, output $j"
                )
                scalarIndex++
            }
        }
    }
}