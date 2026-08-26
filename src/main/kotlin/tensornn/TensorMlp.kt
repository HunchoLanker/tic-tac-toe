package tensornn

import tensor.Tensor

/**
 * A multi-layer perceptron built on TensorLayer instead of per-neuron
 * objects - mirrors nn/Mlp.kt's structure exactly (same zipWithNext
 * layer-size construction, same "every layer TANH except the last,
 * which is LINEAR" reasoning - a tanh output saturates right where the
 * training targets sit at the extremes of its range).
 */
class TensorMLP(numInputs: Int, layerSizes: List<Int>) {

    private val layers: List<TensorLayer>

    init {
        val sizes = listOf(numInputs) + layerSizes
        val sizePairs = sizes.zipWithNext()
        layers = sizePairs.mapIndexed { index, (inSize, outSize) ->
            val activation = if (index == sizePairs.lastIndex) TensorActivation.LINEAR else TensorActivation.TANH
            TensorLayer(inSize, outSize, activation)
        }
    }

    fun forward(input: Tensor): Tensor {
        var activations = input
        for (layer in layers) {
            activations = layer.forward(activations)
        }
        return activations
    }

    fun parameters(): List<Tensor> = layers.flatMap { it.parameters() }
}