package nn

import autograd.Value

/**
 * A multi-layer perceptron: a stack of Layers chained together,
 * where each layer's output becomes the next layer's input.
 *
 * layerSizes describes the shape of the network. For example,
 * MLP(9, listOf(16, 9)) means: 9 inputs -> hidden layer of 16 -> output layer of 9.
 */
class MLP(numInputs: Int, layerSizes: List<Int>) {

    private val layers: List<Layer>

    init {
        val sizes = listOf(numInputs) + layerSizes
        val sizePairs = sizes.zipWithNext()
        layers = sizePairs.mapIndexed { index, (inSize, outSize) ->
            // Every layer squashes through tanh except the last: its targets
            // (minimax scores near -1/0/1) sit at tanh's saturated extremes,
            // where the gradient needed to close the final distance vanishes.
            // A linear output has no such ceiling.
            val activation = if (index == sizePairs.lastIndex) Activation.LINEAR else Activation.TANH
            Layer(inSize, outSize, activation)
        }
    }

    fun forward(inputs: List<Value>): List<Value> {
        var activations = inputs
        for (layer in layers) {
            activations = layer.forward(activations)
        }
        return activations
    }

    fun parameters(): List<Value> = layers.flatMap { it.parameters() }
}