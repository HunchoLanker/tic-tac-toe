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
        layers = sizes.zipWithNext { inSize, outSize -> Layer(inSize, outSize) }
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