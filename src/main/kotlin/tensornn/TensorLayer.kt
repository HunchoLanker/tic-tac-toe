package tensornn

import tensor.Tensor

/**
 * A layer of numOutputs neurons, all processed as one matrix multiply
 * instead of a per-neuron loop - the batching collapses "a layer is a
 * list of neurons, each looping over inputs" into one weight matrix
 * plus one bias vector. weights[i, j] is neuron j's weight for input i,
 * so input.matmul(weights) sums over input i for every output column j
 * in a single call, across the whole batch at once.
 */
class TensorLayer(numInputs: Int, numOutputs: Int, private val activation: TensorActivation = TensorActivation.TANH) {

    private val weights: Tensor = Tensor.random(numInputs, numOutputs)
    private val bias: Tensor = Tensor.random(1, numOutputs)

    fun forward(input: Tensor): Tensor = activation.apply(input.matmul(weights) + bias)

    fun parameters(): List<Tensor> = listOf(weights, bias)
}