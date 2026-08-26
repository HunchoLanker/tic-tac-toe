package nn

import autograd.Value

/**
 * A layer is just a group of neurons that all see the same inputs.
 * Each neuron produces one output number, so a layer of N neurons
 * turns an input vector into an N-dimensional output vector.
 */
class Layer(numInputs: Int, numOutputs: Int, activation: Activation = Activation.TANH) {

    private val neurons: List<Neuron> = List(numOutputs) { Neuron(numInputs, activation) }

    fun forward(inputs: List<Value>): List<Value> {
        return neurons.map { it.forward(inputs) }
    }

    fun parameters(): List<Value> = neurons.flatMap { it.parameters() }
}