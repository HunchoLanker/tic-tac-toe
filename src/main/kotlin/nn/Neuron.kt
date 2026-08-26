package nn

import autograd.Value
import kotlin.random.Random

/**
 * A single neuron: takes a list of inputs, computes a weighted sum
 * plus a bias, then applies its activation function (tanh by default).
 *
 * out = activationFn(w1*x1 + w2*x2 + ... + wn*xn + b)
 *
 * Every weight and the bias are Values, so the whole computation
 * is automatically part of the autograd graph - calling backward()
 * on the final output will compute gradients for every weight here.
 */
class Neuron(numInputs: Int, private val activationFn: Activation = Activation.TANH) {

    private val weights: List<Value> = List(numInputs) { Value(Random.nextDouble(-1.0, 1.0)) }
    private val bias: Value = Value(Random.nextDouble(-1.0, 1.0))

    fun forward(inputs: List<Value>): Value {
        require(inputs.size == weights.size) {
            "Expected ${weights.size} inputs, got ${inputs.size}"
        }

        var activation = bias
        for (i in inputs.indices) {
            activation = activation + weights[i] * inputs[i]
        }

        return activationFn.apply(activation)
    }

    /**
     * Returns every trainable Value in this neuron (weights + bias),
     * so an optimizer can later loop over them and nudge each one.
     */
    fun parameters(): List<Value> = weights + bias
}