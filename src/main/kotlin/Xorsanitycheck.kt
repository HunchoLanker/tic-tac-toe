import autograd.Value
import nn.MLP

/**
 * XOR is the classic "does my network actually work" test.
 *
 * A single neuron (no hidden layer) mathematically CANNOT solve XOR -
 * it's not linearly separable. If our MLP with a hidden layer learns
 * it, that proves both the forward pass AND the non-linearity (tanh)
 * are working correctly together. If it fails, something's broken
 * before we ever touch tic-tac-toe.
 *
 * Using -1/1 encoding (not 0/1) since tanh outputs range from -1 to 1.
 */
fun main() {
    val inputs = listOf(
        listOf(-1.0, -1.0),
        listOf(-1.0, 1.0),
        listOf(1.0, -1.0),
        listOf(1.0, 1.0)
    )
    val targets = listOf(-1.0, 1.0, 1.0, -1.0)

    // 2 inputs -> hidden layer of 4 -> 1 output
    val model = MLP(2, listOf(4, 1))
    val learningRate = 0.1
    val epochs = 200

    for (epoch in 1..epochs) {
        // 1. Forward pass: run every example through the network
        val predictions = inputs.map { example ->
            model.forward(example.map { Value(it) })[0]
        }

        // 2. Compute loss: sum of squared errors across all 4 examples
        var loss = Value(0.0)
        for (i in predictions.indices) {
            val diff = predictions[i] - targets[i]
            loss = loss + diff.pow(2.0)
        }

        // 3. Zero every parameter's gradient before backward().
        //    Gradients use += (accumulation), so without this, each
        //    epoch's gradients would pile on top of the last epoch's -
        //    the network would never converge correctly.
        model.parameters().forEach { it.zeroGrad() }

        // 4. Backward pass: compute dLoss/dParam for every parameter
        loss.backward()

        // 5. Gradient descent step: nudge every parameter slightly
        //    in the direction that reduces the loss
        for (param in model.parameters()) {
            param.data -= learningRate * param.grad
        }

        if (epoch % 20 == 0 || epoch == 1) {
            println("epoch $epoch, loss = ${loss.data}")
        }
    }

    println("\nFinal predictions (expect roughly -1, 1, 1, -1):")
    for (i in inputs.indices) {
        val pred = model.forward(inputs[i].map { Value(it) })[0]
        println("input ${inputs[i]} -> predicted ${pred.data}, target ${targets[i]}")
    }
}