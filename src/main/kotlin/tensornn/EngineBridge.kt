package tensornn

import nn.MLP

/**
 * Copies TensorMLP's weights into a same-shaped scalar MLP, so the two
 * engines can be run on identical parameters and compared directly -
 * proving TensorMLP is a correct replacement for MLP, not just
 * internally self-consistent. For tests/benchmarking only.
 *
 * Both MLP and TensorMLP build their layers from the exact same
 * (listOf(numInputs) + layerSizes).zipWithNext() construction, so
 * per-layer sizes are derived from that shared spec here rather than
 * introspecting either object's internals.
 */
fun copyWeights(from: TensorMLP, to: MLP, numInputs: Int, layerSizes: List<Int>) {
    val tensorParams = from.parameters() // [weights0, bias0, weights1, bias1, ...]
    val scalarParams = to.parameters() // per neuron: w0..w_(in-1), bias, repeated

    var tensorIndex = 0
    var scalarIndex = 0
    val sizes = listOf(numInputs) + layerSizes

    for (layer in layerSizes.indices) {
        val inSize = sizes[layer]
        val outSize = sizes[layer + 1]
        val weights = tensorParams[tensorIndex]
        val bias = tensorParams[tensorIndex + 1]
        tensorIndex += 2

        // neuron j's weight i (scalar side) is column j of the weight
        // matrix (tensor side) - exactly what input.matmul(weights) sums
        // over for output column j. Getting this transposed would
        // silently permute the outputs.
        for (j in 0 until outSize) {
            for (i in 0 until inSize) {
                scalarParams[scalarIndex].data = weights[i, j]
                scalarIndex++
            }
            scalarParams[scalarIndex].data = bias[0, j]
            scalarIndex++
        }
    }
}