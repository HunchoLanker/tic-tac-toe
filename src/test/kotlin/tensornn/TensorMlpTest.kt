package tensornn

import tensor.Shape
import tensor.Tensor
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class TensorMlpTest {

    @Test
    fun `forward chains layers into the correct final output shape`() {
        val mlp = TensorMLP(numInputs = 9, layerSizes = listOf(18, 9))
        val batch = Tensor.random(10, 9)
        val output = mlp.forward(batch)
        assertEquals(Shape(10, 9), output.shape)
    }

    @Test
    fun `single-layer MLP uses LINEAR activation on its only (and therefore last) layer`() {
        // If the layer were TANH instead, this would NOT equal the raw
        // matmul+bias, since tanh is nonlinear and squashes its input.
        val mlp = TensorMLP(numInputs = 2, layerSizes = listOf(2))
        val batch = Tensor.of(1, 2, doubleArrayOf(3.0, -4.0))
        val (weights, bias) = mlp.parameters()
        val expected = batch.matmul(weights) + bias
        val actual = mlp.forward(batch)
        assertEquals(expected.data.toList(), actual.data.toList())
    }

    @Test
    fun `parameters aggregates weights and bias across every layer`() {
        val mlp = TensorMLP(numInputs = 4, layerSizes = listOf(5, 3))
        val params = mlp.parameters()
        // 2 layers -> 2 (weights, bias) pairs -> 4 tensors total
        assertEquals(4, params.size)
    }

    @Test
    fun `gradients flow through every layer after backward`() {
        val mlp = TensorMLP(numInputs = 3, layerSizes = listOf(4, 2))
        val batch = Tensor.random(5, 3)
        mlp.forward(batch).sum().backward()

        for (param in mlp.parameters()) {
            assertTrue(param.grad.any { it != 0.0 }, "expected non-zero gradient somewhere in $param")
        }
    }
}