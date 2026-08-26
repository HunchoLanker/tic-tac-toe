package tensornn

import tensor.Shape
import tensor.Tensor
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class TensorLayerTest {

    @Test
    fun `forward produces correctly shaped batch output`() {
        val layer = TensorLayer(numInputs = 3, numOutputs = 4)
        val batch = Tensor.random(5, 3)
        val output = layer.forward(batch)
        assertEquals(Shape(5, 4), output.shape)
    }

    @Test
    fun `linear activation output equals matmul plus bias exactly`() {
        val layer = TensorLayer(numInputs = 2, numOutputs = 2, activation = TensorActivation.LINEAR)
        val batch = Tensor.of(1, 2, doubleArrayOf(1.0, -2.0))
        val (weights, bias) = layer.parameters()
        val expected = batch.matmul(weights) + bias
        val actual = layer.forward(batch)
        assertEquals(expected.data.toList(), actual.data.toList())
    }

    @Test
    fun `tanh activation output stays within (-1, 1)`() {
        val layer = TensorLayer(numInputs = 4, numOutputs = 3, activation = TensorActivation.TANH)
        val batch = Tensor.random(6, 4, range = -10.0..10.0)
        val output = layer.forward(batch)
        assertTrue(output.data.all { it > -1.0 && it < 1.0 })
    }

    @Test
    fun `gradients reach both weights and bias after backward`() {
        val layer = TensorLayer(numInputs = 2, numOutputs = 2)
        val batch = Tensor.random(3, 2)
        layer.forward(batch).sum().backward()

        val (weights, bias) = layer.parameters()
        assertTrue(weights.grad.any { it != 0.0 })
        assertTrue(bias.grad.any { it != 0.0 })
    }
}