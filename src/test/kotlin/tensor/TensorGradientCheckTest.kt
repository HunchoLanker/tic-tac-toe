package tensor

import kotlin.test.Test
import kotlin.test.assertEquals

class TensorGradientCheckTest {

    /**
     * Central-difference numerical gradient of loss(x) with respect to
     * every element of x - a ground truth for checking backward()'s
     * analytic result that doesn't depend on backward() at all.
     */
    private fun numericalGradient(x: Tensor, epsilon: Double = 1e-4, loss: (Tensor) -> Tensor): DoubleArray {
        val grad = DoubleArray(x.data.size)
        for (i in x.data.indices) {
            val original = x.data[i]

            x.data[i] = original + epsilon
            val plus = loss(Tensor.of(x.rows, x.cols, x.data)).data[0]

            x.data[i] = original - epsilon
            val minus = loss(Tensor.of(x.rows, x.cols, x.data)).data[0]

            x.data[i] = original
            grad[i] = (plus - minus) / (2 * epsilon)
        }
        return grad
    }

    private fun assertGradientMatches(analytic: DoubleArray, numerical: DoubleArray, tolerance: Double = 1e-4) {
        assertEquals(analytic.size, numerical.size)
        for (i in analytic.indices) {
            assertEquals(numerical[i], analytic[i], tolerance, "gradient mismatch at index $i")
        }
    }

    @Test
    fun `broadcast add gradient matches numerical gradient wrt both operands`() {
        val batchData = doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        val biasData = doubleArrayOf(0.5, -0.5, 1.5)

        val batch = Tensor.of(2, 3, batchData)
        val bias = Tensor.of(1, 3, biasData)
        (batch + bias).sum().backward()

        val numBatchGrad = numericalGradient(Tensor.of(2, 3, batchData)) { x -> (x + Tensor.of(1, 3, biasData)).sum() }
        val numBiasGrad = numericalGradient(Tensor.of(1, 3, biasData)) { b -> (Tensor.of(2, 3, batchData) + b).sum() }

        assertGradientMatches(batch.grad, numBatchGrad)
        assertGradientMatches(bias.grad, numBiasGrad)
    }

    @Test
    fun `elementwise multiply gradient matches numerical gradient`() {
        val aData = doubleArrayOf(1.0, 2.0, 3.0, 4.0)
        val bData = doubleArrayOf(5.0, 6.0, 7.0, 8.0)

        val a = Tensor.of(2, 2, aData)
        val b = Tensor.of(2, 2, bData)
        (a * b).sum().backward()

        val numAGrad = numericalGradient(Tensor.of(2, 2, aData)) { x -> (x * Tensor.of(2, 2, bData)).sum() }
        val numBGrad = numericalGradient(Tensor.of(2, 2, bData)) { x -> (Tensor.of(2, 2, aData) * x).sum() }

        assertGradientMatches(a.grad, numAGrad)
        assertGradientMatches(b.grad, numBGrad)
    }

    @Test
    fun `matmul gradient matches numerical gradient wrt both operands`() {
        val aData = doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0) // 2x3
        val bData = doubleArrayOf(0.5, 1.5, -0.5, 2.0, 1.0, -1.0) // 3x2

        val a = Tensor.of(2, 3, aData)
        val b = Tensor.of(3, 2, bData)
        a.matmul(b).sum().backward()

        val numAGrad = numericalGradient(Tensor.of(2, 3, aData)) { x -> x.matmul(Tensor.of(3, 2, bData)).sum() }
        val numBGrad = numericalGradient(Tensor.of(3, 2, bData)) { x -> Tensor.of(2, 3, aData).matmul(x).sum() }

        assertGradientMatches(a.grad, numAGrad)
        assertGradientMatches(b.grad, numBGrad)
    }

    @Test
    fun `tanh gradient matches numerical gradient`() {
        val xData = doubleArrayOf(-1.0, 0.3, 0.8)
        val x = Tensor.of(1, 3, xData)
        x.tanh().sum().backward()

        val numGrad = numericalGradient(Tensor.of(1, 3, xData)) { t -> t.tanh().sum() }
        assertGradientMatches(x.grad, numGrad)
    }

    @Test
    fun `relu gradient matches numerical gradient away from the kink`() {
        val xData = doubleArrayOf(-2.0, 3.0, 5.0)
        val x = Tensor.of(1, 3, xData)
        x.relu().sum().backward()

        val numGrad = numericalGradient(Tensor.of(1, 3, xData)) { t -> t.relu().sum() }
        assertGradientMatches(x.grad, numGrad)
    }

    @Test
    fun `pow gradient matches numerical gradient`() {
        val xData = doubleArrayOf(2.0, 3.0, -1.5)
        val x = Tensor.of(1, 3, xData)
        x.pow(3.0).sum().backward()

        val numGrad = numericalGradient(Tensor.of(1, 3, xData)) { t -> t.pow(3.0).sum() }
        assertGradientMatches(x.grad, numGrad)
    }

    @Test
    fun `sum gradient is all ones`() {
        val xData = doubleArrayOf(1.0, 2.0, 3.0, 4.0)
        val x = Tensor.of(2, 2, xData)
        x.sum().backward()
        assertEquals(listOf(1.0, 1.0, 1.0, 1.0), x.grad.toList())
    }

    @Test
    fun `composed two-layer expression gradient matches numerical gradient`() {
        // matmul -> broadcast add -> tanh -> matmul -> broadcast add -> sum,
        // shaped exactly like a 2-layer MLP forward pass - catches
        // topo-sort/graph-wiring bugs that per-op checks alone would miss.
        fun forward(x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor): Tensor {
            val hidden = (x.matmul(w1) + b1).tanh()
            val output = hidden.matmul(w2) + b2
            return output.sum()
        }

        val xData = doubleArrayOf(0.5, -0.3, 0.8, 0.1, -0.6, 0.2) // 2x3 batch
        val w1 = Tensor.of(3, 4, doubleArrayOf(0.2, -0.1, 0.4, 0.3, -0.2, 0.1, 0.5, -0.4, 0.3, 0.2, -0.3, 0.1))
        val b1 = Tensor.of(1, 4, doubleArrayOf(0.1, -0.1, 0.2, 0.0))
        val w2 = Tensor.of(4, 2, doubleArrayOf(0.3, -0.2, 0.1, 0.4, -0.1, 0.2, 0.05, -0.05))
        val b2 = Tensor.of(1, 2, doubleArrayOf(0.0, 0.1))

        val x = Tensor.of(2, 3, xData)
        forward(x, w1, b1, w2, b2).backward()

        val numXGrad = numericalGradient(Tensor.of(2, 3, xData)) { t -> forward(t, w1, b1, w2, b2) }
        assertGradientMatches(x.grad, numXGrad, tolerance = 1e-3)
    }
}