package tensor

import kotlin.math.tanh
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class TensorOpsTest {

    @Test
    fun `zeros creates correctly shaped tensor of zeros`() {
        val t = Tensor.zeros(2, 3)
        assertEquals(Shape(2, 3), t.shape)
        assertEquals(List(6) { 0.0 }, t.data.toList())
    }

    @Test
    fun `of and get round-trip row-major data`() {
        val t = Tensor.of(2, 3, doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
        assertEquals(1.0, t[0, 0])
        assertEquals(2.0, t[0, 1])
        assertEquals(3.0, t[0, 2])
        assertEquals(4.0, t[1, 0])
        assertEquals(6.0, t[1, 2])
    }

    @Test
    fun `fromRows builds tensor from row vectors`() {
        val t = Tensor.fromRows(doubleArrayOf(1.0, 2.0), doubleArrayOf(3.0, 4.0))
        assertEquals(Shape(2, 2), t.shape)
        assertEquals(3.0, t[1, 0])
    }

    @Test
    fun `elementwise add matches hand-computed sum`() {
        val a = Tensor.of(2, 2, doubleArrayOf(1.0, 2.0, 3.0, 4.0))
        val b = Tensor.of(2, 2, doubleArrayOf(10.0, 20.0, 30.0, 40.0))
        val c = a + b
        assertEquals(listOf(11.0, 22.0, 33.0, 44.0), c.data.toList())
    }

    @Test
    fun `broadcast add applies bias row to every batch row`() {
        val batch = Tensor.of(2, 2, doubleArrayOf(1.0, 2.0, 3.0, 4.0))
        val bias = Tensor.of(1, 2, doubleArrayOf(100.0, 200.0))
        val out = batch + bias
        assertEquals(listOf(101.0, 202.0, 103.0, 204.0), out.data.toList())
    }

    @Test
    fun `add throws on incompatible shapes`() {
        val a = Tensor.zeros(2, 3)
        val b = Tensor.zeros(3, 2)
        assertFailsWith<IllegalArgumentException> { a + b }
    }

    @Test
    fun `elementwise multiply matches hand-computed hadamard product`() {
        val a = Tensor.of(1, 3, doubleArrayOf(1.0, 2.0, 3.0))
        val b = Tensor.of(1, 3, doubleArrayOf(4.0, 5.0, 6.0))
        val c = a * b
        assertEquals(listOf(4.0, 10.0, 18.0), c.data.toList())
    }

    @Test
    fun `elementwise multiply throws on shape mismatch`() {
        val a = Tensor.zeros(1, 3)
        val b = Tensor.zeros(1, 4)
        assertFailsWith<IllegalArgumentException> { a * b }
    }

    @Test
    fun `matmul matches hand-computed result`() {
        val a = Tensor.of(2, 2, doubleArrayOf(1.0, 2.0, 3.0, 4.0))
        val identity = Tensor.of(2, 2, doubleArrayOf(1.0, 0.0, 0.0, 1.0))
        val unchanged = a.matmul(identity)
        assertEquals(a.data.toList(), unchanged.data.toList())

        val b = Tensor.of(2, 2, doubleArrayOf(5.0, 6.0, 7.0, 8.0))
        val product = a.matmul(b)
        // [1,2;3,4] x [5,6;7,8] = [1*5+2*7, 1*6+2*8; 3*5+4*7, 3*6+4*8] = [19,22;43,50]
        assertEquals(listOf(19.0, 22.0, 43.0, 50.0), product.data.toList())
    }

    @Test
    fun `matmul throws on inner dimension mismatch`() {
        val a = Tensor.zeros(2, 3)
        val b = Tensor.zeros(2, 3)
        assertFailsWith<IllegalArgumentException> { a.matmul(b) }
    }

    @Test
    fun `tanh matches kotlin math tanh elementwise`() {
        val x = Tensor.of(1, 3, doubleArrayOf(-1.0, 0.0, 1.0))
        val out = x.tanh()
        for (i in 0 until 3) {
            assertEquals(tanh(x.data[i]), out.data[i], 1e-12)
        }
    }

    @Test
    fun `relu zeroes negative values and passes through positive ones`() {
        val x = Tensor.of(1, 3, doubleArrayOf(-2.0, 0.0, 2.0))
        val out = x.relu()
        assertEquals(listOf(0.0, 0.0, 2.0), out.data.toList())
    }

    @Test
    fun `pow matches hand-computed power`() {
        val x = Tensor.of(1, 2, doubleArrayOf(2.0, 3.0))
        val out = x.pow(2.0)
        assertEquals(listOf(4.0, 9.0), out.data.toList())
    }

    @Test
    fun `sum reduces to total`() {
        val x = Tensor.of(2, 2, doubleArrayOf(1.0, 2.0, 3.0, 4.0))
        val out = x.sum()
        assertEquals(Shape(1, 1), out.shape)
        assertEquals(10.0, out.data[0])
    }
}