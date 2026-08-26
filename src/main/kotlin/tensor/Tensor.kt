package tensor

import kotlin.math.tanh
import kotlin.random.Random

data class Shape(val rows: Int, val cols: Int) {
    val size: Int get() = rows * cols
}

/**
 * A 2D tensor that tracks the computation graph it's part of, so
 * gradients can be computed automatically via backpropagation - the
 * same idea as autograd.Value, generalized from one Double to a whole
 * [rows x cols] matrix per node, so a full batch's forward/backward
 * pass is a handful of matrix operations instead of thousands of
 * individual scalar ones.
 *
 * Deliberately NOT a data class: backward()'s topological sort needs
 * reference identity to detect already-visited graph nodes. The value
 * equality a data class would give for free could silently merge two
 * different nodes that happen to hold equal data - e.g. two zero
 * tensors - corrupting the topo order. Same reason Value isn't a data
 * class.
 */
class Tensor(
    val data: DoubleArray,
    val rows: Int,
    val cols: Int,
    private val children: List<Tensor> = emptyList(),
    private val op: String = ""
) {
    init {
        require(data.size == rows * cols) {
            "data has ${data.size} elements, expected $rows x $cols = ${rows * cols}"
        }
    }

    val shape: Shape get() = Shape(rows, cols)
    val grad: DoubleArray = DoubleArray(rows * cols)
    private var backwardFn: () -> Unit = {}

    private fun index(r: Int, c: Int) = r * cols + c

    operator fun get(r: Int, c: Int): Double = data[index(r, c)]

    fun zeroGrad() = grad.fill(0.0)

    companion object {
        fun zeros(rows: Int, cols: Int): Tensor = Tensor(DoubleArray(rows * cols), rows, cols)

        fun random(rows: Int, cols: Int, range: ClosedFloatingPointRange<Double> = -1.0..1.0): Tensor =
            Tensor(DoubleArray(rows * cols) { Random.nextDouble(range.start, range.endInclusive) }, rows, cols)

        fun of(rows: Int, cols: Int, values: DoubleArray): Tensor = Tensor(values.copyOf(), rows, cols)

        fun fromRows(vararg rows: DoubleArray): Tensor {
            require(rows.isNotEmpty()) { "fromRows needs at least one row" }
            val cols = rows[0].size
            require(rows.all { it.size == cols }) { "All rows must have the same length" }
            val data = DoubleArray(rows.size * cols)
            for (r in rows.indices) {
                rows[r].copyInto(data, destinationOffset = r * cols)
            }
            return Tensor(data, rows.size, cols)
        }
    }

    operator fun plus(other: Tensor): Tensor = when {
        shape == other.shape -> elementwiseAdd(other)
        cols == other.cols && other.rows == 1 -> addBiasBroadcast(other)
        cols == other.cols && rows == 1 -> other.addBiasBroadcast(this)
        else -> throw IllegalArgumentException("Cannot add $shape and ${other.shape}")
    }

    private fun elementwiseAdd(other: Tensor): Tensor {
        val outData = DoubleArray(data.size) { i -> data[i] + other.data[i] }
        val out = Tensor(outData, rows, cols, listOf(this, other), "+")
        out.backwardFn = {
            for (i in data.indices) {
                this.grad[i] += out.grad[i]
                other.grad[i] += out.grad[i]
            }
        }
        return out
    }

    /** this: [rows, cols], bias: [1, cols] - broadcasts bias across every row. */
    private fun addBiasBroadcast(bias: Tensor): Tensor {
        val outData = DoubleArray(data.size)
        for (r in 0 until rows) {
            for (c in 0 until cols) {
                outData[index(r, c)] = this[r, c] + bias[0, c]
            }
        }
        val out = Tensor(outData, rows, cols, listOf(this, bias), "+broadcast")
        out.backwardFn = {
            for (r in 0 until rows) {
                for (c in 0 until cols) {
                    val g = out.grad[index(r, c)]
                    this.grad[index(r, c)] += g
                    bias.grad[c] += g // sum over the broadcast (row) dimension
                }
            }
        }
        return out
    }

    operator fun times(other: Tensor): Tensor {
        require(shape == other.shape) { "Cannot elementwise-multiply $shape and ${other.shape}" }
        val outData = DoubleArray(data.size) { i -> data[i] * other.data[i] }
        val out = Tensor(outData, rows, cols, listOf(this, other), "*")
        out.backwardFn = {
            for (i in data.indices) {
                this.grad[i] += other.data[i] * out.grad[i]
                other.grad[i] += this.data[i] * out.grad[i]
            }
        }
        return out
    }

    operator fun times(scalar: Double): Tensor {
        val outData = DoubleArray(data.size) { i -> data[i] * scalar }
        val out = Tensor(outData, rows, cols, listOf(this), "*scalar")
        out.backwardFn = {
            for (i in data.indices) {
                this.grad[i] += scalar * out.grad[i]
            }
        }
        return out
    }

    operator fun unaryMinus(): Tensor = this * -1.0

    operator fun minus(other: Tensor): Tensor = this + (-other)

    fun matmul(other: Tensor): Tensor {
        require(cols == other.rows) { "Cannot matmul $shape and ${other.shape}" }
        val m = rows
        val k = cols
        val n = other.cols
        val outData = DoubleArray(m * n)
        for (i in 0 until m) {
            for (j in 0 until n) {
                var sum = 0.0
                for (p in 0 until k) {
                    sum += this[i, p] * other[p, j]
                }
                outData[i * n + j] = sum
            }
        }
        val out = Tensor(outData, m, n, listOf(this, other), "matmul")
        out.backwardFn = {
            // dA = dC @ B^T : dA[i,p] += sum_j dC[i,j] * B[p,j]
            for (i in 0 until m) {
                for (p in 0 until k) {
                    var sum = 0.0
                    for (j in 0 until n) {
                        sum += out.grad[i * n + j] * other[p, j]
                    }
                    this.grad[i * k + p] += sum
                }
            }
            // dB = A^T @ dC : dB[p,j] += sum_i A[i,p] * dC[i,j]
            for (p in 0 until k) {
                for (j in 0 until n) {
                    var sum = 0.0
                    for (i in 0 until m) {
                        sum += this[i, p] * out.grad[i * n + j]
                    }
                    other.grad[p * n + j] += sum
                }
            }
        }
        return out
    }

    fun pow(n: Double): Tensor {
        val outData = DoubleArray(data.size) { i -> Math.pow(data[i], n) }
        val out = Tensor(outData, rows, cols, listOf(this), "pow")
        out.backwardFn = {
            for (i in data.indices) {
                this.grad[i] += n * Math.pow(data[i], n - 1) * out.grad[i]
            }
        }
        return out
    }

    fun tanh(): Tensor {
        val outData = DoubleArray(data.size) { i -> tanh(data[i]) }
        val out = Tensor(outData, rows, cols, listOf(this), "tanh")
        out.backwardFn = {
            for (i in data.indices) {
                val t = outData[i]
                this.grad[i] += (1 - t * t) * out.grad[i]
            }
        }
        return out
    }

    fun relu(): Tensor {
        val outData = DoubleArray(data.size) { i -> if (data[i] < 0) 0.0 else data[i] }
        val out = Tensor(outData, rows, cols, listOf(this), "relu")
        out.backwardFn = {
            for (i in data.indices) {
                this.grad[i] += (if (outData[i] > 0) 1.0 else 0.0) * out.grad[i]
            }
        }
        return out
    }

    /** Reduces every element to a single 1x1 total. */
    fun sum(): Tensor {
        val total = data.sum()
        val out = Tensor(doubleArrayOf(total), 1, 1, listOf(this), "sum")
        out.backwardFn = {
            val g = out.grad[0]
            for (i in data.indices) {
                this.grad[i] += g
            }
        }
        return out
    }

    /**
     * Runs backpropagation from this scalar (1x1) node. Builds a
     * topological order first, then walks it in reverse, calling each
     * node's local backward function to accumulate gradients - same
     * structure as Value.backward().
     */
    fun backward() {
        require(rows == 1 && cols == 1) { "backward() requires a scalar (1x1) tensor, got $shape" }

        val topoOrder = mutableListOf<Tensor>()
        val visited = mutableSetOf<Tensor>()

        fun buildTopo(t: Tensor) {
            if (t !in visited) {
                visited.add(t)
                for (child in t.children) {
                    buildTopo(child)
                }
                topoOrder.add(t)
            }
        }
        buildTopo(this)

        grad[0] = 1.0
        for (node in topoOrder.reversed()) {
            node.backwardFn()
        }
    }

    override fun toString(): String = "Tensor(shape=$shape, data=${data.toList()})"
}