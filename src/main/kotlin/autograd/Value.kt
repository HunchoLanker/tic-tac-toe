package autograd

import kotlin.math.exp
import kotlin.math.tanh

/**
 * A scalar value that tracks the computation graph it's part of,
 * so gradients can be computed automatically via backpropagation.
 *
 * This mirrors the core idea behind micrograd / PyTorch's autograd,
 * just scaled down to scalars and written in Kotlin.
 */
class Value(
    var data: Double,
    private val children: List<Value> = emptyList(),
    private val op: String = "",
    private val label: String = ""
) {
    var grad: Double = 0.0
    private var backwardFn: () -> Unit = {}

    fun zeroGrad() {
        grad = 0.0
    }

    operator fun plus(other: Value): Value {
        val out = Value(this.data + other.data, listOf(this, other), "+")
        out.backwardFn = {
            this.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        }
        return out
    }

    operator fun plus(other: Double): Value = this + Value(other)

    operator fun times(other: Value): Value {
        val out = Value(this.data * other.data, listOf(this, other), "*")
        out.backwardFn = {
            this.grad += other.data * out.grad
            other.grad += this.data * out.grad
        }
        return out
    }

    operator fun times(other: Double): Value = this * Value(other)

    operator fun unaryMinus(): Value = this * -1.0

    operator fun minus(other: Value): Value = this + (-other)

    operator fun minus(other: Double): Value = this + (-other)

    fun pow(n: Double): Value {
        val out = Value(Math.pow(this.data, n), listOf(this), "pow")
        out.backwardFn = {
            this.grad += n * Math.pow(this.data, n - 1) * out.grad
        }
        return out
    }

    fun tanh(): Value {
        val t = tanh(this.data)
        val out = Value(t, listOf(this), "tanh")
        out.backwardFn = {
            this.grad += (1 - t * t) * out.grad
        }
        return out
    }

    fun relu(): Value {
        val out = Value(if (this.data < 0) 0.0 else this.data, listOf(this), "relu")
        out.backwardFn = {
            this.grad += (if (out.data > 0) 1.0 else 0.0) * out.grad
        }
        return out
    }

    fun exp(): Value {
        val e = exp(this.data)
        val out = Value(e, listOf(this), "exp")
        out.backwardFn = {
            this.grad += e * out.grad
        }
        return out
    }

    /**
     * Runs backpropagation from this node. Builds a topological order
     * of the graph first, then walks it in reverse, calling each
     * node's local backward function to accumulate gradients.
     */
    fun backward() {
        val topoOrder = mutableListOf<Value>()
        val visited = mutableSetOf<Value>()

        fun buildTopo(v: Value) {
            if (v !in visited) {
                visited.add(v)
                for (child in v.children) {
                    buildTopo(child)
                }
                topoOrder.add(v)
            }
        }
        buildTopo(this)

        this.grad = 1.0
        for (node in topoOrder.reversed()) {
            node.backwardFn()
        }
    }

    override fun toString(): String = "Value(data=$data, grad=$grad)"
}