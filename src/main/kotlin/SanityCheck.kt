import autograd.Value

/**
 * Quick sanity check: verifies backprop against known derivatives
 * by hand, before trusting the engine for anything bigger.
 *
 * f(x) = x^2 + 2x, at x = 3
 * df/dx = 2x + 2 = 8 at x = 3  <- this is what we expect grad to equal
 */
fun main() {
    val x = Value(3.0)
    val y = x.pow(2.0) + x * 2.0

    y.backward()

    println("y.data = ${y.data}   (expected 15.0)")
    println("x.grad = ${x.grad}   (expected 8.0)")

    // A second check with tanh, mimicking a single neuron: tanh(w*x + b)
    val w = Value(0.5)
    val b = Value(0.1)
    val x2 = Value(1.0)
    val out = (w * x2 + b).tanh()
    out.backward()

    println("\nneuron output = ${out.data}")
    println("gradient wrt w = ${w.grad}")
    println("gradient wrt b = ${b.grad}")
}