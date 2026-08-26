package nn

import autograd.Value

/**
 * Which squashing function a layer's neurons apply to their weighted sum.
 *
 * An enum (not a sealed class) because every variant is just a fixed,
 * dataless behavior - contrast with something like `Op` in Value.kt,
 * where a sealed class earns its keep because each case carries its own
 * distinct backward-pass logic.
 */
enum class Activation {
    LINEAR,
    TANH;

    fun apply(x: Value): Value = when (this) {
        LINEAR -> x
        TANH -> x.tanh()
    }
}