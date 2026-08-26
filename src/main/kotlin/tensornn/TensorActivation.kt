package tensornn

import tensor.Tensor

enum class TensorActivation {
    LINEAR,
    TANH,
    RELU;

    fun apply(x: Tensor): Tensor = when (this) {
        LINEAR -> x
        TANH -> x.tanh()
        RELU -> x.relu()
    }
}