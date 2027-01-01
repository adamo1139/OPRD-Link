"""Approximate dense model FLOPs for D66 and D67, excluding auxiliary operations."""


def estimate(
    config,
    transformer_parameters,
    vocab,
    prompt,
    response,
    batch,
    seconds,
    gpus,
    peak_tflops,
):
    if (
        min(
            transformer_parameters,
            vocab,
            prompt,
            response,
            batch,
            seconds,
            gpus,
            peak_tflops,
        )
        <= 0
    ):
        raise ValueError("MFU inputs must be positive")
    layers, width = config.num_hidden_layers, config.hidden_size
    length = prompt + response
    # One student and one teacher forward plus two student backward passes.
    train_forward = (
        2 * transformer_parameters * length + 2 * layers * width * length * (length + 1)
    )
    # Cached decoding computes the prompt once and one token per subsequent call.
    generated_inputs = prompt + response - 1
    pairs = prompt * (prompt + 1) + (response - 1) * (2 * prompt + response)
    rollout = 2 * transformer_parameters * generated_inputs + 2 * layers * width * pairs
    output_head = 2 * width * vocab * response
    flops = batch * (6 * train_forward + rollout + output_head)
    return flops, flops / seconds / (gpus * peak_tflops * 1e12)
