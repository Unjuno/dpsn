# DPSN/1 JSON Lines

One UTF-8 JSON object per complete newline. The initial header contains metadata, immutable graph and fixed display scales. Each edge is identified by its tensor name and index. Bias edges originate from explicit constant-one nodes.

A frame contains step (optimizer step), elapsed_s, weight, gradient, delta, activation, and metrics. Edge vectors follow header.graph.edges order. Activation follows header.graph.nodes order. Units: all tensor values and metrics are dimensionless in this experiment; elapsed_s is seconds. Weight and activation are post-step, gradient is the last pre-step backward pass, delta is the observed difference across that single optimizer step. It is not a cumulative change over the sampling interval. At step 0, gradient/delta and train_loss_pre are null. The displayed loss from the training batch is pre-step; fixed-probe evaluation is post-step. Activations are means of absolute values, not signed values or causal scores.

Scales are absolute and frozen across all frames. Saturation is visible. The viewer uses fixed coordinates and permits rotating the camera without rearranging the graph. It does not interpolate data between recorded frames.

A nonfinite training event is recorded as a separate event line and training stops. A partially written trailing line is ignored during live reads. File polling reloads the whole run and is intended only for small experiments. Larger models will need chunked storage, incremental transport, and a versioned aggregation schema.
