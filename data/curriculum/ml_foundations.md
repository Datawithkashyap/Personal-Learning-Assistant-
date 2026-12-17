# [concept: ml.calculus.derivatives] Derivatives & Rates of Change
A derivative measures how a function's output changes with respect to a small change in its input. In machine learning, derivatives tell us the slope of the loss surface so gradient descent knows which direction reduces error.

# [concept: ml.calculus.chain_rule] The Chain Rule for Composite Functions
When a function is nested, such as L(g(w)), the chain rule states that dL/dw = (dL/dg) * (dg/dw). A common misconception is adding the derivatives instead of multiplying them, or forgetting to evaluate the inner function at its current value.

# [concept: ml.backprop.gradients] Backpropagation Through Layers
Backpropagation applies the chain rule recursively from the final loss layer backward to earlier weights. Each layer caches its forward activations so it can compute local gradients without recomputing the entire forward pass.
