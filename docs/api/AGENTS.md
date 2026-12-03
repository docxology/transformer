# API documentation maintenance

Start with the [API index](README.md). Check callable names against the
[package exports](../../src/visualization/__init__.py) and signatures against
their implementations. Describe tensor axes and zero-based indices where they
affect a call. Identify which calls return a figure, return an array, or write
a file. Keep runnable examples in the [visualization guide](../guides/visualization.md).
