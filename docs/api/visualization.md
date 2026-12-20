# Visualization API

This page covers six entry points used in the visualization guide. See
[src.visualization](../../src/visualization/__init__.py) for the complete export
list. Select layers, heads, and token positions with zero-based indices.

## Attention heatmaps

Both functions take a PyTorch tensor for one layer with axes
`[batch, head, query, key]` or `[head, query, key]`. A batched input uses sample
zero. Supply square attention matrices with at least one head. `tokens` sets
the labels for both query and key positions. The default labels are `T0`,
`T1`, and so on.

| Function | Return and file effects |
| --- | --- |
| `visualize_attention(attention_weights, layer_idx=0, tokens=None, figsize=(12, 10), save_path=None)` | Returns a Matplotlib `Figure` with a heatmap per head. `layer_idx` labels the title. Select the layer first with `state.get_attention_weights(layer_idx)`. A save path writes a 300 dpi figure. |
| `plot_attention_heads(attention_weights, tokens=None, head_indices=None, save_path=None)` | Returns a Plotly `Figure`. By default it plots every head. Supply a nonempty list of head indices to select panels. A save path writes HTML. |

## Captured residual and Q/K/V views

Pass a `TransformerState` from a forward pass with state capture enabled. The
two functions return Matplotlib `Figure` objects and write a 300 dpi figure
when given a save path.

| Function | Data plotted |
| --- | --- |
| `visualize_residual_stream(state, position_idx=0, save_path=None)` | Sample zero at the selected token position, from embeddings through the post-FFN residual of each layer. |
| `visualize_kv_stream(state, layer_idx=0, head_idx=0, save_path=None)` | Sample zero of the selected layer's query, key, and value projections. The capture axes are `[batch, position, model_feature]`. `head_idx` labels the title while each panel uses the full model-feature axis. |

## Path grid and animation

| Function | Return and file effects |
| --- | --- |
| `visualize_path_grid(n_layers, seq_len, start, end)` | Returns a NumPy array of shape `(n_layers, seq_len)`. Use in-bounds `(layer, position)` endpoints with each end index at least its corresponding start index. Cells inside that rectangle count grid paths through each cell. Other cells remain zero. |
| `create_subway_map_animation(state, save_path='outputs/animations/subway_map.gif', style='network', show_token_flow=True, show_attention_flow=True, fps=10, duration_seconds=10, resolution=(1920, 1080))` | Saves a GIF with Pillow and returns a Matplotlib `FuncAnimation`. Resolution is in pixels and the renderer creates `fps * duration_seconds` frames. Choose `network`, `subway`, or `circuit` styling. The two flow flags control what the animation draws. |

Create the output directory before saving figures or animations. Supply valid
tensor shapes and indices. The plotting helpers index the supplied arrays
directly. When the subway graph validator is available, the animation function
runs it after writing the GIF and reports its verdict to stdout.

Use the [visualization guide](../guides/visualization.md) for runnable examples
and the [theory guide](../theory/README.md) for interpretation.
