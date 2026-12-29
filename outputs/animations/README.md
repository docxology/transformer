# Animation examples

Open the [bundled subway map](subway_map_validated.gif) to see the model
graph. To generate a separate example from the project root, run

```bash
MPLBACKEND=Agg python scripts/generate_subway_map.py --config debug --seq-len 6 --output outputs/animations/demo.gif
```

The [visualization guide](../../docs/guides/visualization.md) shows how to
create a GIF from your own captured state and set the frame count.
