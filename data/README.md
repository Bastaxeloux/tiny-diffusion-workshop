# Image dataset

`example_shape.png` is a free workshop placeholder used to test the complete
image-to-points workflow.

Before the workshop, add the official black-and-white CNRS image as:

```text
data/cnrs_logo.png
```

Prefer:

- a high-contrast PNG;
- a white background;
- a dark logo or silhouette;
- no confidential information.

Convert it with:

```bash
python -m tiny_diffusion.image_to_points \
  data/cnrs_logo.png data/cnrs_points.npy \
  --preview outputs/cnrs_points.png
```

