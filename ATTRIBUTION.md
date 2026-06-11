# Attribution

This repository is a clean-room teaching implementation of a diffusion model
for 2D point clouds.

The project concept and the choice of a dinosaur-shaped dataset were inspired
by:

- Tanel Pärnamaa, [tiny-diffusion](https://github.com/tanelp/tiny-diffusion)
- Alberto Cairo's original Datasaurus dataset, distributed in the MIT-licensed
  [datasauRus package](https://github.com/jumpingrivers/datasauRus)
- Justin Matejka and George Fitzmaurice,
  [Same Stats, Different Graphs](https://www.autodesk.com/research/publications/same-stats-different-graphs)

`data/datasaurus_dino.tsv` contains the `dino` rows extracted from the
package's official `DatasaurusDozen-Long.tsv` file. The coordinates are kept
unchanged in the source file and normalized only when loaded for training.

The upstream `tiny-diffusion` repository did not declare a software license
when this workshop project was prepared on June 11, 2026. Its source code was
therefore inspected only to understand the public interface and was not copied
into this implementation.
