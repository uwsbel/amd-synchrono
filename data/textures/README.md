# Textures

Tileable detail textures for the ground and rock materials, copied from TerrainGen's `assets/textures`.

| Files | Source | License |
| --- | --- | --- |
| `moon_01_diff_4k.jpg`, `moon_01_nor_gl_4k.exr` | Poly Haven, "Moon 01" by Greg Zaal, Rico Cilliers and Jenelle van Heerden (photography) and Dario Barresi (processing), <https://polyhaven.com/a/moon_01> | CC0 1.0 |
| `seaside_rock_diff_2k.png`, `seaside_rock_nor_gl_2k.exr` | Poly Haven, "Seaside Rock", <https://polyhaven.com/a/seaside_rock> | CC0 1.0 |

The Moon 01 maps (4096 x 4096, diffuse in sRGB and an OpenGL normal map) are the regolith detail layer the batch renderer tiles over the ground. The Seaside Rock maps (2048 x 2048) texture the rocks and boulders. `TextureFile()` in `src/MaterialUtils.cpp` looks them up here.
