# Third-party notices

Pocket wind tunnel itself is under the MIT licence (see `LICENSE`). It uses the
work of others, listed here.

## Shipped with the site

### Routed Gothic (typeface)

Copyright (c) 2017, Darren Embry (<https://webonastick.com/>), with Reserved
Font Name Routed Gothic. Licensed under the SIL Open Font License, Version 1.1.

The font file `src/fonts/routed-gothic.ttf` is the original, unmodified file
from <https://webonastick.com/fonts/routed-gothic/>. The full licence text is in
`public/fonts/routed-gothic-LICENSE.md`, and is served with the site at
`/fonts/routed-gothic-LICENSE.md`.

Nothing else from a third party is in the built site: the simulation, the
shaders and the interface are written for this project and the build has no
runtime dependencies.

## Used to build and test (not shipped)

| Package | Licence | Copyright | Source |
| --- | --- | --- | --- |
| [vite](https://vite.dev) | MIT | Copyright (c) 2019-present, VoidZero Inc. and Vite contributors | <https://github.com/vitejs/vite> |
| [typescript](https://www.typescriptlang.org) | Apache-2.0 | Copyright (c) Microsoft Corporation | <https://github.com/microsoft/TypeScript> |
| [vitest](https://vitest.dev) | MIT | Copyright (c) 2021-present, VoidZero Inc. and Vitest contributors | <https://github.com/vitest-dev/vitest> |
| [playwright](https://playwright.dev) | Apache-2.0 | Portions Copyright (c) Microsoft Corporation, portions Copyright 2017 Google Inc. | <https://github.com/microsoft/playwright> |
| [@webgpu/types](https://github.com/gpuweb/types) | BSD-3-Clause | Copyright 2022 WebGPU Developers | <https://github.com/gpuweb/types> |

These packages bring in further packages of their own. `npm ls --all` lists
them, and each carries its licence in its folder under `node_modules`.

## Methods

Not code, but the ideas the simulation is built on:

- The cumulant collision: M. Geier, M. Schönherr, A. Pasquali and M. Krafczyk,
  "The cumulant lattice Boltzmann equation in three dimensions: theory and
  validation", Computers & Mathematics with Applications 70 (2015).
- The eddy viscosity for swirls smaller than a cell: J. Smagorinsky (1963), and
  in lattice Boltzmann form S. Hou, J. Sterling, S. Chen and G. Doolen (1996).
- Forces by momentum exchange: A. J. C. Ladd, Journal of Fluid Mechanics 271
  (1994).
- The wing section is a NACA 4415, from the four-digit series published by the
  US National Advisory Committee for Aeronautics in 1933.
