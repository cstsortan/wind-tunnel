# Pocket wind tunnel

Draw any shape and watch the air bend around it. A real fluid simulation that
runs on the graphics chip of a phone, with a live drag number.

**Try it: <https://wind-tunnel.tsortanidis.app>**

<p>
  <img src="docs/phone.jpg" alt="The wind tunnel on a phone: smoke lines bend around a race car and curl into a wake behind it. A label reads its drag." width="270">
  <img src="docs/desktop.jpg" alt="The wind tunnel on a computer: a cyclist in the wind with a wide swirling wake." width="560">
</p>

## What you can do

- Draw walls with a finger or the mouse. An outline that closes up becomes a solid body.
- Erase, drag a whole shape somewhere else, or clear the tunnel.
- Start from a ready-made shape: a race car, a wing, a cyclist, a bridge deck, or a ball next to a teardrop of the same thickness.
- Tilt the wing too far and watch the air let go of it.
- Turn the wind up and down.
- Look at smoke streaks, speed, pressure, or spin.
- Read the drag of every shape, and the lift of the wing, as the air settles.

## How it works

The tunnel is a grid of a few hundred cells each way. The air is simulated with
the lattice Boltzmann method (D2Q9 lattice, cumulant collision, Smagorinsky eddy
viscosity), about a dozen steps for every frame on screen. Forces come from
momentum exchange: every bit of air that bounces off a shape pushes it a little.

It runs as WebGPU compute shaders where the browser has them, and as WebGL2
fragment shaders where it does not. Both are checked against a plain TypeScript
version of the same simulation, which the tests in turn hold to the physics: a
sealed box keeps its mass, an empty tunnel stays smooth at full wind, and the
drag of a cylinder lands in the range it should.

The app says plainly what is real and what is simplified, under "How it works":
it is flat, the air is much thicker than real air, the walls are close, and
shapes are staircases of square cells. Compare your shapes with each other. Do
not certify an aircraft with it.

## Run it yourself

You need [Node.js](https://nodejs.org) 22 or newer.

```sh
git clone https://github.com/cstsortan/wind-tunnel.git
cd wind-tunnel
npm install
npm run dev
```

Then open the address it prints. Add `?gl` to the address to try the WebGL2
path on a device that has WebGPU.

Other commands:

| Command | What it does |
| --- | --- |
| `npm test` | Runs the physics and drawing tests. |
| `npm run build` | Type-checks, then builds the site into `dist/`. |
| `npm run preview` | Serves the built site. |
| `npm run check:mobile` | Walks every screen at phone sizes in WebKit and fails if anything sticks out of the screen. Needs `npx playwright install webkit chromium` once, and `npm run preview` running. |

While `npm run dev` is running, `/selftest.html` compares each GPU path with the
TypeScript reference, number by number.

## Where things are

```
src/sim/      the simulation in plain TypeScript: the reference, and the constants the shaders share
src/gpu/      the same simulation as WebGPU (WGSL) and WebGL2 (GLSL) shaders, plus the smoke and the picture
src/shapes/   turning strokes and ready-made shapes into grid cells
src/world.ts  everything solid in the tunnel: draw, erase, move, tilt
src/main.ts   the page: controls, the frame loop, the drag labels
tests/        physics tests, drawing tests, and the phone-size walk
```

The site is static. `wrangler.jsonc` describes how it is served from Cloudflare
Workers static assets; any static host will do.

## Licence

[MIT](LICENSE), Christos Tsortanidis, 2026. The typeface, Routed Gothic by
Darren Embry, is under the SIL Open Font License. Everything this project
builds on is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
