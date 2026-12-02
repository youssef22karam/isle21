# Isle — Tropical Archipelago Explorer

An endless procedural archipelago rendered entirely with WebGPU (React + Vite + Tailwind shell, single-file build):
Tidewater's sea, boat, sky and lighting over island29's islands, with lakes, rivers and wetlands you can dive into.

```
npm install
npm run build        # -> dist/index.html (everything inlined)
```

Sources over 30 KB are mirrored as byte parts in `<file>.parts/` (`node tools/split.mjs` after editing a whole file,
`node tools/reassemble.mjs` to rebuild the wholes from the parts).

## What this revision changed

### The sea from the inside: kelp forests, coral reefs, mantas

`src/isle/marine/` grows the whole of [Abyssal Garden](https://github.com/youssef22karam/seakelp) over the bed of the
archipelago's sea, the way the fresh-water kelp grows in its lakes — its models, motion, colours and sound carried over
and re-cut for an endless, streamed world (the Garden was one hand-laid valley with every leaf an instance of its own;
here leaves are baked into models with three levels of detail):

| where | what grows |
| --- | --- |
| the shallows (1.5 – 12 m) | **coral reefs** in patches: branching and fan corals (reds, pinks, orange, yellow, blue, violet — they fluoresce, so they keep their colour at depth), organ-pipe tubes, barrel / vase / bowl sponges, turquoise tufts, ribbon grass, the glowing magenta ground cover |
| the shelf (7 – 34 m) | **kelp forests**: columns of three spiralling strands hung with leaves from the bed to just under the surface, crowns trailing there, gold and green specks of light adrift among them; sponges and corals on the forest floor |
| violet grottos | kelp and ribbons turn purple and iridescent |
| the deep floor | bare — the kelp stops where the light does |

A kelp column is a stack of 6 m segments (any number of bodies and a crown), so it is as tall as the water over it; one
sway function of height above the bed moves every segment, so stacks stay joined. Leaves wave along their own normals,
glow gold against the sun, and turn to mist against the mask. `MarineLife.js` adds schools of reef fish (silver-blue,
yellow, orange, electric blue) and manta rays that ring through the deeper water — vertex-stage only, nothing simulated.
`MarineAudio.js` is the Garden's procedural soundscape (rumble, surface wash, water rush, bubbles, chimes, whale calls),
heard only under water. Everything is lit by the scene's own underwater lighting (caustics, water-column colour) and
seen through the island's own underwater view (shafts of sun, scattering). Fresh water keeps its own growth.

`node tools/marine-preview.mjs out` renders the real scatter and models to PNGs with a small software rasteriser (a kelp
forest, a reef, a look up through the crowns) — to judge shapes, densities and palette without a GPU.

### Levels of detail hand over gradually — nothing pops

Level of detail used to be chosen per 32 m **cell**, by the distance of the cell's centre: a whole square of plants
swapped models at once, and a bush three metres away could be drawn with its far model because its cell's centre was
beyond the switch. Now (`Flora.js`, `FloraMaterial.js`, and the same in `marine/`):

* every plant is routed to its level by **its own distance** (re-routed every 3 m the eye moves);
* levels **cross-fade**: inside a hand-over band a plant is sent to both levels and each is drawn through the complement
  of the other's static 4×4 screen-door, so every pixel is drawn exactly once all the way through;
* each plant goes through the band a little sooner or later than its neighbours (±8 %), so no ring of change sweeps
  the forest;
* the far haze is thinned plant by plant in the shader — each comes back at its own distance, growing in — instead of
  whole cells changing their count;
* if a level's budget is full, plants go to the next coarser level *drawn whole* rather than being dropped.

### Bushes: grounded, and off the beach

* The "flying" bushes: shrub and elephant-ear stems were only built in the finest model, so every coarser one was a
  clump of leaves hanging in the air. Stems are now built at every level of detail.
* No shrub of any kind (leafy, flowering, elephant ear), banana, tree fern or wildflower grows on the sand any more:
  the sand mask is dilated one lattice step and anything on it is refused.
* Calamites is removed from the project (species, planting table, docs).

## Earlier revision: the plant cover

### Flora: every island is planted, by environment

`src/isle/flora/` covers the islands with the plant library of [tree2](https://github.com/youssef22karam/tree2), used
exactly as authored — its geometry builder (`builder.js`), every tree and plant generator (`species.js`: broadleaf in
four palettes, coconut palm, tree fern, tropical banana, mangrove, bald cypress with Spanish moss, dead snag, leafy /
flowering / elephant-ear shrubs, sedge, reed stands with cattails, lily pads with lotus blooms, cypress knees,
fallen logs, mossy rocks, wildflowers), its painted leaf atlas (`atlas.js`) and its GPU grass tufts.

What grows where (`Flora.js`) is read from the island at virtual coordinates — so a place grows the same plants every
time, across floating-origin shifts — from the very masks the ground is painted with (beach sand, bare rock, slope) and
island29's hydrology (lakes, rivers, channels, swamps, estuaries, distance to the sea, boat channels):

| environment | plants |
| --- | --- |
| beach strand | coconut palms in groves **leaning out over the sand toward the sea**, beach-grass tussocks (no bushes: shrubs keep to the soil behind the beach) |
| coastal lowland | coconut groves, bananas in clearings, shrubs, wildflower meadows |
| rainforest hills | closed broadleaf canopy (now and then a flame tree), tree ferns in humid hollows, elephant ears, shrubs, fallen logs, mossy rocks, emergent palms |
| high slopes | cloud forest: tree ferns under thinner, smaller broadleaf |
| rivers and lakes | reeds and cattails at the waterline, sedge banks, tree ferns, bananas, lily pads |
| swamps | bald cypress with Spanish moss, cypress knees, dead snags, dense sedge, reeds, elephant ears, lilies — boat channels left open |
| estuaries | mangroves on stilt roots standing in the water |

Rendering (`FloraMaterial.js`): one instanced layer per species variant and level of detail (tree2's own fine and
coarse models), streamed in 32 m cells, view-culled per pass with `engine/CellCull.js`, shadows in every cascade (the
coarse twin carries the near plants into the far cascade), tree2's wind (height-weighted sway, travelling gusts, leaf
flutter) driven by the scene's wind, alpha-tested leaf cards with foliage translucency, all lit by the scene's own
lighting. Plants shrink away at the end of their range and thin out in the haze; the grass is two GPU-rooted wrapped
grids that follow the eye and read the ground's own masks (no grass on sand, rock or under water). Draw distances,
density and budgets scale with the Quality tier.

## Earlier revision: triangles and shadows

### Triangles: far fewer, same picture

Every instanced detail layer (the rocks on land, and the kelp / reeds / stones under fresh water) used to be drawn
whole — the full disc round the camera — in the main view and then again in every shadow cascade. Most of those
triangles were clipped after their vertex work was done.

`src/isle/engine/CellCull.js` now writes each layer's instance buffer cell by cell in *sector order* (by bearing
from the eye) and every pass draws only the runs of cells whose bounds meet **that pass's own frustum**:

| pass | drawn before | drawn now |
| --- | --- | --- |
| main view, landscape | 100 % of the disc | ~28–34 % |
| main view, portrait phone | 100 % | ~11–16 % |
| shadow cascade 0 (near, every frame) | every near caster | ~4 % of them |
| shadow cascade 1 (every 2nd frame) | every near caster | ~27 % |
| shadow cascade 2 (every 4th frame) | every near caster, full detail | far-LOD stand-ins (about 1/8 of the triangles) |

Nothing visible is dropped: a cell's bounds hold every instance at its largest scale and full geometric reach.
Densities, draw distances, LOD distances and capacities are untouched,
and the water is not involved at all.

Also: the ground is drawn *after* what stands on it (early depth rejection instead of shading hidden terrain), the HUD
only touches the DOM when something changed, and the always-visible controls no longer blur the canvas behind them.

The menu (☰) shows a live `triangles · draws / frame` read-out under **Quality**.

### Shadows: cheaper, cleaner

* Near cascade: contact-hardening filter in 5 depth loads + 8 bilinear comparisons (was 9 + 12 unfiltered loads), with
  a fixed dither — the old per-frame noise expected a temporal resolve this build does not have, and boiled.
* Other cascades and the water: a 3×3 tent filter in 4 bilinear comparisons (was 5 rotated taps): no noise.
* High tier shadow map 2048 → 1536.

### Water surface

* **Swamp algae** rewritten: an exact integer-lattice noise (the old `fract(sin(dot()))` hash broke into hard squares
  on phone GPUs), domain-warped mats that gather along the banks, clumpy feathered fringes, and every scale filtered
  by the pixel's footprint so distant water no longer shimmers into dashes. Covers roughly a quarter less water.
* **No clouds in water reflections** (`skyReflectionRadiance`); the land still reflects.

### Fresh water

* Kelp and weed blades are a clearer green-gold in lakes, rivers and wetlands, with more light through the blade.

### Interface

* Full-screen button in the top-right rail (key `F`); controls respect the safe area.
* The boat prompt ("board / take the helm / leave") is a small chip over the right-hand controls and the speed gauge a
  slim strip at the top, instead of a stack across the middle of the view.

## Checks that run without a GPU

```
node tools/test-cull-views.mjs        # culler vs the engine's own cameras: nothing in view is left undrawn
node tools/test-cull-freshwater.mjs   # freshwater growth buffers hold exactly what the original loop put there
node tools/algae-preview.mjs out.png  # renders the algae pattern (exact port of the WGSL) for tuning
```

## Performance pass

No dynamic resolution: the canvas stays at `scaleCap` × CSS pixels (1.0 in every tier). `?scale=0.6` fixes another scale
for one session, as a measurement aid only.

What the profile actually showed: on a phone the frame is ~400k pixels, and the kelp world was **vertex-bound**, not
draw-call-bound. Counted at the WebGPU API (Light tier, eye deep in the kelp, same camera, a fully populated synthetic
reef, headless Dawn): **5.69 M triangles a frame before, 1.55 M after**; ~345 draw calls both times; one render pass less.
Over the reef the island terrain draws 19 of 47 nodes. Frame rate on a device was not measured here.

Kelp world (`marine/`)
- Tier table in `Marine.js` (`TIERS`): draw distances, far blend, reach of every layer.
- Light has no kelp shadow map (it re-drew every chunk into a second shadow renderer); elsewhere a bake is rate-limited.
- Chunks out of view are skipped whole (box test per chunk) before any per-cell test or state change.
- Corals, sponges, tubes and small rocks thin out with distance (`thinAt`); tube sponges and boulders got far meshes;
  Light uses sparser far corals, 5-row leaves everywhere, 20-triangle pebbles, half the fish.
- Shaders (`SeakelpShaders.js`): per tier, fewer texture layers / noise octaves / shadow taps; the wreck and whale
  textures are read only by those materials; the leaf's zone noise is baked per plant instead of run per pixel.
- Chunk builds while playing are staged over frames (density in 5 slabs, read-back, surface, population, upload).
- Its draws and triangles are now in the HUD read-out.

Rest of the frame (`islands-main.js`, `Quality.js`)
- The island's own sea floor is no longer drawn under the kelp ground (`Marine.coversNode` → `CDLOD.skipNode`). It was
  never discarded: `GROUND_OUTPUT` in `ReliableSurface.js` is not wired into the terrain material.
- Eye under water: FFT every 2nd/3rd frame (time carried over), sky from the cloud panorama instead of the cloud march,
  clouds + image-based light at a quarter rate, no breakers / spray / surf simulation when well under.
- Surf simulation only with a shore within 450 m; grass only with ground in reach of its grids.
- Light: water screen-space reflections off, and with them the half-resolution depth pass.

After editing a whole file that has a `.parts` directory, run `node tools/split.mjs`.
