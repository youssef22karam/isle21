// Quality — performance profiles for this build (my code, not the game's).
//
// The tidewater modules are never edited; every saving here comes from the
// values this build passes INTO them (constructor options) and from the
// engine's render scale. Three tiers:
//
//   high     — the heaviest configuration (shadow map 1536: with the tent / contact-hardening
//              filters its penumbrae are as soft as 2048's at 56 % of the texels; shore sim res
//              768, terrain grid 40, ocean grid 32 × 12 levels, spray 32768
//              GPU + 8192 CPU particles, foam texture 1024, caustics on,
//              render scale up to 1.5×). Opt-in only, never the default.
//   balanced — render scale capped at 1.25×, shadow map 1024, shore sim
//              res 512, terrain grid 32, spray halved. Same sea, same
//              features, roughly half the pixels and sim texels.
//   light    — render scale 1.0× (CSS resolution — the game's own engine
//              default), sun shadows OFF (the game's own Performance-tab
//              toggle) with a 512 map allocated, shore sim res 384,
//              terrain grid 24, ocean grid 24 × 11 levels, spray quartered,
//              foam texture 512, caustics off (the game's own ?noCaustics
//              configuration).
//
// `scaleCap`, `shadows` (enabled) apply LIVE via engine.setRenderScale()
// and shadows.enabled. Everything else is baked into GPU resources at
// construction time, so switching to a tier that differs in those fields
// persists the choice and reloads the page (see needsRebuild).
//
// Beyond these fields, each tier also sets (in the module that owns it):
//   marine/Marine.js TIERS     the kelp world: its own shadow map (none on light), draw distances, far blend, the
//                              reach and thinning of corals / sponges / rocks, which leaf meshes are used where
//   marine/SeakelpShaders.js   the kelp shaders: texture layers, noise octaves, shadow taps per tier
//   flora/Flora.js TIERS       plants and grass
//   `ssr`                      the water's screen-space reflection march (off on light, with its half-size depth pass)
//   `envInterval`              seconds between two refreshes of the image-based light
//
// Work that is not seen is not done, in every tier (islands-main.js frame()): with the eye under water the sea's FFT
// runs every 2nd or 3rd frame, the sky is drawn from the cloud panorama instead of the full cloud march, clouds and
// the image-based light refresh at a quarter of the rate, breakers / spray / the surf simulation stop; the grass is
// drawn only with ground in reach; the island's own sea floor is not drawn under the kelp world's ground.
//
// Resolution: there is NO dynamic resolution in this build. The canvas is rendered at `scaleCap` x CSS pixels (1.0 in
// every tier) and never changes while running. For a measurement only, ?scale=0.6 in the URL fixes another scale for
// that session: if the frame rate jumps, the pixel shaders are the limit; if it barely moves, it is draws / vertices.
//
// The wave math is identical in every tier: the OceanFFT is constructed
// with its defaults (256², 4 cascades) in all of them — FFT_SIZE is a
// module-level constant in OceanFFT.js with no configuration surface, and
// dropping a cascade would remove a band of the sea itself.

export const QUALITY_PROFILES = {
	high: { scaleCap: 1.0, shadowSize: 1024, shadows: true, shoreRes: 512, terrainGrid: 32, oceanGrid: 32, oceanLevels: 12, sprayGPU: 12288, sprayCPU: 2048, foamSize: 1024, caustics: true, ssr: true, envInterval: 3 },
	balanced: { scaleCap: 1.0, shadowSize: 768, shadows: true, shoreRes: 448, terrainGrid: 28, oceanGrid: 32, oceanLevels: 12, sprayGPU: 8192, sprayCPU: 2048, foamSize: 1024, caustics: true, ssr: true, envInterval: 4 },
	light: { scaleCap: 1.0, shadowSize: 512, shadows: false, shoreRes: 384, terrainGrid: 24, oceanGrid: 24, oceanLevels: 11, sprayGPU: 6144, sprayCPU: 1536, foamSize: 512, caustics: false, ssr: false, envInterval: 6 },
};

// fields baked into GPU resources at construction time (a change reloads)
const REBUILD_KEYS = [ 'shadowSize', 'shoreRes', 'terrainGrid', 'oceanGrid', 'oceanLevels', 'sprayGPU', 'sprayCPU', 'foamSize', 'caustics' ];

export function needsRebuild( a, b ) {

	return REBUILD_KEYS.some( ( k ) => a[ k ] !== b[ k ] );

}

// canvas pixels per CSS pixel for a profile on this device
export function effectiveRenderScale( profile ) {

	// ?scale= : one fixed scale for this session (a measurement aid, see above). Never adjusted while running.
	try {

		const forced = Number( new URLSearchParams( window.location.search ).get( 'scale' ) );
		if ( forced >= 0.4 && forced <= 2 ) return forced;

	} catch ( e ) { /* ignore */ }
	return Math.min( window.devicePixelRatio || 1, profile.scaleCap );

}

const STORAGE_KEY = 'tidewater-islands-quality';

// Default tier when the user has never chosen: phones / touch devices get
// Light (large touch screens Balanced), desktops get Balanced. No default
// ever renders above 1x CSS resolution (the first tidewater build's 1.75x
// default was the main reason it was heavy on the user's phone); High is
// strictly opt-in from the HUD.
export function autoQuality() {

	try {

		const coarse = !! ( window.matchMedia && window.matchMedia( '(pointer: coarse)' ).matches );
		if ( coarse ) {

			// phones have a short side of ~450 CSS px or less; tablets ~770+
			const small = Math.min( window.innerWidth, window.innerHeight ) <= 600;
			return small ? 'light' : 'balanced';

		}

	} catch ( e ) { /* fall through to high */ }
	return 'high';

}

// Resolution order: ?q= / #q= in the URL, then the saved choice, then auto.
export function resolveQuality() {

	try {

		const fromSearch = new URLSearchParams( window.location.search ).get( 'q' );
		if ( fromSearch && QUALITY_PROFILES[ fromSearch ] ) return fromSearch;
		const fromHash = new URLSearchParams( String( window.location.hash ).replace( /^#/, '' ) ).get( 'q' );
		if ( fromHash && QUALITY_PROFILES[ fromHash ] ) return fromHash;

	} catch ( e ) { /* ignore */ }
	try {

		const saved = window.localStorage.getItem( STORAGE_KEY );
		if ( saved && QUALITY_PROFILES[ saved ] ) return saved;

	} catch ( e ) { /* ignore */ }
	return autoQuality();

}

export function saveQuality( name ) {

	try { window.localStorage.setItem( STORAGE_KEY, name ); } catch ( e ) { /* ignore */ }
	try {

		const url = new URL( window.location.href );
		url.hash = 'q=' + name;
		window.history.replaceState( null, '', url );

	} catch ( e ) { /* ignore */ }

}
