// ============================================================================
// Marine — Complete seakelp2 Infinite Procedural Underwater World in isle19
// Every chunk's 3D Surface Nets terrain, rock chunks, corals, sponges, kelp,
// whale flukes, shipwrecks, fish schools & mantas are adapted to isle19's
// actual water depth (depth = seaLevel - terrainHeight) everywhere in the
// endless archipelago.
// ============================================================================
import { GPU, FrameUniforms, G, SCENE_FORMATS, DEPTH_FORMAT } from '../engine/webgpu.js';
import {
	VS, CELL_N, CHUNK_W, NX_C, NY_C, NZ_C, OY_REL, SUBCELLS, CELLW, NCHUNK,
	clamp,
} from './SeakelpMath.js';
import {
	zoneG, gatherChunkPrims, sampleChunkBaseGrid, sampleBaseY,
	buildChunkTerrain, populateChunk, buildAllSeakelpMeshes,
} from './SeakelpWorld.js';
import { createSeakelpShaders } from './SeakelpShaders.js';

const { sqrt, min, max, abs, floor, round, hypot } = Math;

const MAX_ACTIVE_CHUNKS = 128;
const CHUNK_UBO_STRIDE = 256;
const CE = new Float64Array( [ 0, 0, 0, 0.375, 0, 0, - 0.375, 0, 0, 0, 0.375, 0, 0, - 0.375, 0, 0, 0, 0.375, 0, 0, - 0.375 ] );
const CS = new Float64Array( 7 );

// Per quality tier (distances in metres):
//   shadows, shadowEvery   this world's own shadow map: on or off, and the least time (s) between two bakes with the eye
//                          under / above the water. Light has none: it was a second shadow renderer over every chunk.
//   under, above           how far from the eye a chunk is drawn, under and above the water
//   fog                    where the far blend into open water starts and ends (inside `under`: it hides the last chunks)
//   det                    scale of the detail draw distances (leaves, carpets, small rocks)
//   fish, manta, glint, solids   how far (from the chunk's nearest edge) those are drawn
//   props, thinAt          reach of the corals / sponges / tubes, and the distance past which they and the small rocks are
//                          thinned (a cell at distance d draws thinAt / d of its instances, never under a quarter; 0 = never).
//                          They were over a million triangles per chunk in view: by far the heaviest thing here.
//   leafNear               reach of the 9-row kelp leaves (16 triangles each, drawn by whole 24 m cells); past it, and
//                          everywhere on light, the 5-row ones up to leafMid; then the far ones (half as many, 4 triangles)
//   carpet                 reach of the ground-cover carpet (also where its shader fades it out)
const TIERS = {
	high: { lv: 0, thin: 1, shadow: 2048, shadows: true, shadowEvery: [ 0.2, 1.0 ], rLoad: 3, det: 1.0, under: 305, above: 245, fog: [ 165, 235 ], fish: 125, manta: 145, glint: 120, solids: 140, props: 110, thinAt: 0, leafNear: 24, leafMid: 58, carpet: 70 },
	balanced: { lv: 1, thin: 1, shadow: 2048, shadows: true, shadowEvery: [ 0.5, 2.0 ], rLoad: 3, det: 0.92, under: 250, above: 200, fog: [ 150, 215 ], fish: 110, manta: 135, glint: 105, solids: 140, props: 110, thinAt: 42, leafNear: 12, leafMid: 50, carpet: 64 },
	light: { lv: 2, thin: 2, shadow: 1024, shadows: false, shadowEvery: [ 0, 0 ], rLoad: 2, det: 0.7, under: 200, above: 170, fog: [ 120, 185 ], fish: 85, manta: 115, glint: 80, solids: 140, props: 80, thinAt: 12, leafNear: 0, leafMid: 38, carpet: 52 },
};

// Resolves on the next animation frame (after 120 ms where none is running): a frame is drawn between two stages of a
// chunk's build, so the build is no longer one long stall.
const nextFrameGap = () => new Promise( ( res ) => {
	let done = false;
	const go = () => { if ( ! done ) { done = true; res(); } };
	if ( typeof requestAnimationFrame === 'function' ) requestAnimationFrame( go );
	setTimeout( go, 120 );
} );

export class Marine {

	constructor( { scene, data, terrain = null, terrainGPU = null, quality = 'balanced' } ) {

		this.scene = scene;
		this.data = data;
		this.terrain = terrain;
		this.terrainGPU = terrainGPU;
		this.quality = quality;

		const tier = this.tier = TIERS[ quality ] || TIERS.balanced;
		const LV = tier.lv;
		const THIN = tier.thin;
		const SHADOW = tier.shadow;
		this.LV = LV;
		this.THIN = THIN;
		this.SHADOW = SHADOW;
		this.R_LOAD = tier.rLoad;
		this.R_KEEP = this.R_LOAD + 1;
		this.det = tier.det;
		this.shadowsOn = tier.shadows;

		const device = this.device = GPU.device;
		const Q = this.queue = GPU.queue;
		const TU = GPUTextureUsage, BU = GPUBufferUsage, SS = GPUShaderStage;
		const HDR = SCENE_FORMATS[ 0 ];
		const DEPTH = DEPTH_FORMAT;

		const mod = ( code ) => device.createShaderModule( { code } );
		this._buf = ( arr, usage ) => {
			const srcByteLen = arr.byteLength || 0;
			const aligned = max( 4, ( srcByteLen + 3 ) & ~ 3 );
			const b = device.createBuffer( { size: aligned, usage: usage | BU.COPY_DST } );
			if ( srcByteLen > 0 ) {
				if ( srcByteLen === aligned ) {
					Q.writeBuffer( b, 0, arr.buffer || arr, arr.byteOffset || 0, srcByteLen );
				} else {
					const tmp = new Uint8Array( aligned );
					tmp.set( arr.buffer ? new Uint8Array( arr.buffer, arr.byteOffset, srcByteLen ) : new Uint8Array( arr ) );
					Q.writeBuffer( b, 0, tmp );
				}
			}
			return b;
		};
		const tex = ( w, h, format, usage, mips = 1 ) => device.createTexture( {
			size: [ w, h, 1 ], format, usage, mipLevelCount: mips, dimension: '2d',
		} );

		const { W_DENS, W_DETAIL, W_MIP, W_SOLID, W_LEAF, W_ANIM } = createSeakelpShaders( { LV, SHADOW, SHADOWS: tier.shadows } );

		// Samplers & static GPU textures
		this.sRep = device.createSampler( {
			addressModeU: 'repeat', addressModeV: 'repeat',
			magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
			maxAnisotropy: LV > 1 ? 1 : 8,
		} );
		this.sClamp = device.createSampler( { magFilter: 'linear', minFilter: 'linear' } );
		this.sCmp = device.createSampler( { compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' } );
		const shSize = tier.shadows ? SHADOW : 1; // a tier without the shadow map keeps a 1 x 1 stand-in (never drawn, never read)
		this.tShadow = tex( shSize, shSize, DEPTH, TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING );
		this.tShadowView = this.tShadow.createView();
		this.tDummy = tex( 1, 1, DEPTH, TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING );
		this.tDummyView = this.tDummy.createView();
		this.tDetail = tex( 1024, 1024, 'rgba8unorm', TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING, 11 );

		this.UB = new Float32Array( 60 );
		this.UBS = new Float32Array( 60 );
		this.ubo = device.createBuffer( { size: 240, usage: BU.UNIFORM | BU.COPY_DST } );
		this.uboS = device.createBuffer( { size: 240, usage: BU.UNIFORM | BU.COPY_DST } );

		// Dynamic-offset uniform buffer for per-chunk local & virtual origins
		this.chunkUBData = new Float32Array( ( MAX_ACTIVE_CHUNKS * CHUNK_UBO_STRIDE ) / 4 );
		this.uboChunks = device.createBuffer( { size: MAX_ACTIVE_CHUNKS * CHUNK_UBO_STRIDE, usage: BU.UNIFORM | BU.COPY_DST } );

		const VF = SS.VERTEX | SS.FRAGMENT;
		const fallbackH = tex( 4, 4, 'r16float', TU.TEXTURE_BINDING | TU.COPY_DST );
		const hView = terrainGPU && terrainGPU.shadowHeightTexture ? terrainGPU.shadowHeightTexture.view() : fallbackH.createView();

		const bgl0 = device.createBindGroupLayout( { entries: [
			{ binding: 0, visibility: VF, buffer: {} },
			{ binding: 1, visibility: VF, sampler: {} },
			{ binding: 2, visibility: VF, sampler: {} },
			{ binding: 3, visibility: VF, sampler: { type: 'comparison' } },
			{ binding: 4, visibility: VF, texture: { sampleType: 'depth' } },
			{ binding: 5, visibility: VF, texture: {} },
			{ binding: 6, visibility: VF, texture: {} },
		] } );
		const bgl1 = device.createBindGroupLayout( { entries: [
			{ binding: 0, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
		] } );

		const mkBG0 = ( u, shView ) => device.createBindGroup( { layout: bgl0, entries: [
			{ binding: 0, resource: { buffer: u } },
			{ binding: 1, resource: this.sRep },
			{ binding: 2, resource: this.sClamp },
			{ binding: 3, resource: this.sCmp },
			{ binding: 4, resource: shView },
			{ binding: 5, resource: this.tDetail.createView() },
			{ binding: 6, resource: hView },
		] } );
		this.bg0 = mkBG0( this.ubo, this.tShadowView );
		this.bg0s = mkBG0( this.uboS, this.tDummyView );
		this.bgChunks = device.createBindGroup( { layout: bgl1, entries: [
			{ binding: 0, resource: { buffer: this.uboChunks, size: 16 } },
		] } );

		const pl = device.createPipelineLayout( { bindGroupLayouts: [ bgl0, bgl1 ] } );

		// Vertex buffer layouts (exact seakelp2 formats)
		const A = ( shaderLocation, offset, format ) => ( { shaderLocation, offset, format } );
		const vbSolid = { arrayStride: 16, attributes: [ A( 0, 0, 'float32x3' ), A( 1, 12, 'snorm8x4' ) ] };
		const ibSolid = { arrayStride: 48, stepMode: 'instance', attributes: [ A( 2, 0, 'float32x4' ), A( 3, 16, 'float32x4' ), A( 4, 32, 'float32x4' ) ] };
		const ibLeaf = { arrayStride: 36, stepMode: 'instance', attributes: [ A( 0, 0, 'float32x4' ), A( 1, 16, 'float32x4' ), A( 2, 32, 'unorm8x4' ) ] };
		const ibAnim = { arrayStride: 32, stepMode: 'instance', attributes: [ A( 2, 0, 'float32x4' ), A( 3, 16, 'float32x4' ) ] };
		const ibGlint = { arrayStride: 32, stepMode: 'instance', attributes: [ A( 0, 0, 'float32x4' ), A( 1, 16, 'float32x4' ) ] };

		const scenePipe = ( m, vsE, fsE, buffers, o = {} ) => device.createRenderPipeline( {
			layout: pl,
			vertex: { module: m, entryPoint: vsE, buffers, constants: o.constants },
			fragment: { module: m, entryPoint: fsE, targets: [ { format: HDR, blend: o.blend } ] },
			primitive: { topology: o.strip ? 'triangle-strip' : 'triangle-list', cullMode: o.cull || 'none' },
			depthStencil: { format: DEPTH, depthWriteEnabled: ! o.blend, depthCompare: 'greater' },
		} );
		const shadowPipe = ( m, vsE, buffers, o = {} ) => device.createRenderPipeline( {
			layout: pl,
			vertex: { module: m, entryPoint: vsE, buffers, constants: o.constants },
			primitive: { topology: o.strip ? 'triangle-strip' : 'triangle-list', cullMode: o.cull || 'none' },
			depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 1.5 },
		} );

		const mSolid = mod( W_SOLID ), mLeaf = mod( W_LEAF ), mAnim = mod( W_ANIM );
		this.pTerrain = scenePipe( mSolid, 'vs', 'fs', [ vbSolid, ibSolid ], { cull: 'back' } );
		this.pSolid = scenePipe( mSolid, 'vs', 'fs', [ vbSolid, ibSolid ] );
		this.pLeaf = scenePipe( mLeaf, 'vs', 'fs', [ ibLeaf ], { strip: true, constants: { ROWS: 9 } } );
		this.pLeaf5 = scenePipe( mLeaf, 'vs', 'fs', [ ibLeaf ], { strip: true, constants: { ROWS: 5 } } );
		this.pLeafS = scenePipe( mLeaf, 'vs', 'fs', [ ibLeaf ], { strip: true, constants: { ROWS: 3, FAR: tier.carpet } } );
		this.pLeafF = scenePipe( mLeaf, 'vs', 'fs', [ ibLeaf ], { strip: true, constants: { ROWS: 3 } } );
		this.pFish = scenePipe( mAnim, 'vsFish', 'fsFish', [ vbSolid, ibAnim ] );
		this.pManta = scenePipe( mAnim, 'vsManta', 'fsManta', [ vbSolid, ibAnim ] );
		const ADD = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } };
		this.pGl = scenePipe( mLeaf, 'vsGl', 'fsGl', [ ibGlint ], { strip: true, blend: ADD, constants: { ROWS: 7 } } );
		this.pSolidSh = shadowPipe( mSolid, 'vs', [ vbSolid, ibSolid ] );
		this.pTerrSh = shadowPipe( mSolid, 'vs', [ vbSolid, ibSolid ], { cull: 'front' } );
		this.pLeafSh = shadowPipe( mLeaf, 'vs', [ ibLeaf ], { strip: true, constants: { ROWS: 3 } } );

		// Bake procedural tileable 1024x1024 rock detail texture + 11 mips once
		{
			const mDet = mod( W_DETAIL );
			const pDet = device.createRenderPipeline( {
				layout: 'auto',
				vertex: { module: mDet, entryPoint: 'vs' },
				fragment: { module: mDet, entryPoint: 'fs', targets: [ { format: 'rgba8unorm' } ] },
			} );
			const bglMip = device.createBindGroupLayout( { entries: [
				{ binding: 0, visibility: SS.FRAGMENT, texture: {} },
				{ binding: 1, visibility: SS.FRAGMENT, sampler: {} },
			] } );
			const mMip = mod( W_MIP );
			const pMip = device.createRenderPipeline( {
				layout: device.createPipelineLayout( { bindGroupLayouts: [ bglMip ] } ),
				vertex: { module: mMip, entryPoint: 'vs' },
				fragment: { module: mMip, entryPoint: 'fsMip', targets: [ { format: 'rgba8unorm' } ] },
			} );
			const e = device.createCommandEncoder();
			let r = e.beginRenderPass( { colorAttachments: [ {
				view: this.tDetail.createView( { baseMipLevel: 0, mipLevelCount: 1 } ),
				loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 0 ],
			} ] } );
			r.setPipeline( pDet ); r.draw( 3 ); r.end();
			for ( let i = 1; i < 11; i ++ ) {
				const prevView = this.tDetail.createView( { baseMipLevel: i - 1, mipLevelCount: 1 } );
				const curView = this.tDetail.createView( { baseMipLevel: i, mipLevelCount: 1 } );
				const bg = device.createBindGroup( { layout: bglMip, entries: [
					{ binding: 0, resource: prevView },
					{ binding: 1, resource: this.sClamp },
				] } );
				r = e.beginRenderPass( { colorAttachments: [ {
					view: curView, loadOp: 'clear', storeOp: 'store', clearValue: [ 0, 0, 0, 0 ],
				} ] } );
				r.setPipeline( pMip ); r.setBindGroup( 0, bg ); r.draw( 3 ); r.end();
			}
			// Clear dummy shadow texture to 1.0
			r = e.beginRenderPass( {
				colorAttachments: [],
				depthStencilAttachment: { view: this.tDummyView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
			} );
			r.end();
			Q.submit( [ e.finish() ] );
		}

		// Build all 26 shared static procedural seakelp2 meshes
		this.meshes = buildAllSeakelpMeshes( LV );
		let nV = 0, nI = 0;
		for ( const m of this.meshes ) { m.v0 = nV; m.i0 = nI; nV += m.nv; nI += m.ib.length; }
		const allV = new Uint8Array( nV * 16 ), allI = new Uint32Array( nI );
		for ( const m of this.meshes ) { allV.set( new Uint8Array( m.vb ), m.v0 * 16 ); allI.set( m.ib, m.i0 ); }
		this.vbMesh = this._buf( allV, BU.VERTEX );
		this.ibMesh = this._buf( allI, BU.INDEX );
		this.MANTA = this.meshes[ 12 ];
		this.FISH = this.meshes[ 13 ];

		// Persistent GPU buffers for W_DENS chunk compute pass
		this.pDens = device.createComputePipeline( { layout: 'auto', compute: { module: mod( W_DENS ), entryPoint: 'main' } } );
		this.densSize = NX_C * NY_C * NZ_C * 4;
		this.baseGridSize = NX_C * NZ_C * 8;
		this.uDensBuf = new ArrayBuffer( 64 );
		this.uuDens = new Uint32Array( this.uDensBuf );
		this.ufDens = new Float32Array( this.uDensBuf );
		this.buDens = device.createBuffer( { size: 64, usage: BU.UNIFORM | BU.COPY_DST } );
		this.bpDens = device.createBuffer( { size: 65536, usage: BU.STORAGE | BU.COPY_DST } );
		this.bhDens = device.createBuffer( { size: this.baseGridSize, usage: BU.STORAGE | BU.COPY_DST } );
		this.bdDens = device.createBuffer( { size: this.densSize, usage: BU.STORAGE | BU.COPY_SRC } );
		this.brDens = device.createBuffer( { size: this.densSize, usage: BU.MAP_READ | BU.COPY_DST } );
		this.bgDens = device.createBindGroup( {
			layout: this.pDens.getBindGroupLayout( 0 ),
			entries: [
				{ binding: 0, resource: { buffer: this.buDens } },
				{ binding: 1, resource: { buffer: this.bdDens } },
				{ binding: 2, resource: { buffer: this.bpDens } },
				{ binding: 3, resource: { buffer: this.bhDens } },
			],
		} );
		this._chunkD = new Float32Array( NX_C * NY_C * NZ_C );
		this._baseGrid = new Float32Array( NX_C * NZ_C * 2 );

		// Streaming & render state
		this.chunksMap = new Map();
		this.activeChunks = [];
		this.streamingBusy = false;
		this.shCX = 1e9;
		this.shCY = 1e9;
		this.shCZ = 1e9;
		this._lastSunX = 99;
		this._lastSunY = 99;
		this._lastSunZ = 99;
		this._lastOffsetX = NaN;
		this._lastOffsetZ = NaN;
		this.shadowDirty = true;
		this._sun = [ 0.25, 0.94, - 0.22 ];
		this._camState = { cx: 0, cy: 0, cz: 0, fx: 0, fy: 0, fz: - 1, rx: 1, ry: 0, rz: 0, ux: 0, uy: 1, uz: 0, tanX: 0.8, tanY: 0.6 };
		this._rowOrd = new Uint8Array( SUBCELLS );
		this._maskBits = new Uint32Array( 4 );
		this._detNow = this.det; // the detail scale of this frame (lower with the eye above the water)
		this._frameNo = 0;
		this._lastBakeT = - 1e9;
		// the drawn chunks round the eye, 11 x 11 (see update / coversNode)
		this._coverChunks = new Array( 121 ).fill( null );
		this._coverOrgX = 0;
		this._coverOrgZ = 0;
		this._nCover = 0;
		// draws and triangles of this world in the last frame, added to `stats` (the renderer's own counters) when set
		this.stats = null;
		this._draws = 0;
		this._tris = 0;

	}

	// 9 x 9 cells of 8 m over the chunk: 1 where the island's own sea floor is sea and deeper than this world's ownership
	// depth over the whole cell and a margin round it — where this chunk's ground replaces it altogether (coversNode).
	_coverCells( seaLevel ) {

		const g = this._baseGrid, cover = new Uint8Array( 81 ), top = seaLevel - 3.4;
		let all = 1;
		for ( let cj = 0; cj < 9; cj ++ ) {
			const j0 = max( 0, floor( cj * 8 / VS ) ), j1 = min( NZ_C - 1, Math.ceil( ( cj + 1 ) * 8 / VS ) + 4 );
			for ( let ci = 0; ci < 9; ci ++ ) {
				const i0 = max( 0, floor( ci * 8 / VS ) ), i1 = min( NX_C - 1, Math.ceil( ( ci + 1 ) * 8 / VS ) + 4 );
				let ok = 1;
				for ( let j = j0; j <= j1 && ok; j ++ ) {
					for ( let i = i0, k = ( i0 + NX_C * j ) * 2; i <= i1; i ++, k += 2 ) {
						if ( g[ k ] > top || g[ k + 1 ] < 0.99 ) { ok = 0; break; }
					}
				}
				cover[ cj * 9 + ci ] = ok;
				if ( ! ok ) all = 0;
			}
		}
		return { cover, all };

	}

	// spread: while playing, the build is cut into stages with a frame drawn between them — the density field in 5 slabs,
	// then the read-back, the surface, the population and the uploads — instead of one stall of all of it at once.
	async buildChunk( cx, cz, spread = false ) {

		const key = `${ cx },${ cz }`;
		if ( this.chunksMap.has( key ) ) return this.chunksMap.get( key );

		const seaLevel = G.seaLevel.value || 0;
		const hasSea = sampleChunkBaseGrid( this.data, cx, cz, seaLevel, this._baseGrid );
		if ( ! hasSea ) {
			const emptyObj = { cx, cz, key, empty: true, x0: cx * CHUNK_W, z0: cz * CHUNK_W };
			this.chunksMap.set( key, emptyObj );
			return emptyObj;
		}
		const cov = this._coverCells( seaLevel );

		const pr = gatherChunkPrims( cx, cz );
		const ox = ( cx * CELL_N - 2 ) * VS, oz = ( cz * CELL_N - 2 ) * VS;
		this.uuDens[ 0 ] = NX_C; this.uuDens[ 1 ] = NY_C; this.uuDens[ 2 ] = NZ_C; this.uuDens[ 3 ] = 0;
		this.ufDens[ 4 ] = ox; this.ufDens[ 5 ] = OY_REL; this.ufDens[ 6 ] = oz; this.ufDens[ 7 ] = VS;
		this.uuDens[ 8 ] = pr.counts[ 0 ]; this.uuDens[ 9 ] = pr.counts[ 1 ]; this.uuDens[ 10 ] = pr.counts[ 2 ]; this.uuDens[ 11 ] = pr.counts[ 3 ];
		this.ufDens[ 12 ] = seaLevel; this.ufDens[ 13 ] = 0; this.ufDens[ 14 ] = 0; this.ufDens[ 15 ] = 0;

		const Q = this.queue;
		Q.writeBuffer( this.bpDens, 0, pr.buf.buffer, pr.buf.byteOffset, min( pr.buf.byteLength, 65536 ) );
		Q.writeBuffer( this.bhDens, 0, this._baseGrid );

		// the density field: whole behind the loader, in 5 slabs of 20 layers (n.w = the slab's first layer) while playing
		const slabs = spread ? 5 : 1, slabZ = NZ_C / slabs;
		for ( let sl = 0; sl < slabs; sl ++ ) {
			this.uuDens[ 3 ] = sl * slabZ;
			Q.writeBuffer( this.buDens, 0, this.uDensBuf );
			const e = this.device.createCommandEncoder();
			const c = e.beginComputePass();
			c.setPipeline( this.pDens );
			c.setBindGroup( 0, this.bgDens );
			c.dispatchWorkgroups( NX_C / 4, NY_C / 4, slabZ / 4 );
			c.end();
			if ( sl === slabs - 1 ) e.copyBufferToBuffer( this.bdDens, 0, this.brDens, 0, this.densSize );
			Q.submit( [ e.finish() ] );
			if ( sl < slabs - 1 ) await nextFrameGap();
		}

		await this.brDens.mapAsync( GPUMapMode.READ );
		this._chunkD.set( new Float32Array( this.brDens.getMappedRange() ) );
		this.brDens.unmap();
		if ( spread ) await nextFrameGap();

		const T = buildChunkTerrain( this._chunkD, this._baseGrid, cx, cz );
		if ( T.ni === 0 ) {
			const emptyObj = { cx, cz, key, empty: true, x0: cx * CHUNK_W, z0: cz * CHUNK_W };
			this.chunksMap.set( key, emptyObj );
			return emptyObj;
		}
		if ( spread ) await nextFrameGap();

		const Wd = populateChunk( this._chunkD, T, this._baseGrid, cx, cz, seaLevel, this.LV, this.THIN );
		if ( spread ) await nextFrameGap();
		const BU = GPUBufferUsage;

		const vbTerrain = this._buf( new Uint8Array( T.vb ), BU.VERTEX );
		const ibTerrain = this._buf( T.ib, BU.INDEX );
		const nSolid = Wd.solids.nSolid;
		const solidData = new Float32Array( ( nSolid + 1 ) * 12 );
		solidData.set( Wd.solids.data );
		solidData.set( [ 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0 ], nSolid * 12 );
		const ibSolids = this._buf( solidData, BU.VERTEX );
		const ibChunk = Wd.chunks.map( ( ch ) => this._buf( ch.data, BU.VERTEX ) );
		const ibProp = Wd.props.map( ( prp ) => this._buf( prp.data, BU.VERTEX ) );
		const ibBig = this._buf( new Uint8Array( Wd.big.buf ), BU.VERTEX );
		const ibBigF = this._buf( new Uint8Array( Wd.bigF.buf ), BU.VERTEX );
		const ibSmall = this._buf( new Uint8Array( Wd.small.buf ), BU.VERTEX );
		const ibFish = this._buf( Wd.fish, BU.VERTEX );
		const ibManta = this._buf( Wd.mantas, BU.VERTEX );
		const ibGl = this._buf( Wd.glints, BU.VERTEX );

		let yMin = 1e9, yMax = - 1e9;
		for ( let i = 0; i < SUBCELLS * SUBCELLS; i ++ ) {
			if ( T.lo[ i ] < yMin ) yMin = T.lo[ i ];
			if ( T.hi[ i ] > yMax ) yMax = T.hi[ i ];
			if ( Wd.big.lo[ i ] < yMin ) yMin = Wd.big.lo[ i ];
			if ( Wd.big.hi[ i ] > yMax ) yMax = Wd.big.hi[ i ];
		}
		if ( yMin > yMax ) { yMin = - 120; yMax = 0; }

		for ( const o of [ Wd.big, Wd.bigF, Wd.small, ...Wd.chunks, ...Wd.props ] ) o.buf = o.data = null;
		T.vb = T.ib = T.wp = T.wn = T.vSea = T.smp = null;

		const chunkObj = {
			cx, cz, key, empty: false,
			x0: T.x0, z0: T.z0, ox: T.ox, oz: T.oz,
			yMin, yMax,
			colD: T.colD,
			baseGrid: T.baseGrid,
			cover: cov.cover, coverAll: cov.all,
			T: { start: T.start, lo: T.lo, hi: T.hi, ni: T.ni },
			Wd: {
				solids: { ranges: Wd.solids.ranges, nSolid },
				chunks: Wd.chunks,
				props: Wd.props,
				big: Wd.big,
				bigF: Wd.bigF,
				small: Wd.small,
				nGl: Wd.nGl,
				nFish: Wd.nFish,
				nManta: Wd.nManta,
			},
			vbTerrain, ibTerrain, ibSolids, ibChunk, ibProp,
			ibBig, ibBigF, ibSmall, ibFish, ibManta, ibGl,
			_slot: 0, _dist2: 0, _near: 0, _vis: false, _visW: false,
		};

		this.chunksMap.set( key, chunkObj );
		this.shadowDirty = true;
		return chunkObj;

	}

	destroyChunk( ch ) {

		if ( ch.empty ) return;
		ch.vbTerrain.destroy();
		ch.ibTerrain.destroy();
		ch.ibSolids.destroy();
		ch.ibBig.destroy();
		ch.ibBigF.destroy();
		ch.ibSmall.destroy();
		ch.ibFish.destroy();
		ch.ibManta.destroy();
		ch.ibGl.destroy();
		for ( const b of ch.ibChunk ) b.destroy();
		for ( const b of ch.ibProp ) b.destroy();

	}

	async warm( pos, radius = 220 ) {

		const vx = pos.x + this.data.offsetX;
		const vz = pos.z + this.data.offsetZ;
		const camCX = floor( vx / CHUNK_W ), camCZ = floor( vz / CHUNK_W );
		const r = min( this.R_LOAD, Math.ceil( radius / CHUNK_W ) );
		const coords = [];
		for ( let dz = - r; dz <= r; dz ++ ) {
			for ( let dx = - r; dx <= r; dx ++ ) coords.push( [ camCX + dx, camCZ + dz, dx * dx + dz * dz ] );
		}
		coords.sort( ( a, b ) => a[ 2 ] - b[ 2 ] );
		this.streamingBusy = true;
		try {
			for ( const [ cx, cz ] of coords ) await this.buildChunk( cx, cz );
		} finally {
			this.streamingBusy = false;
		}

	}

	async _streamStep( camCX, camCZ ) {

		if ( this.streamingBusy ) return;

		for ( const [ k, ch ] of this.chunksMap.entries() ) {
			if ( max( abs( ch.cx - camCX ), abs( ch.cz - camCZ ) ) > this.R_KEEP ) {
				this.destroyChunk( ch );
				this.chunksMap.delete( k );
			}
		}

		let bestCX = 0, bestCZ = 0, bestDist = 1e9, found = false;
		for ( let dz = - this.R_LOAD; dz <= this.R_LOAD; dz ++ ) {
			for ( let dx = - this.R_LOAD; dx <= this.R_LOAD; dx ++ ) {
				const cx = camCX + dx, cz = camCZ + dz;
				const key = `${ cx },${ cz }`;
				if ( ! this.chunksMap.has( key ) ) {
					const d = dx * dx + dz * dz;
					if ( d < bestDist ) { bestDist = d; bestCX = cx; bestCZ = cz; found = true; }
				}
			}
		}

		if ( found ) {
			this.streamingBusy = true;
			try {
				await this.buildChunk( bestCX, bestCZ, bestDist > 2 );
			} catch ( err ) {
				console.error( 'Marine chunk build error:', err );
			} finally {
				this.streamingBusy = false;
			}
		}

	}

	_computeRefractedSun() {

		const s = G.sunDir.value;
		// Refract incident sun ray (-s) into water (n1/n2 = 1 / 1.333), then negate to point toward light overhead
		const eta = 1 / 1.333;
		const cosI = max( s.y, 0.05 );
		const k = max( 0, 1 - eta * eta * ( 1 - cosI * cosI ) );
		let lx = eta * s.x;
		let ly = sqrt( k );
		let lz = eta * s.z;
		const l = hypot( lx, ly, lz ) || 1;
		lx /= l; ly /= l; lz /= l;
		this._sun[ 0 ] = lx; this._sun[ 1 ] = ly; this._sun[ 2 ] = lz;

	}

	updateShadowMatrix( cx, cy, cz ) {

		this.shCX = cx; this.shCY = cy; this.shCZ = cz;
		const L = this._sun;
		const lr = [ L[ 1 ], - L[ 0 ], 0 ];
		const ll = hypot( lr[ 0 ], lr[ 1 ], lr[ 2 ] ) || 1;
		lr[ 0 ] /= ll; lr[ 1 ] /= ll;
		const lu = [ L[ 1 ] * lr[ 2 ] - L[ 2 ] * lr[ 1 ], L[ 2 ] * lr[ 0 ] - L[ 0 ] * lr[ 2 ], L[ 0 ] * lr[ 1 ] - L[ 1 ] * lr[ 0 ] ];
		const R = 210, d0 = - 170, d1 = 150, m = this.UBS;
		const tx = - ( lr[ 0 ] * cx + lr[ 1 ] * cy + lr[ 2 ] * cz ) / R;
		const ty = - ( lu[ 0 ] * cx + lu[ 1 ] * cy + lu[ 2 ] * cz ) / R;
		const tz = ( L[ 0 ] * cx + L[ 1 ] * cy + L[ 2 ] * cz + d1 ) / ( d1 - d0 );
		m[ 0 ] = lr[ 0 ] / R; m[ 4 ] = lr[ 1 ] / R; m[ 8 ] = lr[ 2 ] / R; m[ 12 ] = tx;
		m[ 1 ] = lu[ 0 ] / R; m[ 5 ] = lu[ 1 ] / R; m[ 9 ] = lu[ 2 ] / R; m[ 13 ] = ty;
		m[ 2 ] = - L[ 0 ] / ( d1 - d0 ); m[ 6 ] = - L[ 1 ] / ( d1 - d0 ); m[ 10 ] = - L[ 2 ] / ( d1 - d0 ); m[ 14 ] = tz;
		m[ 3 ] = 0; m[ 7 ] = 0; m[ 11 ] = 0; m[ 15 ] = 1;
		for ( let i = 0; i < 16; i ++ ) { this.UBS[ 16 + i ] = m[ i ]; this.UB[ 16 + i ] = m[ i ]; }
		for ( let i = 0; i < 3; i ++ ) { this.UB[ 48 + i ] = this.UBS[ 48 + i ] = L[ i ]; }
		this.UBS[ 32 ] = cx; this.UBS[ 33 ] = cy; this.UBS[ 34 ] = cz; this.UBS[ 35 ] = G.time.value;
		this.UBS[ 52 ] = 0; // res.x == 0 marks shadow pass for leaf shader
		this.UBS[ 58 ] = 1;
		this.UBS[ 59 ] = G.seaLevel.value || 0;
		this.queue.writeBuffer( this.uboS, 0, this.UBS );

	}

	update( _dt, camera, shifting = false ) {

		this._frameNo ++;
		const ox = this.data.offsetX, oz = this.data.offsetZ;
		if ( ox !== this._lastOffsetX || oz !== this._lastOffsetZ ) {
			this._lastOffsetX = ox;
			this._lastOffsetZ = oz;
			this.shadowDirty = true;
		}

		camera.updateMatrixWorld();
		const e = camera.matrixWorld.elements;
		const cx = e[ 12 ], cy = e[ 13 ], cz = e[ 14 ];
		const rx = e[ 0 ], ry = e[ 1 ], rz = e[ 2 ];
		const ux = e[ 4 ], uy = e[ 5 ], uz = e[ 6 ];
		const fx = - e[ 8 ], fy = - e[ 9 ], fz = - e[ 10 ];
		const p11 = camera.projectionMatrix.elements[ 5 ] || 1.732;
		const p00 = camera.projectionMatrix.elements[ 0 ] || 1.0;
		const tanY = 1 / abs( p11 );
		const tanX = 1 / abs( p00 );

		const cs = this._camState;
		cs.cx = cx; cs.cy = cy; cs.cz = cz;
		cs.rx = rx; cs.ry = ry; cs.rz = rz;
		cs.ux = ux; cs.uy = uy; cs.uz = uz;
		cs.fx = fx; cs.fy = fy; cs.fz = fz;
		cs.tanX = tanX; cs.tanY = tanY;

		const vx = cx + ox, vz = cz + oz;
		const camCX = floor( vx / CHUNK_W ), camCZ = floor( vz / CHUNK_W );
		if ( ! shifting ) this._streamStep( camCX, camCZ );

		// The chunks drawn this frame (sorted front to back), each with its nearest distance and whether its box is in view:
		// a chunk behind the eye or off to the side costs no cell tests and no draws at all.
		const tier = this.tier;
		const under = G.cameraUnderwater.value > 0.5;
		// seen from above, through the surface, the detail is drawn 3/4 as far
		this._detNow = under ? this.det : this.det * 0.75;
		const maxChunkDist = under ? tier.under : tier.above;
		const maxChunkDist2 = maxChunkDist * maxChunkDist;
		const seaLevel = G.seaLevel.value || 0;
		const half = CHUNK_W * 0.5;
		this.activeChunks.length = 0;
		for ( const ch of this.chunksMap.values() ) {
			if ( ch.empty ) continue;
			const lx = ( ch.x0 - ox ) + half - cx;
			const lz = ( ch.z0 - oz ) + half - cz;
			const dist2 = lx * lx + lz * lz;
			if ( dist2 < maxChunkDist2 ) {
				ch._dist2 = dist2;
				const hx = max( abs( lx ) - half, 0 ), hz = max( abs( lz ) - half, 0 );
				ch._near = sqrt( hx * hx + hz * hz );
				// tight box: the ground and what stands on it. Wide box, up to the surface: what swims and the big set pieces.
