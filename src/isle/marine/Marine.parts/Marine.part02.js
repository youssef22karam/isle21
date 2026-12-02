				ch._vis = this._boxInView( lx, ( ch.yMin + ch.yMax ) * 0.5 - cy, lz, half + 6, ( ch.yMax - ch.yMin ) * 0.5 + 4 );
				const top = max( ch.yMax + 16, seaLevel );
				ch._visW = ch._vis || this._boxInView( lx, ( ch.yMin + top ) * 0.5 - cy, lz, half + 30, ( top - ch.yMin ) * 0.5 + 4 );
				this.activeChunks.push( ch );
			}
		}
		this.activeChunks.sort( ( a, b ) => a._dist2 - b._dist2 );
		if ( this.activeChunks.length > MAX_ACTIVE_CHUNKS ) this.activeChunks.length = MAX_ACTIVE_CHUNKS;

		// Write per-chunk local & virtual origins into dynamic-offset UBO
		const cData = this.chunkUBData;
		for ( let k = 0; k < this.activeChunks.length; k ++ ) {
			const ch = this.activeChunks[ k ];
			ch._slot = k;
			const o = ( k * CHUNK_UBO_STRIDE ) >> 2;
			cData[ o ] = ch.x0 - ox;
			cData[ o + 1 ] = ch.z0 - oz;
			cData[ o + 2 ] = ch.x0;
			cData[ o + 3 ] = ch.z0;
		}
		if ( this.activeChunks.length > 0 ) {
			this.queue.writeBuffer( this.uboChunks, 0, cData.buffer, 0, this.activeChunks.length * CHUNK_UBO_STRIDE );
		}

		// The drawn chunks in an 11 x 11 table round the eye: read by coversNode (the island-terrain nodes this world's own
		// ground replaces) and handed to the terrain material as a bit mask. Only chunks drawn this frame are in it.
		const orgCX = camCX - 5, orgCZ = camCZ - 5;
		const table = this._coverChunks, bits = this._maskBits;
		table.fill( null );
		bits[ 0 ] = bits[ 1 ] = bits[ 2 ] = bits[ 3 ] = 0;
		let nCover = 0;
		for ( let k = 0; k < this.activeChunks.length; k ++ ) {
			const ch = this.activeChunks[ k ];
			const dx = ch.cx - orgCX, dz = ch.cz - orgCZ;
			if ( dx < 0 || dx > 10 || dz < 0 || dz > 10 || ! ( ch.T.ni > 0 ) ) continue;
			const idx = dz * 11 + dx;
			table[ idx ] = ch;
			bits[ idx >> 5 ] = ( bits[ idx >> 5 ] | ( 1 << ( idx & 31 ) ) ) >>> 0;
			nCover ++;
		}
		this._coverOrgX = orgCX;
		this._coverOrgZ = orgCZ;
		this._nCover = nCover;
		if ( this.terrain && this.terrain.setSeakelpMask ) this.terrain.setSeakelpMask( orgCX, orgCZ, bits, ox, oz );

		this._computeRefractedSun();
		if ( this.shadowsOn ) {
			const L = this._sun;
			if ( hypot( cx - this.shCX, cz - this.shCZ ) > 34 || hypot( L[ 0 ] - this._lastSunX, L[ 1 ] - this._lastSunY, L[ 2 ] - this._lastSunZ ) > 0.015 ) {
				this._lastSunX = L[ 0 ]; this._lastSunY = L[ 1 ]; this._lastSunZ = L[ 2 ];
				this.shadowDirty = true;
			}
		}

	}

	// A box (centre relative to the eye, half extent ex in x and z, ey in y) against the view: the same conservative test
	// _drawChunkCells applies to every cell.
	_boxInView( px, py, pz, ex, ey ) {

		const cs = this._camState;
		const lim = px * cs.fx + py * cs.fy + pz * cs.fz + ex * abs( cs.fx ) + ey * abs( cs.fy ) + ex * abs( cs.fz );
		if ( lim < 0 ) return false;
		if ( abs( px * cs.rx + py * cs.ry + pz * cs.rz ) - ex * ( abs( cs.rx ) + abs( cs.rz ) ) - ey * abs( cs.ry ) > lim * cs.tanX ) return false;
		return abs( px * cs.ux + py * cs.uy + pz * cs.uz ) - ex * ( abs( cs.ux ) + abs( cs.uz ) ) - ey * abs( cs.uy ) <= lim * cs.tanY;

	}

	// Is this square of the island terrain (local x, z, size: a CDLOD node) replaced altogether by this world's own
	// ground? True only where every 8 m cell it touches lies in a chunk drawn this frame and is sea, deeper than the
	// ownership depth (see _coverCells). The island terrain then leaves the node out (CDLOD.skipNode): until now the old
	// sea floor was drawn and shaded in full under the kelp ground, every seabed pixel paid for twice.
	coversNode( x, z, size ) {

		if ( this._nCover === 0 || size > 300 ) return false;
		const vx = x + this.data.offsetX, vz = z + this.data.offsetZ;
		const a0 = floor( ( vx - 1 ) / 8 ), a1 = floor( ( vx + size + 1 ) / 8 );
		const b0 = floor( ( vz - 1 ) / 8 ), b1 = floor( ( vz + size + 1 ) / 8 );
		const table = this._coverChunks, orgX = this._coverOrgX, orgZ = this._coverOrgZ;
		for ( let b = b0; b <= b1; b ++ ) {
			const cz = floor( b / 9 ), iz = cz - orgZ;
			if ( iz < 0 || iz > 10 ) return false;
			const row = ( b - cz * 9 ) * 9;
			for ( let a = a0; a <= a1; a ++ ) {
				const cx = floor( a / 9 ), ix = cx - orgX;
				if ( ix < 0 || ix > 10 ) return false;
				const ch = table[ iz * 11 + ix ];
				if ( ! ch ) return false;
				if ( ! ch.coverAll && ! ch.cover[ row + a - cx * 9 ] ) return false;
			}
		}
		return true;

	}

	// Prepares main-camera uniform buffer & encodes underwater shadow map if dirty (called right before SceneRenderer.render)
	prepareRender( encoder, camera ) {

		if ( this.activeChunks.length === 0 ) return;

		const cs = this._camState;
		const F = FrameUniforms.fields;
		const vpEl = F.viewProj.value.elements;
		const m = this.UB;
		for ( let i = 0; i < 16; i ++ ) m[ i ] = vpEl[ i ];
		for ( let i = 0; i < 3; i ++ ) m[ 48 + i ] = this._sun[ i ];

		const under = G.cameraUnderwater.value > 0.5;
		if ( this.shadowsOn && this.shadowDirty ) {
			// Never more often than the tier allows: a chunk streaming in, or the swim itself, used to re-draw every chunk
			// into the shadow map again and again. Between bakes the last map stays in use, with its own matrix.
			const now = G.time.value;
			if ( now - this._lastBakeT >= this.tier.shadowEvery[ under ? 0 : 1 ] || now < this._lastBakeT ) {
				const floorY = this.data.heightAt( cs.cx, cs.cz );
				this.updateShadowMatrix( cs.cx, min( - 4, floorY + 14 ), cs.cz );
				this.shadowDirty = false;
				this._lastBakeT = now;
				this._bakeShadowPass( encoder );
			}
		}

		const night = G.night.value || 0;
		const dayFactor = max( 0.14, 1.0 - night * 0.84 );
		const vx = cs.cx + this.data.offsetX, vz = cs.cz + this.data.offsetZ;
		const res = F.resolution.value;
		const W = res.x || 1280;

		m[ 32 ] = cs.cx; m[ 33 ] = cs.cy; m[ 34 ] = cs.cz; m[ 35 ] = G.time.value;
		m[ 36 ] = cs.rx; m[ 37 ] = cs.ry; m[ 38 ] = cs.rz; m[ 39 ] = cs.tanX;
		m[ 40 ] = cs.ux; m[ 41 ] = cs.uy; m[ 42 ] = cs.uz; m[ 43 ] = cs.tanY;
		m[ 44 ] = cs.fx; m[ 45 ] = cs.fy; m[ 46 ] = cs.fz; m[ 47 ] = camera.near || 0.1;
		m[ 51 ] = zoneG( vx, vz, cs.cy ); // the zone at the eye (the shaders' own zone())
		// res: x = width (0 marks the shadow pass), y = eye under water, z / w = where the far blend starts / ends
		m[ 52 ] = W;
		m[ 53 ] = under ? 1 : 0;
		m[ 54 ] = this.tier.fog[ 0 ];
		m[ 55 ] = this.tier.fog[ 1 ];
		m[ 56 ] = G.exposure.value || 0.68;
		m[ 57 ] = dayFactor;
		m[ 58 ] = this._detNow;
		m[ 59 ] = G.seaLevel.value || 0;

		this.queue.writeBuffer( this.ubo, 0, m );

	}

	_bakeShadowPass( encoder ) {

		const r = encoder.beginRenderPass( {
			colorAttachments: [],
			depthStencilAttachment: { view: this.tShadowView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
		} );
		r.setBindGroup( 0, this.bg0s );
		let draws = 0;
		for ( let k = 0; k < this.activeChunks.length; k ++ ) {
			const ch = this.activeChunks[ k ];
			if ( ch._near > 300 ) continue; // beyond the map's 210 m box, corners included
			r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
			if ( ch.T.ni > 0 ) {
				r.setPipeline( this.pTerrSh );
				r.setVertexBuffer( 0, ch.vbTerrain );
				r.setVertexBuffer( 1, ch.ibSolids );
				r.setIndexBuffer( ch.ibTerrain, 'uint32' );
				r.drawIndexed( ch.T.ni, 1, 0, 0, ch.Wd.solids.nSolid );
				draws ++;
			}
			r.setPipeline( this.pSolidSh );
			r.setVertexBuffer( 0, this.vbMesh );
			r.setVertexBuffer( 1, ch.ibSolids );
			r.setIndexBuffer( this.ibMesh, 'uint32' );
			for ( let i = 0; i < 12; i ++ ) {
				const g = ch.Wd.solids.ranges[ i ];
				if ( g[ 1 ] ) { r.drawIndexed( this.meshes[ i ].ib.length, g[ 1 ], this.meshes[ i ].i0, this.meshes[ i ].v0, g[ 0 ] ); draws ++; }
			}
			if ( this.LV < 2 ) {
				for ( let i = 0; i < NCHUNK; i ++ ) {
					if ( ch.Wd.chunks[ i ].n ) {
						r.setVertexBuffer( 1, ch.ibChunk[ i ] );
						r.drawIndexed( this.meshes[ 14 + i ].ib.length, ch.Wd.chunks[ i ].n, this.meshes[ 14 + i ].i0, this.meshes[ 14 + i ].v0, 0 );
						draws ++;
					}
				}
				for ( let i = 0; i < 6; i ++ ) {
					if ( ch.Wd.props[ i ].n ) {
						r.setVertexBuffer( 1, ch.ibProp[ i ] );
						r.drawIndexed( this.meshes[ 4 + i ].ib.length, ch.Wd.props[ i ].n, this.meshes[ 4 + i ].i0, this.meshes[ 4 + i ].v0, 0 );
						draws ++;
					}
				}
			}
			if ( ch.Wd.big.n > 0 ) {
				r.setPipeline( this.pLeafSh );
				r.setVertexBuffer( 0, ch.ibBig );
				r.draw( 6, ch.Wd.big.n );
				draws ++;
			}
		}
		r.end();
		if ( this.stats ) this.stats.draws += draws;

	}

	// thin > 0 (instanced meshes only): cells past that distance draw a share thin / distance of their instances (the
	// first ones: they are in scattered order), one draw per cell.
	_drawChunkCells( r, ch, start, lo, hi, mar, indexed, verts, minD, maxD, nSolidInst = 0, thin = 0 ) {

		const cs = this._camState;
		const cx = cs.cx, cy = cs.cy, cz = cs.cz;
		const fx = cs.fx, fy = cs.fy, fz = cs.fz;
		const rx = cs.rx, ry = cs.ry, rz = cs.rz;
		const ux = cs.ux, uy = cs.uy, uz = cs.uz;
		const tx = cs.tanX, ty = cs.tanY;
		const ds = indexed === 1 ? 1 : this._detNow * this._detNow;
		const hw = CELLW * 0.5, ex = hw + mar, min2 = minD * minD * ds, max2 = maxD * maxD * ds;
		const ox = ch.x0 - this.data.offsetX, oz = ch.z0 - this.data.offsetZ;
		const rowOrd = this._rowOrd;

		let cr = floor( ( cz - oz ) / CELLW ) | 0;
		cr = cr < 0 ? 0 : cr > SUBCELLS - 1 ? SUBCELLS - 1 : cr;
		let rn = 0; rowOrd[ rn ++ ] = cr;
		for ( let d = 1; d < SUBCELLS; d ++ ) {
			if ( cr - d >= 0 ) rowOrd[ rn ++ ] = cr - d;
			if ( cr + d < SUBCELLS ) rowOrd[ rn ++ ] = cr + d;
		}

		for ( let k = 0; k < SUBCELLS; k ++ ) {
			const rw = rowOrd[ k ], row = rw * SUBCELLS, pz = oz + ( rw + 0.5 ) * CELLW - cz, hz = max( abs( pz ) - hw, 0 );
			let run = - 1;
			for ( let x = 0; x <= SUBCELLS; x ++ ) {
				const c = row + x;
				let v = false, hc = 0;
				if ( x < SUBCELLS ) {
					const l = lo[ c ], h = hi[ c ];
					if ( l <= h ) {
						const px = ox + ( x + 0.5 ) * CELLW - cx, py = ( l + h ) * 0.5 - cy, ey = ( h - l ) * 0.5 + mar;
						const hx = max( abs( px ) - hw, 0 ), h2 = hx * hx + hz * hz;
						hc = h2;
						if ( h2 < max2 && h2 >= min2 ) {
							const lim = px * fx + py * fy + pz * fz + ex * abs( fx ) + ey * abs( fy ) + ex * abs( fz );
							if ( lim >= 0 && abs( px * rx + py * ry + pz * rz ) - ex * ( abs( rx ) + abs( rz ) ) - ey * abs( ry ) <= lim * tx ) {
								v = abs( px * ux + py * uy + pz * uz ) - ex * ( abs( ux ) + abs( uz ) ) - ey * abs( uy ) <= lim * ty;
							}
						}
					}
				}
				if ( v && thin > 0 ) {
					const a = start[ c ];
					let n = start[ c + 1 ] - a;
					if ( n > 0 ) {
						const hT = sqrt( hc ) + 8; // about the middle of the cell's near half
						if ( hT > thin ) n = Math.ceil( n * max( 0.25, thin / hT ) );
						r.drawIndexed( indexed.ib.length, n, indexed.i0, indexed.v0, a );
						this._tris += indexed.ib.length / 3 * n;
						this._draws ++;
					}
				} else if ( v ) {
					if ( run < 0 ) run = c;
				} else if ( run >= 0 ) {
					const a = start[ run ], n = start[ c ] - a;
					if ( n > 0 ) {
						if ( indexed === 1 ) { r.drawIndexed( n * 6, 1, a * 6, 0, nSolidInst ); this._tris += n * 2; }
						else if ( indexed ) { r.drawIndexed( indexed.ib.length, n, indexed.i0, indexed.v0, a ); this._tris += indexed.ib.length / 3 * n; }
						else { r.draw( verts, n, 0, a ); this._tris += ( verts - 2 ) * n; }
						this._draws ++;
					}
					run = - 1;
				}
			}
		}

	}

	// Draws the complete seakelp2 world directly into SceneRenderer's opaque HDR pass (before opaqueCopy & WaterMaterial).
	// Every loop skips the chunks whose box is out of view (_vis / _visW) or whose nearest edge (_near) is past the
	// layer's reach, before any state is set for them.
	drawOpaque( r ) {

		const act = this.activeChunks, nA = act.length;
		if ( nA === 0 ) return;
		this._draws = 0;
		this._tris = 0;
		const tier = this.tier, M = this.meshes;
		// seen from above, through the surface: the fish only close by, and on light no glints (they are lost in the glitter of the surface)
		const under = G.cameraUnderwater.value > 0.5;
		const fishReach = under ? tier.fish : tier.fish * 0.6, mantaReach = under ? tier.manta : tier.manta * 0.7;
		const glints = under || this.LV < 2;

		r.setBindGroup( 0, this.bg0 );

		// 1. 3D Surface Nets terrain across active chunks. No distance limit inside a drawn chunk: the island's own sea floor
		// is left out under it (coversNode), so every cell of it in view has to be there.
		r.setPipeline( this.pTerrain );
		for ( let k = 0; k < nA; k ++ ) {
			const ch = act[ k ];
			if ( ! ch._vis || ! ( ch.T.ni > 0 ) ) continue;
			r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
			r.setVertexBuffer( 0, ch.vbTerrain );
			r.setVertexBuffer( 1, ch.ibSolids );
			r.setIndexBuffer( ch.ibTerrain, 'uint32' );
			this._drawChunkCells( r, ch, ch.T.start, ch.T.lo, ch.T.hi, 1.5, 1, 0, 0, 1e4, ch.Wd.solids.nSolid );
		}

		// 2. Solid meshes (boulders, sponges, corals, tubes, rock chunks, pebbles, whale flukes, shipwrecks)
		r.setPipeline( this.pSolid );
		r.setVertexBuffer( 0, this.vbMesh );
		r.setIndexBuffer( this.ibMesh, 'uint32' );
		for ( let k = 0; k < nA; k ++ ) {
			const ch = act[ k ];
			if ( ! ch._visW || ch._near > tier.solids ) continue;
			r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
			r.setVertexBuffer( 1, ch.ibSolids );
			const farB = ch._near > 30; // past 30 m the four boulders (ranges 0-3) are drawn with their far meshes
			for ( let i = 0; i < 12; i ++ ) {
				const g = ch.Wd.solids.ranges[ i ];
				if ( g[ 1 ] ) {
					const mesh = farB && i < 4 ? M[ 29 + i ] : M[ i ];
					r.drawIndexed( mesh.ib.length, g[ 1 ], mesh.i0, mesh.v0, g[ 0 ] );
					this._draws ++;
					this._tris += mesh.ib.length / 3 * g[ 1 ];
				}
			}
			if ( ! ch._vis ) continue; // the rock chunks and props stand on the ground: inside the tight box
			for ( let i = 0; i < NCHUNK; i ++ ) {
				const c = ch.Wd.chunks[ i ];
				if ( ! c.n ) continue;
				const big = i > 2 && i < 6, reach = i > 5 ? 30 : big ? 40 : 96;
				if ( ch._near > ( big ? 150 : reach ) ) continue;
				r.setVertexBuffer( 1, ch.ibChunk[ i ] );
				if ( ch._near <= reach ) this._drawChunkCells( r, ch, c.start, c.lo, c.hi, 3, M[ 14 + i ], 0, 0, reach, 0, i < 3 ? tier.thinAt : 0 );
				if ( big ) this._drawChunkCells( r, ch, c.start, c.lo, c.hi, 3, M[ 20 + i ], 0, 40, 150 );
			}
			// props: sponges (0-2), corals (3, 4: full mesh to 6 m) and tube sponges (5: full mesh to 9 m), each with its far mesh
			// past that, thinned with distance on the lighter tiers
			const reach = tier.props;
			if ( ch._near > reach ) continue;
			for ( let i = 0; i < 6; i ++ ) {
				const prp = ch.Wd.props[ i ];
				if ( ! prp.n ) continue;
				const split = i === 5 ? ( this.LV > 1 ? 4 : 9 ) : i === 3 || i === 4 ? 6 : 0;
				r.setVertexBuffer( 1, ch.ibProp[ i ] );
				if ( split === 0 ) this._drawChunkCells( r, ch, prp.start, prp.lo, prp.hi, 3, M[ 4 + i ], 0, 0, reach, 0, tier.thinAt );
				else {
					if ( ch._near <= split ) this._drawChunkCells( r, ch, prp.start, prp.lo, prp.hi, 3, M[ 4 + i ], 0, 0, split );
					this._drawChunkCells( r, ch, prp.start, prp.lo, prp.hi, 3, i === 5 ? M[ 26 ] : this.LV > 1 ? M[ 24 + i ] : M[ 18 + i ], 0, split, reach, 0, tier.thinAt );
				}
			}
		}

		// 3. Manta rays & fish schools
		r.setPipeline( this.pManta );
		r.setVertexBuffer( 0, this.vbMesh );
		r.setIndexBuffer( this.ibMesh, 'uint32' );
		for ( let k = 0; k < nA; k ++ ) {
			const ch = act[ k ];
			if ( ch.Wd.nManta > 0 && ch._visW && ch._near < mantaReach ) {
				r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
				r.setVertexBuffer( 1, ch.ibManta );
				r.drawIndexed( this.MANTA.ib.length, ch.Wd.nManta, this.MANTA.i0, this.MANTA.v0, 0 );
				this._draws ++;
				this._tris += this.MANTA.ib.length / 3 * ch.Wd.nManta;
			}
		}
		r.setPipeline( this.pFish );
		for ( let k = 0; k < nA; k ++ ) {
			const ch = act[ k ];
			if ( ch.Wd.nFish > 0 && ch._visW && ch._near < fishReach ) {
				r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
				r.setVertexBuffer( 1, ch.ibFish );
				r.drawIndexed( this.FISH.ib.length, ch.Wd.nFish, this.FISH.i0, this.FISH.v0, 0 );
				this._draws ++;
				this._tris += this.FISH.ib.length / 3 * ch.Wd.nFish;
			}
		}

		// 4. Kelp columns, ribbons & glowing ground cover carpets (9-row close, 5-row mid, 3-row far, small carpet)
		const leafNear = tier.leafNear, leafMid = tier.leafMid;
		if ( leafNear > 0 ) {
			r.setPipeline( this.pLeaf );
			for ( let k = 0; k < nA; k ++ ) {
				const ch = act[ k ];
				if ( ch.Wd.big.n > 0 && ch._vis && ch._near < leafNear ) {
					r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
					r.setVertexBuffer( 0, ch.ibBig );
					this._drawChunkCells( r, ch, ch.Wd.big.start, ch.Wd.big.lo, ch.Wd.big.hi, 5, false, 18, 0, leafNear );
				}
			}
		}
		r.setPipeline( this.pLeaf5 );
		for ( let k = 0; k < nA; k ++ ) {
			const ch = act[ k ];
			if ( ch.Wd.big.n > 0 && ch._vis && ch._near < leafMid ) {
				r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
				r.setVertexBuffer( 0, ch.ibBig );
				this._drawChunkCells( r, ch, ch.Wd.big.start, ch.Wd.big.lo, ch.Wd.big.hi, 5, false, 10, leafNear, leafMid );
			}
		}
		r.setPipeline( this.pLeafF );
		for ( let k = 0; k < nA; k ++ ) {
			const ch = act[ k ];
			if ( ch.Wd.bigF.n > 0 && ch._vis && ch._near < 150 ) {
				r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
				r.setVertexBuffer( 0, ch.ibBigF );
				this._drawChunkCells( r, ch, ch.Wd.bigF.start, ch.Wd.bigF.lo, ch.Wd.bigF.hi, 5, false, 6, leafMid, 150 );
			}
		}
		r.setPipeline( this.pLeafS );
		for ( let k = 0; k < nA; k ++ ) {
			const ch = act[ k ];
			if ( ch.Wd.small.n > 0 && ch._vis && ch._near < tier.carpet ) {
				r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
				r.setVertexBuffer( 0, ch.ibSmall );
				this._drawChunkCells( r, ch, ch.Wd.small.start, ch.Wd.small.lo, ch.Wd.small.hi, 1.5, false, 6, 0, tier.carpet );
			}
		}

		// 5. Twinkling bioluminescent kelp glints (when underwater or close)
		r.setPipeline( this.pGl );
		for ( let k = 0; k < nA; k ++ ) {
			const ch = act[ k ];
			if ( glints && ch.Wd.nGl > 0 && ch._visW && ch._near < tier.glint ) {
				r.setBindGroup( 1, this.bgChunks, [ ch._slot * CHUNK_UBO_STRIDE ] );
				r.setVertexBuffer( 0, ch.ibGl );
				r.draw( 4, ch.Wd.nGl );
				this._draws ++;
				this._tris += 2 * ch.Wd.nGl;
			}
		}

		// counted with the renderer's own draws: the HUD's read-out left this whole world out
		if ( this.stats ) {
			this.stats.draws += this._draws;
			this.stats.triangles += this._tris;
		}

	}

	// ---------------------------------------------------------------- 3D SDF Collision for Underwater Swimmer
	sampleWorldSD( lx, ly, lz ) {

		const wx = lx + this.data.offsetX, wz = lz + this.data.offsetZ;
		const cx = floor( wx / CHUNK_W ), cz = floor( wz / CHUNK_W );
		const ch = this.chunksMap.get( `${ cx },${ cz }` );
		if ( ! ch || ch.empty || ! ch.colD ) return - 1;
		const bY = sampleBaseY( ch.baseGrid, ch.ox, ch.oz, wx, wz );
		const cnx = NX_C >> 1, cny = NY_C >> 1, cnz = NZ_C >> 1, vs2 = VS * 2;
		const x = ( wx - ch.ox ) / vs2, y = ( ly - bY - OY_REL ) / vs2, z = ( wz - ch.oz ) / vs2;
		if ( y < 1 || y >= cny - 2 || x < 1 || x >= cnx - 2 || z < 1 || z >= cnz - 2 ) return y < 1 ? 1 : - 1;
		const ix = x | 0, iy = y | 0, iz = z | 0, u = x - ix, v = y - iy, w = z - iz;
		const col = ch.colD, sl = cnx * cny;
		const i0 = ix + cnx * ( iy + cny * iz );
		const a00 = col[ i0 ] + ( col[ i0 + 1 ] - col[ i0 ] ) * u;
		const a10 = col[ i0 + cnx ] + ( col[ i0 + cnx + 1 ] - col[ i0 + cnx ] ) * u;
		const a01 = col[ i0 + sl ] + ( col[ i0 + sl + 1 ] - col[ i0 + sl ] ) * u;
		const a11 = col[ i0 + sl + cnx ] + ( col[ i0 + sl + cnx + 1 ] - col[ i0 + sl ] ) * u;
		const b0 = a00 + ( a10 - a00 ) * v, b1 = a01 + ( a11 - a01 ) * v;
		return ( b0 + ( b1 - b0 ) * w ) / 127;

	}

	ownsFloorAt( lx, lz ) {

		const wx = lx + this.data.offsetX, wz = lz + this.data.offsetZ;
		const cx = floor( wx / CHUNK_W ), cz = floor( wz / CHUNK_W );
		const ch = this.chunksMap.get( `${ cx },${ cz }` );
		if ( ! ch || ch.empty || ! ch.baseGrid ) return false;
		const bY = sampleBaseY( ch.baseGrid, ch.ox, ch.oz, wx, wz );
		const gx = clamp( ( wx - ch.ox ) / VS, 0, NX_C - 1.001 ) | 0;
		const gz = clamp( ( wz - ch.oz ) / VS, 0, NZ_C - 1.001 ) | 0;
		const sm = ch.baseGrid[ ( gx + NX_C * gz ) * 2 + 1 ];
		return bY < - 2.35 && sm > 0.35;

	}

	resolveSwim( pos, vel, radius = 0.48 ) {

		if ( pos.y > - 1.4 || ! this.ownsFloorAt( pos.x, pos.z ) ) return;
		for ( let k = 0; k < 3; k ++ ) {
			CS[ 0 ] = this.sampleWorldSD( pos.x, pos.y, pos.z );
			const s = CS[ 0 ] + radius;
			if ( s <= 0 ) break;
			for ( let j = 1; j < 7; j ++ ) {
				CS[ j ] = this.sampleWorldSD( pos.x + CE[ j * 3 ], pos.y + CE[ j * 3 + 1 ], pos.z + CE[ j * 3 + 2 ] );
			}
			let gx = CS[ 1 ] - CS[ 2 ], gy = CS[ 3 ] - CS[ 4 ], gz = CS[ 5 ] - CS[ 6 ];
			const l = sqrt( gx * gx + gy * gy + gz * gz );
			if ( l < 0.075 ) break;
			gx /= l; gy /= l; gz /= l;
			pos.x -= gx * s; pos.y -= gy * s; pos.z -= gz * s;
			const vn = vel.x * gx + vel.y * gy + vel.z * gz;
			if ( vn > 0 ) { vel.x -= gx * vn; vel.y -= gy * vn; vel.z -= gz * vn; }
		}

	}

}
