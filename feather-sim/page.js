window.featherModule = () => {
let wasm_bindgen = (function(exports) {
    let script_src;
    if (typeof document !== 'undefined' && document.currentScript !== null) {
        script_src = new URL(document.currentScript.src, location.href).toString();
    }

    class Simulator {
        static __wrap(ptr) {
            const obj = Object.create(Simulator.prototype);
            obj.__wbg_ptr = ptr;
            SimulatorFinalization.register(obj, obj.__wbg_ptr, obj);
            return obj;
        }
        __destroy_into_raw() {
            const ptr = this.__wbg_ptr;
            this.__wbg_ptr = 0;
            SimulatorFinalization.unregister(this);
            return ptr;
        }
        free() {
            const ptr = this.__destroy_into_raw();
            wasm.__wbg_simulator_free(ptr, 0);
        }
        /**
         * Flies on by `seconds` without drawing.
         * @param {number} seconds
         */
        advance(seconds) {
            wasm.simulator_advance(this.__wbg_ptr, seconds);
        }
        /**
         * The air at the pilot's hand: the mean wind, to the east and to the north, and the gusts' rms [m/s].
         * @returns {Float32Array}
         */
        air_at_hand() {
            const ret = wasm.simulator_air_at_hand(this.__wbg_ptr);
            var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
            return v1;
        }
        /**
         * Frees the graphics card at once, ahead of `free`.
         */
        close() {
            wasm.simulator_close(this.__wbg_ptr);
        }
        /**
         * The sticks: elevator (back positive) and rudder (right positive) from -1 to 1, throttle from 0 to 1.
         * @param {number} elevator
         * @param {number} rudder
         * @param {number} throttle
         */
        controls(elevator, rudder, throttle) {
            wasm.simulator_controls(this.__wbg_ptr, elevator, rudder, throttle);
        }
        /**
         * `assets`: a Map of names to promises of Uint8Arrays and, of pictures, ImageBitmaps, which may still be on their way; `most` and `own`: as for
         * `hold_pace`, which goes on from the start; `small`: little memory for textures, as in a phone. The land's pictures stay as fine as the first level
         * has them: that is found by a quick trial of the graphics card. `tell` is called with how much of the start is done, 0 to 1; what it
         * promises is waited for, so that the browser has its turns, and what it throws ends the start. Rejects with that, with what a file's promise was rejected with, and where the browser has no WebGPU; the graphics card is then free again.
         * @param {HTMLCanvasElement} canvas
         * @param {Map<any, any>} assets
         * @param {number} most
         * @param {string | null | undefined} own
         * @param {boolean} small
         * @param {Function | null} [tell]
         * @returns {Promise<Simulator>}
         */
        static create(canvas, assets, most, own, small, tell) {
            const val2 = +most;
            const val3 = +small;
            var ptr0 = isLikeNone(own) ? 0 : passStringToWasm0(own, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len0 = WASM_VECTOR_LEN;
            const ret = wasm.simulator_create(canvas, assets, val2, ptr0, len0, val3, isLikeNone(tell) ? 0 : addToExternrefTable0(tell));
            return ret;
        }
        /**
         * What has broken, in order, each as the part and the load over what it bears: "left wing 1.12", by commas.
         * @returns {string}
         */
        damage() {
            let deferred1_0;
            let deferred1_1;
            try {
                const ret = wasm.simulator_damage(this.__wbg_ptr);
                deferred1_0 = ret[0];
                deferred1_1 = ret[1];
                return getStringFromWasm0(ret[0], ret[1]);
            } finally {
                wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
            }
        }
        /**
         * Draws the moment as it is; `dt`: since the last picture [s].
         * @param {number} dt
         */
        draw(dt) {
            wasm.simulator_draw(this.__wbg_ptr, dt);
        }
        /**
         * At each refresh of the display, with its time [ms]: whether a picture is due.
         * @param {number} now
         * @returns {boolean}
         */
        due(now) {
            const ret = wasm.simulator_due(this.__wbg_ptr, now);
            return ret !== 0;
        }
        /**
         * The airplane's sticks as the help sets them: elevator, rudder, throttle.
         * @returns {Float32Array}
         */
        flown() {
            const ret = wasm.simulator_flown(this.__wbg_ptr);
            var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
            return v1;
        }
        /**
         * The forces' numbers and scales, as JSON, of the last picture that showed them: null before.
         * @returns {string}
         */
        forces() {
            let deferred1_0;
            let deferred1_1;
            try {
                const ret = wasm.simulator_forces(this.__wbg_ptr);
                deferred1_0 = ret[0];
                deferred1_1 = ret[1];
                return getStringFromWasm0(ret[0], ret[1]);
            } finally {
                wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
            }
        }
        /**
         * Flies on to `now` [ms, as requestAnimationFrame gives it] and draws.
         * @param {number} now
         */
        frame(now) {
            wasm.simulator_frame(this.__wbg_ptr, now);
        }
        /**
         * Another speed for the throw that is to come [m/s].
         * @param {number} speed
         */
        hold(speed) {
            wasm.simulator_hold(this.__wbg_ptr, speed);
        }
        /**
         * The best picture that this computer draws in time, from now on: of the visitor's `own` level, or else of any. `most`: of the picture's side
         * as rendered over the canvas's.
         * @param {string | null | undefined} own
         * @param {number} most
         */
        hold_pace(own, most) {
            const val2 = +most;
            var ptr0 = isLikeNone(own) ? 0 : passStringToWasm0(own, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len0 = WASM_VECTOR_LEN;
            wasm.simulator_hold_pace(this.__wbg_ptr, ptr0, len0, val2);
        }
        /**
         * Thrown from the pilot's hand, or flying already: at `height` over the ground [m], `speed` through the air [m/s], pitch and heading [deg].
         * @param {number} height
         * @param {number} speed
         * @param {number} pitch
         * @param {number} heading
         */
        launch(height, speed, pitch, heading) {
            wasm.simulator_launch(this.__wbg_ptr, height, speed, pitch, heading);
        }
        /**
         * Where the air rises best within reach of the airplane now: x, y [m] and the climb [m/s], a far one counting less. Nothing if none does.
         * Round `x`, `y`, where it was the last time, as long as it rises there: a thermal is followed, and not left for one a little better.
         * @param {number | null} [x]
         * @param {number | null} [y]
         * @returns {Float32Array}
         */
        lift_near(x, y) {
            const ret = wasm.simulator_lift_near(this.__wbg_ptr, !isLikeNone(x), isLikeNone(x) ? 0 : x, !isLikeNone(y), isLikeNone(y) ? 0 : y);
            var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
            return v1;
        }
        /**
         * Where the picture is seen and the sound heard from: place, velocity, and which way is right, world axes [m, m/s].
         * @returns {Float32Array}
         */
        listener() {
            const ret = wasm.simulator_listener(this.__wbg_ptr);
            var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
            return v1;
        }
        /**
         * Turns the view [rad], and zooms it (more than 1: closer).
         * @param {number} right
         * @param {number} up
         * @param {number} zoom
         */
        look(right, up, zoom) {
            wasm.simulator_look(this.__wbg_ptr, right, up, zoom);
        }
        /**
         * A ring on the ground to land in, of a radius [m]; none with 0.
         * @param {number} x
         * @param {number} y
         * @param {number} radius
         */
        mark(x, y, radius) {
            wasm.simulator_mark(this.__wbg_ptr, x, y, radius);
        }
        /**
         * How it goes, as JSON: the level, the picture as rendered [px], pictures a second, and whether the graphics card is too slow for sixty of the
         * plainest.
         * @returns {string}
         */
        pace() {
            let deferred1_0;
            let deferred1_1;
            try {
                const ret = wasm.simulator_pace(this.__wbg_ptr);
                deferred1_0 = ret[0];
                deferred1_1 = ret[1];
                return getStringFromWasm0(ret[0], ret[1]);
            } finally {
                wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
            }
        }
        /**
         * The canvas's size, and `most` as for `hold_pace`.
         * @param {number} width
         * @param {number} height
         * @param {number} most
         */
        resize(width, height, most) {
            wasm.simulator_resize(this.__wbg_ptr, width, height, most);
        }
        /**
         * Back in time by `seconds`, at most a minute; what is left to go back [s].
         * @param {number} seconds
         * @returns {number}
         */
        rewind(seconds) {
            const ret = wasm.simulator_rewind(this.__wbg_ptr, seconds);
            return ret;
        }
        /**
         * Of the forces' view: along the span "lift", "profile" or "induced" drag, and on the surface "pressure", "shear" or "stall"; anything else: none.
         * @param {string} along
         * @param {string} surface
         */
        set_forces(along, surface) {
            let ptr0, len0, ptr1, len1;
            try {
                ptr0 = passStringToWasm0(along, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
                len0 = WASM_VECTOR_LEN;
                ptr1 = passStringToWasm0(surface, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
                len1 = WASM_VECTOR_LEN;
            } catch (e) {
                if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
                if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
                throw e;
            }
            wasm.simulator_set_forces(this.__wbg_ptr, ptr0, len0, ptr1, len1);
        }
        /**
         * How the sticks are helped: 0 not at all, 1 what shakes is damped, 2 a bank and a speed are held, `speed` with the stick let go [m/s]. `gyro`: the sensitivity of the board's
         * stabilizer, which damps, 0 to 125.
         * @param {number} level
         * @param {number} speed
         * @param {number} gyro
         */
        set_help(level, speed, gyro) {
            wasm.simulator_set_help(this.__wbg_ptr, level, speed, gyro);
        }
        /**
         * The picture as it is said here, whatever it takes: "low", "medium", "high" or "ultra", and its side as rendered over the canvas's.
         * @param {string} level
         * @param {number} scale
         */
        set_quality(level, scale) {
            const val2 = +scale;
            const ptr0 = passStringToWasm0(level, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            wasm.simulator_set_quality(this.__wbg_ptr, ptr0, len0, val2);
        }
        /**
         * 0: stands still; 1: as it is; more: faster.
         * @param {number} speed
         */
        set_speed(speed) {
            wasm.simulator_set_speed(this.__wbg_ptr, speed);
        }
        /**
         * For a scene that stands still (`advance` not called): the frames are averaged, and after a second or so are as sharp and smooth as can be.
         * @param {boolean} still
         */
        set_still(still) {
            wasm.simulator_set_still(this.__wbg_ptr, still);
        }
        /**
         * "pilot" (on the ground, eyes on the airplane), "chase", "onboard", or "orbit".
         * @param {string} name
         */
        set_view(name) {
            const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            wasm.simulator_set_view(this.__wbg_ptr, ptr0, len0);
        }
        /**
         * The weather as JSON, by the names of `flight::Weather`; those left out go to their defaults.
         * @param {string} json
         */
        set_weather(json) {
            const ptr0 = passStringToWasm0(json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ret = wasm.simulator_set_weather(this.__wbg_ptr, ptr0, len0);
            if (ret[1]) {
                throw takeFromExternrefTable0(ret[0]);
            }
        }
        /**
         * What is drawn over the world: "air" (how it moves), "forces", "trail".
         * @param {string} what
         * @param {boolean} on
         */
        show(what, on) {
            const val2 = +on;
            const ptr0 = passStringToWasm0(what, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            wasm.simulator_show(this.__wbg_ptr, ptr0, len0, val2);
        }
        /**
         * Along the wing from the left tip (-1) to the right (1): the place, the angle of attack, and the one that stalls it [deg].
         * @returns {Float32Array}
         */
        span() {
            const ret = wasm.simulator_span(this.__wbg_ptr);
            var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
            return v1;
        }
        /**
         * Looks from a place `up` over the ground [m], toward a heading and a pitch, with a vertical field of view [rad]: for pictures of the world.
         * @param {number} x
         * @param {number} y
         * @param {number} up
         * @param {number} heading
         * @param {number} pitch
         * @param {number} fov
         */
        stand(x, y, up, heading, pitch, fov) {
            wasm.simulator_stand(this.__wbg_ptr, x, y, up, heading, pitch, fov);
        }
        /**
         * The telemetry's floats, by `telemetry_names`: a view of the module's memory, to be read at once.
         * @returns {Float32Array}
         */
        telemetry() {
            const ret = wasm.simulator_telemetry(this.__wbg_ptr);
            return ret;
        }
        /**
         * @returns {string}
         */
        static telemetry_names() {
            let deferred1_0;
            let deferred1_1;
            try {
                const ret = wasm.simulator_telemetry_names();
                deferred1_0 = ret[0];
                deferred1_1 = ret[1];
                return getStringFromWasm0(ret[0], ret[1]);
            } finally {
                wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
            }
        }
        /**
         * What each pass of a frame takes on the GPU, as text. From the first call on, the layers' share is told apart.
         * @returns {string}
         */
        times() {
            let deferred1_0;
            let deferred1_1;
            try {
                const ret = wasm.simulator_times(this.__wbg_ptr);
                deferred1_0 = ret[0];
                deferred1_1 = ret[1];
                return getStringFromWasm0(ret[0], ret[1]);
            } finally {
                wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
            }
        }
        /**
         * Waits, at most half an hour, for a thermal within reach of a glide from `height` over the ground [m]: gives where it is (heading [deg], distance
         * [m]) and its climb [m/s], and lets the day go on to that time. Nothing, and no time gone, if none comes.
         * @param {number} height
         * @returns {Float32Array}
         */
        wait_for_lift(height) {
            const ret = wasm.simulator_wait_for_lift(this.__wbg_ptr, height);
            var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
            return v1;
        }
        /**
         * @returns {string}
         */
        weather() {
            let deferred1_0;
            let deferred1_1;
            try {
                const ret = wasm.simulator_weather(this.__wbg_ptr);
                deferred1_0 = ret[0];
                deferred1_1 = ret[1];
                return getStringFromWasm0(ret[0], ret[1]);
            } finally {
                wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
            }
        }
        /**
         * The rows of a panel of the weather: name, label, unit, min, max, step, help. And days to choose from: name, weather, what it teaches.
         * @returns {string}
         */
        weather_fields() {
            let deferred1_0;
            let deferred1_1;
            try {
                const ret = wasm.simulator_weather_fields(this.__wbg_ptr);
                deferred1_0 = ret[0];
                deferred1_1 = ret[1];
                return getStringFromWasm0(ret[0], ret[1]);
            } finally {
                wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
            }
        }
        /**
         * @returns {string}
         */
        weather_presets() {
            let deferred1_0;
            let deferred1_1;
            try {
                const ret = wasm.simulator_weather_presets(this.__wbg_ptr);
                deferred1_0 = ret[0];
                deferred1_1 = ret[1];
                return getStringFromWasm0(ret[0], ret[1]);
            } finally {
                wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
            }
        }
        /**
         * How long the processor was at a picture, the page's part included [ms]. Follows what the graphics card said of the last ones.
         * @param {number} ms
         */
        worked(ms) {
            wasm.simulator_worked(this.__wbg_ptr, ms);
        }
    }
    if (Symbol.dispose) Simulator.prototype[Symbol.dispose] = Simulator.prototype.free;
    exports.Simulator = Simulator;
    function __wbg_get_imports() {
        const import0 = {
            __proto__: null,
            __wbg_Error_02b8ce375795f720: function(arg0, arg1) {
                const ret = Error(getStringFromWasm0(arg0, arg1));
                return ret;
            },
            __wbg_Window_2eea0e8c11667edf: function(arg0) {
                const ret = arg0.Window;
                return ret;
            },
            __wbg_WorkerGlobalScope_3c7dac1200510f9e: function(arg0) {
                const ret = arg0.WorkerGlobalScope;
                return ret;
            },
            __wbg___wbindgen_debug_string_ad5ded44070a42e5: function(arg0, arg1) {
                const ret = debugString(arg1);
                const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
                const len1 = WASM_VECTOR_LEN;
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
            },
            __wbg___wbindgen_is_function_93e4d34929e77742: function(arg0) {
                const ret = typeof(arg0) === 'function';
                return ret;
            },
            __wbg___wbindgen_is_null_fd4dbb75614cd67b: function(arg0) {
                const ret = arg0 === null;
                return ret;
            },
            __wbg___wbindgen_is_string_df954406dca35efb: function(arg0) {
                const ret = typeof(arg0) === 'string';
                return ret;
            },
            __wbg___wbindgen_is_undefined_0f0b54445780118d: function(arg0) {
                const ret = arg0 === undefined;
                return ret;
            },
            __wbg___wbindgen_string_get_034cf9622094c65b: function(arg0, arg1) {
                const obj = arg1;
                const ret = typeof(obj) === 'string' ? obj : undefined;
                var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
                var len1 = WASM_VECTOR_LEN;
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
            },
            __wbg___wbindgen_throw_5fdf39e2e70b75b3: function(arg0, arg1) {
                throw new Error(getStringFromWasm0(arg0, arg1));
            },
            __wbg__wbg_cb_unref_ab6f575739c988e0: function(arg0) {
                arg0._wbg_cb_unref();
            },
            __wbg_addEventListener_bcd03727e08c6222: function() { return handleError(function (arg0, arg1, arg2, arg3) {
                arg0.addEventListener(getStringFromWasm0(arg1, arg2), arg3);
            }, arguments); },
            __wbg_beginComputePass_217b869c92423fd3: function(arg0, arg1) {
                const ret = arg0.beginComputePass(arg1);
                return ret;
            },
            __wbg_beginRenderPass_42a259ff4e5eca67: function() { return handleError(function (arg0, arg1) {
                const ret = arg0.beginRenderPass(arg1);
                return ret;
            }, arguments); },
            __wbg_call_4073268fc3103920: function() { return handleError(function (arg0, arg1) {
                const ret = arg0.call(arg1);
                return ret;
            }, arguments); },
            __wbg_call_7d3ce3f94da3e920: function() { return handleError(function (arg0, arg1, arg2) {
                const ret = arg0.call(arg1, arg2);
                return ret;
            }, arguments); },
            __wbg_clearBuffer_1e3222818279d144: function(arg0, arg1, arg2, arg3) {
                arg0.clearBuffer(arg1, arg2, arg3);
            },
            __wbg_clearBuffer_f85355bcc2ac4155: function(arg0, arg1, arg2) {
                arg0.clearBuffer(arg1, arg2);
            },
            __wbg_close_3476455b0b9633f5: function(arg0) {
                arg0.close();
            },
            __wbg_configure_508f3035b606bb74: function() { return handleError(function (arg0, arg1) {
                arg0.configure(arg1);
            }, arguments); },
            __wbg_constructor_3a8d834055305d57: function(arg0) {
                const ret = arg0.constructor;
                return ret;
            },
            __wbg_copyBufferToBuffer_058fe5a11db95e39: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
                arg0.copyBufferToBuffer(arg1, arg2, arg3, arg4);
            }, arguments); },
            __wbg_copyBufferToBuffer_ab515d9e18aba1b2: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
                arg0.copyBufferToBuffer(arg1, arg2, arg3, arg4, arg5);
            }, arguments); },
            __wbg_copyBufferToTexture_edcc3842b7bff3ee: function() { return handleError(function (arg0, arg1, arg2, arg3) {
                arg0.copyBufferToTexture(arg1, arg2, arg3);
            }, arguments); },
            __wbg_copyExternalImageToTexture_31b893b81cb7b8c1: function() { return handleError(function (arg0, arg1, arg2, arg3) {
                arg0.copyExternalImageToTexture(arg1, arg2, arg3);
            }, arguments); },
            __wbg_copyTextureToTexture_d9e6a01f80a1d38b: function() { return handleError(function (arg0, arg1, arg2, arg3) {
                arg0.copyTextureToTexture(arg1, arg2, arg3);
            }, arguments); },
            __wbg_createBindGroupLayout_db62c0c8d59c1362: function() { return handleError(function (arg0, arg1) {
                const ret = arg0.createBindGroupLayout(arg1);
                return ret;
            }, arguments); },
            __wbg_createBindGroup_e6598a031aa86476: function(arg0, arg1) {
                const ret = arg0.createBindGroup(arg1);
                return ret;
            },
            __wbg_createBuffer_abdff9466d60b4ee: function() { return handleError(function (arg0, arg1) {
                const ret = arg0.createBuffer(arg1);
                return ret;
            }, arguments); },
            __wbg_createCommandEncoder_2bf53c21b5947b1d: function(arg0, arg1) {
                const ret = arg0.createCommandEncoder(arg1);
                return ret;
            },
            __wbg_createComputePipeline_52bc43fee5ce6adb: function(arg0, arg1) {
                const ret = arg0.createComputePipeline(arg1);
                return ret;
            },
            __wbg_createPipelineLayout_cfa06d2b432b7035: function(arg0, arg1) {
                const ret = arg0.createPipelineLayout(arg1);
                return ret;
            },
            __wbg_createQuerySet_3d61ba92e8c331a8: function() { return handleError(function (arg0, arg1) {
                const ret = arg0.createQuerySet(arg1);
                return ret;
            }, arguments); },
            __wbg_createRenderPipeline_578e922ae509d0c4: function() { return handleError(function (arg0, arg1) {
                const ret = arg0.createRenderPipeline(arg1);
                return ret;
            }, arguments); },
            __wbg_createSampler_c47d9e091432ab0a: function(arg0, arg1) {
                const ret = arg0.createSampler(arg1);
                return ret;
            },
            __wbg_createShaderModule_e97d2748d02dfa91: function(arg0, arg1) {
                const ret = arg0.createShaderModule(arg1);
                return ret;
            },
            __wbg_createTexture_5f030a0cccdc8591: function() { return handleError(function (arg0, arg1) {
                const ret = arg0.createTexture(arg1);
                return ret;
            }, arguments); },
            __wbg_createView_09e0e676463cecea: function() { return handleError(function (arg0, arg1) {
                const ret = arg0.createView(arg1);
                return ret;
            }, arguments); },
            __wbg_delete_92343c87ea731ca3: function(arg0, arg1) {
                const ret = arg0.delete(arg1);
                return ret;
            },
            __wbg_destroy_850d580fdc17a0f5: function(arg0) {
                arg0.destroy();
            },
            __wbg_destroy_8a62fca90b215bdb: function(arg0) {
                arg0.destroy();
            },
            __wbg_destroy_d7cbd1006906693e: function(arg0) {
                arg0.destroy();
            },
            __wbg_dispatchWorkgroupsIndirect_2dfce7fcb3169c68: function(arg0, arg1, arg2) {
                arg0.dispatchWorkgroupsIndirect(arg1, arg2);
            },
            __wbg_dispatchWorkgroups_cc6e45e0753d875d: function(arg0, arg1, arg2, arg3) {
                arg0.dispatchWorkgroups(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0);
            },
            __wbg_document_40dee5b86b2bf5c8: function(arg0) {
                const ret = arg0.document;
                return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
            },
            __wbg_done_21a969b4bf5772fb: function(arg0) {
                const ret = arg0.done;
                return ret;
            },
            __wbg_drawIndexedIndirect_686d847fc932e172: function(arg0, arg1, arg2) {
                arg0.drawIndexedIndirect(arg1, arg2);
            },
            __wbg_drawIndexed_98ceae7826d3cf38: function(arg0, arg1, arg2, arg3, arg4, arg5) {
                arg0.drawIndexed(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5 >>> 0);
            },
            __wbg_drawIndirect_d0cbb79a4b462088: function(arg0, arg1, arg2) {
                arg0.drawIndirect(arg1, arg2);
            },
            __wbg_draw_1fec30819b27edeb: function(arg0, arg1, arg2, arg3, arg4) {
                arg0.draw(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
            },
            __wbg_end_aca75d4ac2b04bad: function(arg0) {
                arg0.end();
            },
            __wbg_end_c253c98163862dc7: function(arg0) {
                arg0.end();
            },
            __wbg_error_0b9aa66beeda96dc: function(arg0) {
                const ret = arg0.error;
                return ret;
            },
            __wbg_error_73905380a1fcfef9: function(arg0) {
                console.error(arg0);
            },
            __wbg_error_757e9472f8410341: function(arg0, arg1) {
                let deferred0_0;
                let deferred0_1;
                try {
                    deferred0_0 = arg0;
                    deferred0_1 = arg1;
                    console.error(getStringFromWasm0(arg0, arg1));
                } finally {
                    wasm.__wbindgen_free(deferred0_0, deferred0_1, 1);
                }
            },
            __wbg_features_21b67b9db055df6a: function(arg0) {
                const ret = arg0.features;
                return ret;
            },
            __wbg_features_71b22c9aab169b66: function(arg0) {
                const ret = arg0.features;
                return ret;
            },
            __wbg_finish_19a97d34cce03dd8: function(arg0, arg1) {
                const ret = arg0.finish(arg1);
                return ret;
            },
            __wbg_finish_8642c0ffd4348612: function(arg0) {
                const ret = arg0.finish();
                return ret;
            },
            __wbg_getContext_51a6006d3269c818: function() { return handleError(function (arg0, arg1, arg2) {
                const ret = arg0.getContext(getStringFromWasm0(arg1, arg2));
                return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
            }, arguments); },
            __wbg_getContext_b24a8ab7dbe50093: function() { return handleError(function (arg0, arg1, arg2) {
                const ret = arg0.getContext(getStringFromWasm0(arg1, arg2));
                return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
            }, arguments); },
            __wbg_getCurrentTexture_9f208d94dd233dd0: function() { return handleError(function (arg0) {
                const ret = arg0.getCurrentTexture();
                return ret;
            }, arguments); },
            __wbg_getMappedRange_7793601815075041: function() { return handleError(function (arg0, arg1, arg2) {
                const ret = arg0.getMappedRange(arg1, arg2);
                return ret;
            }, arguments); },
            __wbg_getPreferredCanvasFormat_1de1aae5b9a5e3df: function(arg0) {
                const ret = arg0.getPreferredCanvasFormat();
                return (__wbindgen_enum_GpuTextureFormat.indexOf(ret) + 1 || 102) - 1;
            },
            __wbg_get_126327ba9e1d9081: function(arg0, arg1) {
                const ret = arg0[arg1 >>> 0];
                return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
            },
            __wbg_get_6c0add69b42ebe98: function(arg0, arg1) {
                const ret = arg0.get(arg1);
                return ret;
            },
            __wbg_get_ce7b8250a72cbec9: function() { return handleError(function (arg0, arg1) {
                const ret = Reflect.get(arg0, arg1);
                return ret;
            }, arguments); },
            __wbg_gpu_d3192d6ec3a8dfb0: function(arg0) {
                const ret = arg0.gpu;
                return ret;
            },
            __wbg_has_d22b434b6960f9e3: function(arg0, arg1) {
                const ret = arg0.has(arg1);
                return ret;
            },
            __wbg_height_5cee2bf761cf585d: function(arg0) {
                const ret = arg0.height;
                return ret;
            },
            __wbg_height_81bf1e72cdfbe716: function(arg0) {
                const ret = arg0.height;
                return ret;
            },
            __wbg_instanceof_GpuInternalError_45c571db6064cba8: function(arg0) {
                let result;
                try {
                    result = arg0 instanceof GPUInternalError;
                } catch (_) {
                    result = false;
                }
                const ret = result;
                return ret;
            },
            __wbg_instanceof_GpuOutOfMemoryError_e31e89200639080c: function(arg0) {
                let result;
                try {
                    result = arg0 instanceof GPUOutOfMemoryError;
                } catch (_) {
                    result = false;
                }
                const ret = result;
                return ret;
            },
            __wbg_instanceof_GpuValidationError_d99878707b0b32ff: function(arg0) {
                let result;
                try {
                    result = arg0 instanceof GPUValidationError;
                } catch (_) {
                    result = false;
                }
                const ret = result;
                return ret;
            },
            __wbg_instanceof_ImageBitmap_de97937f037ecac3: function(arg0) {
                let result;
                try {
                    result = arg0 instanceof ImageBitmap;
                } catch (_) {
                    result = false;
                }
                const ret = result;
                return ret;
            },
            __wbg_instanceof_Window_a068c279556a11b5: function(arg0) {
                let result;
                try {
                    result = arg0 instanceof Window;
                } catch (_) {
                    result = false;
                }
                const ret = result;
                return ret;
            },
            __wbg_label_41404e58f675de82: function(arg0, arg1) {
                const ret = arg1.label;
                const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
                const len1 = WASM_VECTOR_LEN;
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
            },
            __wbg_length_6113f018ede03ea4: function(arg0) {
                const ret = arg0.length;
                return ret;
            },
            __wbg_limits_217740ad49b007bc: function(arg0) {
                const ret = arg0.limits;
                return ret;
            },
            __wbg_lost_48e29484f60b325f: function(arg0) {
                const ret = arg0.lost;
                return ret;
            },
            __wbg_mapAsync_ce2b6eca2cec92cb: function(arg0, arg1, arg2, arg3) {
                const ret = arg0.mapAsync(arg1 >>> 0, arg2, arg3);
                return ret;
            },
            __wbg_mark_ddd274499d99c1fc: function() { return handleError(function (arg0, arg1, arg2) {
                arg0.mark(getStringFromWasm0(arg1, arg2));
            }, arguments); },
            __wbg_maxBindGroupsPlusVertexBuffers_10dc68261d86255f: function(arg0) {
                const ret = arg0.maxBindGroupsPlusVertexBuffers;
                return ret;
            },
            __wbg_maxBindGroups_5891004bb0ead0d3: function(arg0) {
                const ret = arg0.maxBindGroups;
                return ret;
            },
            __wbg_maxBindingsPerBindGroup_c923a00c206afc1d: function(arg0) {
                const ret = arg0.maxBindingsPerBindGroup;
                return ret;
            },
            __wbg_maxBufferSize_4dc582b84f35b452: function(arg0) {
                const ret = arg0.maxBufferSize;
                return ret;
            },
            __wbg_maxColorAttachmentBytesPerSample_36c5e897e052d205: function(arg0) {
                const ret = arg0.maxColorAttachmentBytesPerSample;
                return ret;
            },
            __wbg_maxColorAttachments_ff23b26e06544226: function(arg0) {
                const ret = arg0.maxColorAttachments;
                return ret;
            },
            __wbg_maxComputeInvocationsPerWorkgroup_18eefb5aa0d4729c: function(arg0) {
                const ret = arg0.maxComputeInvocationsPerWorkgroup;
                return ret;
            },
            __wbg_maxComputeWorkgroupSizeX_1d2702ced49c81ee: function(arg0) {
                const ret = arg0.maxComputeWorkgroupSizeX;
                return ret;
            },
            __wbg_maxComputeWorkgroupSizeY_e69c4a7a3dcf643b: function(arg0) {
                const ret = arg0.maxComputeWorkgroupSizeY;
                return ret;
            },
            __wbg_maxComputeWorkgroupSizeZ_c64537dd6d429659: function(arg0) {
                const ret = arg0.maxComputeWorkgroupSizeZ;
                return ret;
            },
            __wbg_maxComputeWorkgroupStorageSize_a64e2260457552c3: function(arg0) {
                const ret = arg0.maxComputeWorkgroupStorageSize;
                return ret;
            },
            __wbg_maxComputeWorkgroupsPerDimension_cd44fb38897441be: function(arg0) {
                const ret = arg0.maxComputeWorkgroupsPerDimension;
                return ret;
            },
            __wbg_maxDynamicStorageBuffersPerPipelineLayout_0f7a4ebc038d1bd5: function(arg0) {
                const ret = arg0.maxDynamicStorageBuffersPerPipelineLayout;
                return ret;
            },
            __wbg_maxDynamicUniformBuffersPerPipelineLayout_e206396c89eae2bc: function(arg0) {
                const ret = arg0.maxDynamicUniformBuffersPerPipelineLayout;
                return ret;
            },
            __wbg_maxInterStageShaderVariables_acb3b503d423a119: function(arg0) {
                const ret = arg0.maxInterStageShaderVariables;
                return ret;
            },
            __wbg_maxSampledTexturesPerShaderStage_9cad5010c7e6b12c: function(arg0) {
                const ret = arg0.maxSampledTexturesPerShaderStage;
                return ret;
            },
            __wbg_maxSamplersPerShaderStage_d374babc6b0bec10: function(arg0) {
                const ret = arg0.maxSamplersPerShaderStage;
                return ret;
            },
            __wbg_maxStorageBufferBindingSize_de9dac1adf65a8d9: function(arg0) {
                const ret = arg0.maxStorageBufferBindingSize;
                return ret;
            },
            __wbg_maxStorageBuffersInFragmentStage_d6eb21492a980305: function(arg0) {
                const ret = arg0.maxStorageBuffersInFragmentStage;
                return ret;
            },
            __wbg_maxStorageBuffersInVertexStage_64158125beb817cb: function(arg0) {
                const ret = arg0.maxStorageBuffersInVertexStage;
                return ret;
            },
            __wbg_maxStorageBuffersPerShaderStage_d6666b36d8a58c4c: function(arg0) {
                const ret = arg0.maxStorageBuffersPerShaderStage;
                return ret;
            },
            __wbg_maxStorageTexturesInFragmentStage_41166a530778c580: function(arg0) {
                const ret = arg0.maxStorageTexturesInFragmentStage;
                return ret;
            },
            __wbg_maxStorageTexturesInVertexStage_c4756948aa1dbdd0: function(arg0) {
                const ret = arg0.maxStorageTexturesInVertexStage;
                return ret;
            },
            __wbg_maxStorageTexturesPerShaderStage_e680d021dd03ac70: function(arg0) {
                const ret = arg0.maxStorageTexturesPerShaderStage;
                return ret;
            },
            __wbg_maxTextureArrayLayers_58e9d2886a4b0add: function(arg0) {
                const ret = arg0.maxTextureArrayLayers;
                return ret;
            },
            __wbg_maxTextureDimension1D_5a1e99864203f07b: function(arg0) {
                const ret = arg0.maxTextureDimension1D;
                return ret;
            },
            __wbg_maxTextureDimension2D_aa34e0d100f5a7f2: function(arg0) {
                const ret = arg0.maxTextureDimension2D;
                return ret;
            },
            __wbg_maxTextureDimension3D_6aaea51c6d7a9419: function(arg0) {
                const ret = arg0.maxTextureDimension3D;
                return ret;
            },
            __wbg_maxUniformBufferBindingSize_37848d298b8c6776: function(arg0) {
                const ret = arg0.maxUniformBufferBindingSize;
                return ret;
            },
            __wbg_maxUniformBuffersPerShaderStage_492a0b7cb16b7933: function(arg0) {
                const ret = arg0.maxUniformBuffersPerShaderStage;
                return ret;
            },
            __wbg_maxVertexAttributes_0c72c6ed8119a209: function(arg0) {
                const ret = arg0.maxVertexAttributes;
                return ret;
            },
            __wbg_maxVertexBufferArrayStride_4aafc891cbb65b62: function(arg0) {
                const ret = arg0.maxVertexBufferArrayStride;
                return ret;
            },
            __wbg_maxVertexBuffers_38953892261a41bf: function(arg0) {
                const ret = arg0.maxVertexBuffers;
                return ret;
            },
            __wbg_message_26a5ff4efdfa13dc: function(arg0) {
                const ret = arg0.message;
                return ret;
            },
            __wbg_message_a8668d126dd58979: function(arg0, arg1) {
                const ret = arg1.message;
                const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
                const len1 = WASM_VECTOR_LEN;
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
            },
            __wbg_message_c0de4bc706e9ac67: function(arg0, arg1) {
                const ret = arg1.message;
                const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
                const len1 = WASM_VECTOR_LEN;
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
            },
            __wbg_minStorageBufferOffsetAlignment_6a3c39f4ad7f4951: function(arg0) {
                const ret = arg0.minStorageBufferOffsetAlignment;
                return ret;
            },
            __wbg_minUniformBufferOffsetAlignment_69446cf939c0dbd6: function(arg0) {
                const ret = arg0.minUniformBufferOffsetAlignment;
                return ret;
            },
            __wbg_name_ebe96167709acb52: function(arg0) {
                const ret = arg0.name;
                return ret;
            },
            __wbg_navigator_8344ec4e58f202aa: function(arg0) {
                const ret = arg0.navigator;
                return ret;
            },
            __wbg_navigator_fce6f39cc7547785: function(arg0) {
                const ret = arg0.navigator;
                return ret;
            },
            __wbg_new_056fb3621a5c3b1f: function() { return handleError(function (arg0, arg1) {
                const ret = new OffscreenCanvas(arg0 >>> 0, arg1 >>> 0);
                return ret;
            }, arguments); },
            __wbg_new_5171a2fe04949f0c: function(arg0) {
                const ret = new Uint8Array(arg0);
                return ret;
            },
            __wbg_new_5c129466051b228f: function() {
                const ret = new Object();
                return ret;
            },
            __wbg_new_66f64a9593eec818: function() {
                const ret = new Map();
                return ret;
            },
            __wbg_new_bb74001155cb8ca8: function() {
                const ret = new Error();
                return ret;
            },
            __wbg_new_typed_5626f04d075a71c3: function(arg0, arg1) {
                try {
                    var state0 = {a: arg0, b: arg1};
                    var cb0 = (arg0, arg1) => {
                        const a = state0.a;
                        state0.a = 0;
                        try {
                            return wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___js_sys_fa35f5bed128741___Function_fn_wasm_bindgen_90376bc165c8b1fe___JsValue_____wasm_bindgen_90376bc165c8b1fe___sys__Undefined___js_sys_fa35f5bed128741___Function_fn_wasm_bindgen_90376bc165c8b1fe___JsValue_____wasm_bindgen_90376bc165c8b1fe___sys__Undefined_______true_(a, state0.b, arg0, arg1);
                        } finally {
                            state0.a = a;
                        }
                    };
                    const ret = new Promise(cb0);
                    return ret;
                } finally {
                    state0.a = 0;
                }
            },
            __wbg_new_typed_d33b96982d25f16e: function() {
                const ret = new Object();
                return ret;
            },
            __wbg_new_with_byte_offset_and_length_9b4db171a26606f7: function(arg0, arg1, arg2) {
                const ret = new Uint8Array(arg0, arg1 >>> 0, arg2 >>> 0);
                return ret;
            },
            __wbg_next_36e14f37bad54402: function() { return handleError(function (arg0) {
                const ret = arg0.next();
                return ret;
            }, arguments); },
            __wbg_now_b538cb1c1c5d075c: function(arg0) {
                const ret = arg0.now();
                return ret;
            },
            __wbg_onSubmittedWorkDone_c3071df8f9e882bb: function(arg0) {
                const ret = arg0.onSubmittedWorkDone();
                return ret;
            },
            __wbg_performance_d650758611728135: function(arg0) {
                const ret = arg0.performance;
                return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
            },
            __wbg_prototypesetcall_b166d12b7c89fd45: function(arg0, arg1, arg2) {
                Uint8Array.prototype.set.call(getArrayU8FromWasm0(arg0, arg1), arg2);
            },
            __wbg_querySelectorAll_10888619eab3ae84: function() { return handleError(function (arg0, arg1, arg2) {
                const ret = arg0.querySelectorAll(getStringFromWasm0(arg1, arg2));
                return ret;
            }, arguments); },
            __wbg_queueMicrotask_9e73c5a742105aee: function(arg0) {
                const ret = arg0.queueMicrotask;
                return ret;
            },
            __wbg_queueMicrotask_b2213c44829576f6: function(arg0) {
                queueMicrotask(arg0);
            },
            __wbg_queue_2fe18f51dae24ad8: function(arg0) {
                const ret = arg0.queue;
                return ret;
            },
            __wbg_reason_cc5e28e69f3661f5: function(arg0) {
                const ret = arg0.reason;
                return (__wbindgen_enum_GpuDeviceLostReason.indexOf(ret) + 1 || 3) - 1;
            },
            __wbg_reject_8a6afad64423db5b: function(arg0) {
                const ret = Promise.reject(arg0);
                return ret;
            },
            __wbg_removeEventListener_a23f07eefb5ed649: function() { return handleError(function (arg0, arg1, arg2, arg3) {
                arg0.removeEventListener(getStringFromWasm0(arg1, arg2), arg3);
            }, arguments); },
            __wbg_requestAdapter_585159593620fb46: function(arg0, arg1) {
                const ret = arg0.requestAdapter(arg1);
                return ret;
            },
            __wbg_requestDevice_e45d8656c8ce010d: function(arg0, arg1) {
                const ret = arg0.requestDevice(arg1);
                return ret;
            },
            __wbg_resolveQuerySet_f0f91a6bac3fd416: function(arg0, arg1, arg2, arg3, arg4, arg5) {
                arg0.resolveQuerySet(arg1, arg2 >>> 0, arg3 >>> 0, arg4, arg5 >>> 0);
            },
            __wbg_resolve_d51a0e2292cabc19: function(arg0) {
                const ret = Promise.resolve(arg0);
                return ret;
            },
            __wbg_setBindGroup_1c631d224e86f4ff: function(arg0, arg1, arg2) {
                arg0.setBindGroup(arg1 >>> 0, arg2);
            },
            __wbg_setBindGroup_88b7fb085437fb4e: function(arg0, arg1, arg2) {
                arg0.setBindGroup(arg1 >>> 0, arg2);
            },
            __wbg_setBindGroup_a49c15c4441b469a: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
                arg0.setBindGroup(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
            }, arguments); },
            __wbg_setBindGroup_cf21e26b898ea560: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
                arg0.setBindGroup(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
            }, arguments); },
            __wbg_setIndexBuffer_ca6593b4735d4af1: function(arg0, arg1, arg2, arg3, arg4) {
                arg0.setIndexBuffer(arg1, __wbindgen_enum_GpuIndexFormat[arg2], arg3, arg4);
            },
            __wbg_setPipeline_03892baf5dd74a5d: function(arg0, arg1) {
                arg0.setPipeline(arg1);
            },
            __wbg_setPipeline_6d973f4b18cd7b1d: function(arg0, arg1) {
                arg0.setPipeline(arg1);
            },
            __wbg_setVertexBuffer_6986cd9a499052ce: function(arg0, arg1, arg2, arg3, arg4) {
                arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3, arg4);
            },
            __wbg_setVertexBuffer_cde9ec4cabcf11bd: function(arg0, arg1, arg2, arg3) {
                arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3);
            },
            __wbg_setViewport_b941d8687b244678: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
                arg0.setViewport(arg1, arg2, arg3, arg4, arg5, arg6);
            },
            __wbg_set_5012e78bd1a6c33b: function() { return handleError(function (arg0, arg1, arg2) {
                const ret = Reflect.set(arg0, arg1, arg2);
                return ret;
            }, arguments); },
            __wbg_set_a_c10584fce6626ad0: function(arg0, arg1) {
                arg0.a = arg1;
            },
            __wbg_set_access_765ccaa76b436f54: function(arg0, arg1) {
                arg0.access = __wbindgen_enum_GpuStorageTextureAccess[arg1];
            },
            __wbg_set_address_mode_u_9d4a6b7fb12d52c7: function(arg0, arg1) {
                arg0.addressModeU = __wbindgen_enum_GpuAddressMode[arg1];
            },
            __wbg_set_address_mode_v_c4df7f3bcc066f7e: function(arg0, arg1) {
                arg0.addressModeV = __wbindgen_enum_GpuAddressMode[arg1];
            },
            __wbg_set_address_mode_w_99ce5a7913ce52d9: function(arg0, arg1) {
                arg0.addressModeW = __wbindgen_enum_GpuAddressMode[arg1];
            },
            __wbg_set_alpha_9c6632a72ce86d83: function(arg0, arg1) {
                arg0.alpha = arg1;
            },
            __wbg_set_alpha_mode_4646987756aa5ff8: function(arg0, arg1) {
                arg0.alphaMode = __wbindgen_enum_GpuCanvasAlphaMode[arg1];
            },
            __wbg_set_alpha_to_coverage_enabled_4bcb9e56effd3121: function(arg0, arg1) {
                arg0.alphaToCoverageEnabled = arg1 !== 0;
            },
            __wbg_set_array_layer_count_d5f69c3e84dbebab: function(arg0, arg1) {
                arg0.arrayLayerCount = arg1 >>> 0;
            },
            __wbg_set_array_stride_f64_8d8f69d2fab3e457: function(arg0, arg1) {
                arg0.arrayStride = arg1;
            },
            __wbg_set_aspect_537204792f1b8363: function(arg0, arg1) {
                arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
            },
            __wbg_set_aspect_a0d2ec02ac36ad91: function(arg0, arg1) {
                arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
            },
            __wbg_set_aspect_cc2c0aaff9e71e54: function(arg0, arg1) {
                arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
            },
            __wbg_set_attributes_2a97cc1ef0b33ffc: function(arg0, arg1, arg2) {
                arg0.attributes = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_b_a82811c292445be8: function(arg0, arg1) {
                arg0.b = arg1;
            },
            __wbg_set_base_array_layer_e4ff992dae3d0af4: function(arg0, arg1) {
                arg0.baseArrayLayer = arg1 >>> 0;
            },
            __wbg_set_base_mip_level_38d21b3f72b1110b: function(arg0, arg1) {
                arg0.baseMipLevel = arg1 >>> 0;
            },
            __wbg_set_beginning_of_pass_write_index_5760dd556c807a29: function(arg0, arg1) {
                arg0.beginningOfPassWriteIndex = arg1 >>> 0;
            },
            __wbg_set_beginning_of_pass_write_index_edbd356340a505b2: function(arg0, arg1) {
                arg0.beginningOfPassWriteIndex = arg1 >>> 0;
            },
            __wbg_set_bind_group_layouts_5329f6a47819b2e9: function(arg0, arg1, arg2) {
                arg0.bindGroupLayouts = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_binding_2a0bed71de1fe704: function(arg0, arg1) {
                arg0.binding = arg1 >>> 0;
            },
            __wbg_set_binding_3d9d4b7a26fe2e2e: function(arg0, arg1) {
                arg0.binding = arg1 >>> 0;
            },
            __wbg_set_blend_c5091558527de73c: function(arg0, arg1) {
                arg0.blend = arg1;
            },
            __wbg_set_buffer_49291c4c965118d4: function(arg0, arg1) {
                arg0.buffer = arg1;
            },
            __wbg_set_buffer_e86e1d2625f898de: function(arg0, arg1) {
                arg0.buffer = arg1;
            },
            __wbg_set_buffer_f3cfae17d1ada91e: function(arg0, arg1) {
                arg0.buffer = arg1;
            },
            __wbg_set_buffers_c84a904e0bd1b2cd: function(arg0, arg1, arg2) {
                arg0.buffers = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_bytes_per_row_0cbf6907d85f9345: function(arg0, arg1) {
                arg0.bytesPerRow = arg1 >>> 0;
            },
            __wbg_set_bytes_per_row_c107816902d500cd: function(arg0, arg1) {
                arg0.bytesPerRow = arg1 >>> 0;
            },
            __wbg_set_clear_value_gpu_color_dict_6d8d4f520f17daaf: function(arg0, arg1) {
                arg0.clearValue = arg1;
            },
            __wbg_set_code_b90c14daa54c8978: function(arg0, arg1, arg2) {
                arg0.code = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_color_6a9a7410beffe72a: function(arg0, arg1) {
                arg0.color = arg1;
            },
            __wbg_set_color_attachments_04ae6872abb7067a: function(arg0, arg1, arg2) {
                arg0.colorAttachments = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_compare_0212c3277af6a7ce: function(arg0, arg1) {
                arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
            },
            __wbg_set_compare_b3ab6e1379b9c302: function(arg0, arg1) {
                arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
            },
            __wbg_set_compute_5aafda558b85703e: function(arg0, arg1) {
                arg0.compute = arg1;
            },
            __wbg_set_count_99df4fb7fab8a7e1: function(arg0, arg1) {
                arg0.count = arg1 >>> 0;
            },
            __wbg_set_count_ebd4c7761c525574: function(arg0, arg1) {
                arg0.count = arg1 >>> 0;
            },
            __wbg_set_cull_mode_e5c61bf18a070412: function(arg0, arg1) {
                arg0.cullMode = __wbindgen_enum_GpuCullMode[arg1];
            },
            __wbg_set_default_queue_36841423ab02cc9c: function(arg0, arg1) {
                arg0.defaultQueue = arg1;
            },
            __wbg_set_depth_bias_8cc1a4153fa45e08: function(arg0, arg1) {
                arg0.depthBias = arg1;
            },
            __wbg_set_depth_bias_clamp_adff2fd4226c3fb0: function(arg0, arg1) {
                arg0.depthBiasClamp = arg1;
            },
            __wbg_set_depth_bias_slope_scale_eb5780a9cdfa55c3: function(arg0, arg1) {
                arg0.depthBiasSlopeScale = arg1;
            },
            __wbg_set_depth_clear_value_5ddc7445f95b1e8c: function(arg0, arg1) {
                arg0.depthClearValue = arg1;
            },
            __wbg_set_depth_compare_7e3a3aeacdfc7d7a: function(arg0, arg1) {
                arg0.depthCompare = __wbindgen_enum_GpuCompareFunction[arg1];
            },
            __wbg_set_depth_fail_op_0f75cea1fbd4de95: function(arg0, arg1) {
                arg0.depthFailOp = __wbindgen_enum_GpuStencilOperation[arg1];
            },
            __wbg_set_depth_load_op_cd9399b2a1aeb27f: function(arg0, arg1) {
                arg0.depthLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
            },
            __wbg_set_depth_or_array_layers_11191d450172560c: function(arg0, arg1) {
                arg0.depthOrArrayLayers = arg1 >>> 0;
            },
            __wbg_set_depth_read_only_8e101643b4dc6800: function(arg0, arg1) {
                arg0.depthReadOnly = arg1 !== 0;
            },
            __wbg_set_depth_slice_2b16593e80eed989: function(arg0, arg1) {
                arg0.depthSlice = arg1 >>> 0;
            },
            __wbg_set_depth_stencil_729bfbca84f81e1d: function(arg0, arg1) {
                arg0.depthStencil = arg1;
            },
            __wbg_set_depth_stencil_attachment_b5435d602eae5c49: function(arg0, arg1) {
                arg0.depthStencilAttachment = arg1;
            },
            __wbg_set_depth_store_op_4b18cf06aca55f0d: function(arg0, arg1) {
                arg0.depthStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
            },
            __wbg_set_depth_write_enabled_7f0e4a32c951cb7c: function(arg0, arg1) {
                arg0.depthWriteEnabled = arg1 !== 0;
            },
            __wbg_set_device_e1989a9753656b32: function(arg0, arg1) {
                arg0.device = arg1;
            },
            __wbg_set_dimension_315cda9b2b3e0cb5: function(arg0, arg1) {
                arg0.dimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
            },
            __wbg_set_dimension_b2b546bc12deb9d8: function(arg0, arg1) {
                arg0.dimension = __wbindgen_enum_GpuTextureDimension[arg1];
            },
            __wbg_set_dst_factor_342de52a23947801: function(arg0, arg1) {
                arg0.dstFactor = __wbindgen_enum_GpuBlendFactor[arg1];
            },
            __wbg_set_e01844eccec3d83f: function(arg0, arg1, arg2) {
                arg0.set(arg1, arg2 >>> 0);
            },
            __wbg_set_end_of_pass_write_index_0dd598186753cc51: function(arg0, arg1) {
                arg0.endOfPassWriteIndex = arg1 >>> 0;
            },
            __wbg_set_end_of_pass_write_index_38547bb3bf00561d: function(arg0, arg1) {
                arg0.endOfPassWriteIndex = arg1 >>> 0;
            },
            __wbg_set_entries_83553e0d824e7225: function(arg0, arg1, arg2) {
                arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_entries_a81c802d23f96bf0: function(arg0, arg1, arg2) {
                arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_entry_point_2b818b2b46a795a3: function(arg0, arg1, arg2) {
                arg0.entryPoint = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_entry_point_5ae0e66efbe4160a: function(arg0, arg1, arg2) {
                arg0.entryPoint = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_entry_point_f6c84d10001d439f: function(arg0, arg1, arg2) {
                arg0.entryPoint = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_external_texture_13401fa1bd40c47a: function(arg0, arg1) {
                arg0.externalTexture = arg1;
            },
            __wbg_set_fail_op_6c342d0f685f7b1e: function(arg0, arg1) {
                arg0.failOp = __wbindgen_enum_GpuStencilOperation[arg1];
            },
            __wbg_set_flip_y_8b65d9376250483a: function(arg0, arg1) {
                arg0.flipY = arg1 !== 0;
            },
            __wbg_set_format_0e9595f136034b67: function(arg0, arg1) {
                arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
            },
            __wbg_set_format_1bcb69a0005dc591: function(arg0, arg1) {
                arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
            },
            __wbg_set_format_529223e60c23e379: function(arg0, arg1) {
                arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
            },
            __wbg_set_format_595df81b8b690c02: function(arg0, arg1) {
                arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
            },
            __wbg_set_format_866d67f28c039002: function(arg0, arg1) {
                arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
            },
            __wbg_set_format_a5701fc343b21d86: function(arg0, arg1) {
                arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
            },
            __wbg_set_format_ebf9d567b8d4afc2: function(arg0, arg1) {
                arg0.format = __wbindgen_enum_GpuVertexFormat[arg1];
            },
            __wbg_set_fragment_fd5c7bab9a6111cf: function(arg0, arg1) {
                arg0.fragment = arg1;
            },
            __wbg_set_front_face_138688a8c1b3cfde: function(arg0, arg1) {
                arg0.frontFace = __wbindgen_enum_GpuFrontFace[arg1];
            },
            __wbg_set_g_3cd552413d0102bd: function(arg0, arg1) {
                arg0.g = arg1;
            },
            __wbg_set_has_dynamic_offset_164fb4a2b4721362: function(arg0, arg1) {
                arg0.hasDynamicOffset = arg1 !== 0;
            },
            __wbg_set_height_1d97713cc4184a81: function(arg0, arg1) {
                arg0.height = arg1 >>> 0;
            },
            __wbg_set_height_3ca3c1399affb821: function(arg0, arg1) {
                arg0.height = arg1 >>> 0;
            },
            __wbg_set_height_8c1b97b58cc0c2ef: function(arg0, arg1) {
                arg0.height = arg1 >>> 0;
            },
            __wbg_set_label_1e222b35c5da959d: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_28b02734f1f03ead: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_3128cf7873e92d5b: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_31c19a3edc4c1ffc: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_496e885ab069e462: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_510a72e0966ccd97: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_526028252d40d174: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_57f38231237c863c: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_5b17d3ac9a5e25bc: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_5ccf8db37baa30a5: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_62dea017efeb3cd5: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_7f5e4047ed2f8586: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_8b7500efde338eae: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_a9374e13d2b4b935: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_aa73a21a4115eae3: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_bf0ea6dd771be417: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_label_bf51a1d84477ec41: function(arg0, arg1, arg2) {
                arg0.label = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_layout_a74188e1dbdc0fe9: function(arg0, arg1) {
                arg0.layout = arg1;
            },
            __wbg_set_layout_b6354d9656935a96: function(arg0, arg1) {
                arg0.layout = arg1;
            },
            __wbg_set_layout_d8388bf40a3a730e: function(arg0, arg1) {
                arg0.layout = arg1;
            },
            __wbg_set_layout_gpu_auto_layout_mode_7875511e8e2273e6: function(arg0, arg1) {
                arg0.layout = __wbindgen_enum_GpuAutoLayoutMode[arg1];
            },
            __wbg_set_layout_gpu_auto_layout_mode_e47bd2855a716f51: function(arg0, arg1) {
                arg0.layout = __wbindgen_enum_GpuAutoLayoutMode[arg1];
            },
            __wbg_set_load_op_1ecb0b9b70a47c27: function(arg0, arg1) {
                arg0.loadOp = __wbindgen_enum_GpuLoadOp[arg1];
            },
            __wbg_set_lod_max_clamp_a9fc529c572a529b: function(arg0, arg1) {
                arg0.lodMaxClamp = arg1;
            },
            __wbg_set_lod_min_clamp_73afd2563305d99e: function(arg0, arg1) {
                arg0.lodMinClamp = arg1;
            },
            __wbg_set_mag_filter_6ff069574e3892b0: function(arg0, arg1) {
                arg0.magFilter = __wbindgen_enum_GpuFilterMode[arg1];
            },
            __wbg_set_mapped_at_creation_0616361b10981ac1: function(arg0, arg1) {
                arg0.mappedAtCreation = arg1 !== 0;
            },
            __wbg_set_mask_d62af41b26ab9327: function(arg0, arg1) {
                arg0.mask = arg1 >>> 0;
            },
            __wbg_set_max_anisotropy_6a86b14f3eb2a719: function(arg0, arg1) {
                arg0.maxAnisotropy = arg1;
            },
            __wbg_set_min_binding_size_f64_d8b4e8185b1ce74d: function(arg0, arg1) {
                arg0.minBindingSize = arg1;
            },
            __wbg_set_min_filter_d96dbb8a914e7388: function(arg0, arg1) {
                arg0.minFilter = __wbindgen_enum_GpuFilterMode[arg1];
            },
            __wbg_set_mip_level_count_fe07e6f279d6da19: function(arg0, arg1) {
                arg0.mipLevelCount = arg1 >>> 0;
            },
            __wbg_set_mip_level_count_fef47599c44e4c82: function(arg0, arg1) {
                arg0.mipLevelCount = arg1 >>> 0;
            },
            __wbg_set_mip_level_db088ef5b22ed2c3: function(arg0, arg1) {
                arg0.mipLevel = arg1 >>> 0;
            },
            __wbg_set_mip_level_f81a7b607dfbcabd: function(arg0, arg1) {
                arg0.mipLevel = arg1 >>> 0;
            },
            __wbg_set_mipmap_filter_f96145b9e64d5e29: function(arg0, arg1) {
                arg0.mipmapFilter = __wbindgen_enum_GpuMipmapFilterMode[arg1];
            },
            __wbg_set_mode_425a90c9485509d3: function(arg0, arg1) {
                arg0.mode = __wbindgen_enum_GpuCanvasToneMappingMode[arg1];
            },
            __wbg_set_module_8941a7db834daaf3: function(arg0, arg1) {
                arg0.module = arg1;
            },
            __wbg_set_module_8f8c2144065dccb9: function(arg0, arg1) {
                arg0.module = arg1;
            },
            __wbg_set_module_f147ed4a69e3be88: function(arg0, arg1) {
                arg0.module = arg1;
            },
            __wbg_set_multisample_139ca36fe0605f42: function(arg0, arg1) {
                arg0.multisample = arg1;
            },
            __wbg_set_multisampled_d6ed016fc0043a05: function(arg0, arg1) {
                arg0.multisampled = arg1 !== 0;
            },
            __wbg_set_offset_f64_0a6e44a63de4bac0: function(arg0, arg1) {
                arg0.offset = arg1;
            },
            __wbg_set_offset_f64_5cd06bf157c77e30: function(arg0, arg1) {
                arg0.offset = arg1;
            },
            __wbg_set_offset_f64_bc71ee6fddd1fb17: function(arg0, arg1) {
                arg0.offset = arg1;
            },
            __wbg_set_offset_f64_d8651db8fd8ed00b: function(arg0, arg1) {
                arg0.offset = arg1;
            },
            __wbg_set_operation_db4a536bc52f6dae: function(arg0, arg1) {
                arg0.operation = __wbindgen_enum_GpuBlendOperation[arg1];
            },
            __wbg_set_origin_gpu_origin_2d_dict_63f7f56381c4b561: function(arg0, arg1) {
                arg0.origin = arg1;
            },
            __wbg_set_origin_gpu_origin_3d_dict_097019584e936064: function(arg0, arg1) {
                arg0.origin = arg1;
            },
            __wbg_set_origin_gpu_origin_3d_dict_414e7c070890d61b: function(arg0, arg1) {
                arg0.origin = arg1;
            },
            __wbg_set_pass_op_b17feb07de60d284: function(arg0, arg1) {
                arg0.passOp = __wbindgen_enum_GpuStencilOperation[arg1];
            },
            __wbg_set_power_preference_5c924792c0b7d1a5: function(arg0, arg1) {
                arg0.powerPreference = __wbindgen_enum_GpuPowerPreference[arg1];
            },
            __wbg_set_premultiplied_alpha_1ec726434ebf6618: function(arg0, arg1) {
                arg0.premultipliedAlpha = arg1 !== 0;
            },
            __wbg_set_primitive_a63d47cd359ade98: function(arg0, arg1) {
                arg0.primitive = arg1;
            },
            __wbg_set_query_set_492cb67282ac7efd: function(arg0, arg1) {
                arg0.querySet = arg1;
            },
            __wbg_set_query_set_ecc6d618eba8d470: function(arg0, arg1) {
                arg0.querySet = arg1;
            },
            __wbg_set_r_60e468c45c11fe98: function(arg0, arg1) {
                arg0.r = arg1;
            },
            __wbg_set_required_features_c44faf98b88d8c08: function(arg0, arg1, arg2) {
                arg0.requiredFeatures = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_required_limits_e2c075dba989e66d: function(arg0, arg1) {
                arg0.requiredLimits = arg1;
            },
            __wbg_set_resolve_target_gpu_texture_view_8a94cc2f0fa03806: function(arg0, arg1) {
                arg0.resolveTarget = arg1;
            },
            __wbg_set_resource_e4f3d29c3864a285: function(arg0, arg1) {
                arg0.resource = arg1;
            },
            __wbg_set_resource_gpu_buffer_binding_f2479c87d3e760af: function(arg0, arg1) {
                arg0.resource = arg1;
            },
            __wbg_set_resource_gpu_external_texture_e8df66e0fcb42bd6: function(arg0, arg1) {
                arg0.resource = arg1;
            },
            __wbg_set_resource_gpu_texture_view_8bb84664b75cd0f5: function(arg0, arg1) {
                arg0.resource = arg1;
            },
            __wbg_set_rows_per_image_b6217b6cb2ec075d: function(arg0, arg1) {
                arg0.rowsPerImage = arg1 >>> 0;
            },
            __wbg_set_rows_per_image_cd70873e76774ece: function(arg0, arg1) {
                arg0.rowsPerImage = arg1 >>> 0;
            },
            __wbg_set_sample_count_f7cddcd3728eda9d: function(arg0, arg1) {
                arg0.sampleCount = arg1 >>> 0;
            },
            __wbg_set_sample_type_211f00b57d41bf06: function(arg0, arg1) {
                arg0.sampleType = __wbindgen_enum_GpuTextureSampleType[arg1];
            },
            __wbg_set_sampler_23763dc73f0bab3d: function(arg0, arg1) {
                arg0.sampler = arg1;
            },
            __wbg_set_shader_location_4fa3247172ad948b: function(arg0, arg1) {
                arg0.shaderLocation = arg1 >>> 0;
            },
            __wbg_set_size_f64_022e714b45b83beb: function(arg0, arg1) {
                arg0.size = arg1;
            },
            __wbg_set_size_f64_9f13972c2ee3222a: function(arg0, arg1) {
                arg0.size = arg1;
            },
            __wbg_set_size_gpu_extent_3d_dict_d5012481f53e341b: function(arg0, arg1) {
                arg0.size = arg1;
            },
            __wbg_set_source_e5fc3a33e6f48818: function(arg0, arg1) {
                arg0.source = arg1;
            },
            __wbg_set_source_html_canvas_element_30c90114fae14792: function(arg0, arg1) {
                arg0.source = arg1;
            },
            __wbg_set_source_html_image_element_8762638848209955: function(arg0, arg1) {
                arg0.source = arg1;
            },
            __wbg_set_source_html_video_element_02538162de62bc38: function(arg0, arg1) {
                arg0.source = arg1;
            },
            __wbg_set_source_image_data_21d1342473aaf35c: function(arg0, arg1) {
                arg0.source = arg1;
            },
            __wbg_set_source_offscreen_canvas_decda434111d4f94: function(arg0, arg1) {
                arg0.source = arg1;
            },
            __wbg_set_source_video_frame_60b38a4956b9024e: function(arg0, arg1) {
                arg0.source = arg1;
            },
            __wbg_set_src_factor_8d9aaf6b8f9272ee: function(arg0, arg1) {
                arg0.srcFactor = __wbindgen_enum_GpuBlendFactor[arg1];
            },
            __wbg_set_stencil_back_8326bd82f1da7921: function(arg0, arg1) {
                arg0.stencilBack = arg1;
            },
            __wbg_set_stencil_clear_value_46dba0a9445d0b04: function(arg0, arg1) {
                arg0.stencilClearValue = arg1 >>> 0;
            },
            __wbg_set_stencil_front_575bafa45e8771d7: function(arg0, arg1) {
                arg0.stencilFront = arg1;
            },
            __wbg_set_stencil_load_op_79497f0241045cfd: function(arg0, arg1) {
                arg0.stencilLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
            },
            __wbg_set_stencil_read_mask_87d971c444123137: function(arg0, arg1) {
                arg0.stencilReadMask = arg1 >>> 0;
            },
            __wbg_set_stencil_read_only_fa00b471cdfbdf2c: function(arg0, arg1) {
                arg0.stencilReadOnly = arg1 !== 0;
            },
            __wbg_set_stencil_store_op_6c546a97e2c32943: function(arg0, arg1) {
                arg0.stencilStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
            },
            __wbg_set_stencil_write_mask_47e59137a091b37c: function(arg0, arg1) {
                arg0.stencilWriteMask = arg1 >>> 0;
            },
            __wbg_set_step_mode_4282ed7515adb6ee: function(arg0, arg1) {
                arg0.stepMode = __wbindgen_enum_GpuVertexStepMode[arg1];
            },
            __wbg_set_storage_texture_9c4a1180856c82b6: function(arg0, arg1) {
                arg0.storageTexture = arg1;
            },
            __wbg_set_store_op_1fe727a8c941ca31: function(arg0, arg1) {
                arg0.storeOp = __wbindgen_enum_GpuStoreOp[arg1];
            },
            __wbg_set_strip_index_format_50f7945f2327bb2d: function(arg0, arg1) {
                arg0.stripIndexFormat = __wbindgen_enum_GpuIndexFormat[arg1];
            },
            __wbg_set_swizzle_8e43a403799f06f9: function(arg0, arg1, arg2) {
                arg0.swizzle = getStringFromWasm0(arg1, arg2);
            },
            __wbg_set_targets_cf244a380cf7fdbb: function(arg0, arg1, arg2) {
                arg0.targets = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_texture_996d791f1f9a8b68: function(arg0, arg1) {
                arg0.texture = arg1;
            },
            __wbg_set_texture_cb63e74fbc1881b2: function(arg0, arg1) {
                arg0.texture = arg1;
            },
            __wbg_set_texture_d0d27a9dd77cabee: function(arg0, arg1) {
                arg0.texture = arg1;
            },
            __wbg_set_timestamp_writes_0e7636ef4635ad55: function(arg0, arg1) {
                arg0.timestampWrites = arg1;
            },
            __wbg_set_timestamp_writes_8e405402c9aa6a30: function(arg0, arg1) {
                arg0.timestampWrites = arg1;
            },
            __wbg_set_tone_mapping_49e57d30c4e2b9d8: function(arg0, arg1) {
                arg0.toneMapping = arg1;
            },
            __wbg_set_topology_d0d6b2cf48db34a3: function(arg0, arg1) {
                arg0.topology = __wbindgen_enum_GpuPrimitiveTopology[arg1];
            },
            __wbg_set_type_1354c2198d440bad: function(arg0, arg1) {
                arg0.type = __wbindgen_enum_GpuQueryType[arg1];
            },
            __wbg_set_type_31e20f0b61e50f2e: function(arg0, arg1) {
                arg0.type = __wbindgen_enum_GpuSamplerBindingType[arg1];
            },
            __wbg_set_type_8dbdcbfa0280e69f: function(arg0, arg1) {
                arg0.type = __wbindgen_enum_GpuBufferBindingType[arg1];
            },
            __wbg_set_unclipped_depth_6767e627784c6031: function(arg0, arg1) {
                arg0.unclippedDepth = arg1 !== 0;
            },
            __wbg_set_usage_7b0866ec354636cd: function(arg0, arg1) {
                arg0.usage = arg1 >>> 0;
            },
            __wbg_set_usage_b2285d12a5563fad: function(arg0, arg1) {
                arg0.usage = arg1 >>> 0;
            },
            __wbg_set_usage_c8b7e3dd0386c7f2: function(arg0, arg1) {
                arg0.usage = arg1 >>> 0;
            },
            __wbg_set_usage_ca7d785db4180589: function(arg0, arg1) {
                arg0.usage = arg1 >>> 0;
            },
            __wbg_set_vertex_a6a70b2046ef0ae3: function(arg0, arg1) {
                arg0.vertex = arg1;
            },
            __wbg_set_view_dimension_5ea01bec4c723843: function(arg0, arg1) {
                arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
            },
            __wbg_set_view_dimension_9f23d7f33f12b18f: function(arg0, arg1) {
                arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
            },
            __wbg_set_view_formats_55eb8a43bfe505a8: function(arg0, arg1, arg2) {
                arg0.viewFormats = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_view_formats_77b2cc2d6f82e949: function(arg0, arg1, arg2) {
                arg0.viewFormats = getArrayJsValueViewFromWasm0(arg1, arg2);
            },
            __wbg_set_view_gpu_texture_view_2d1c9764e64335da: function(arg0, arg1) {
                arg0.view = arg1;
            },
            __wbg_set_view_gpu_texture_view_5b749199acf98274: function(arg0, arg1) {
                arg0.view = arg1;
            },
            __wbg_set_visibility_d8ea3574e0e137eb: function(arg0, arg1) {
                arg0.visibility = arg1 >>> 0;
            },
            __wbg_set_width_3b5755a6b41a3503: function(arg0, arg1) {
                arg0.width = arg1 >>> 0;
            },
            __wbg_set_width_493c5f0bb2117baa: function(arg0, arg1) {
                arg0.width = arg1 >>> 0;
            },
            __wbg_set_width_dd4c83e1ef206e79: function(arg0, arg1) {
                arg0.width = arg1 >>> 0;
            },
            __wbg_set_write_mask_9b151e942e8fef96: function(arg0, arg1) {
                arg0.writeMask = arg1 >>> 0;
            },
            __wbg_set_x_7ffbd55d1211f918: function(arg0, arg1) {
                arg0.x = arg1 >>> 0;
            },
            __wbg_set_x_e1dd17c522389a59: function(arg0, arg1) {
                arg0.x = arg1 >>> 0;
            },
            __wbg_set_y_1fff04704ad9d0cc: function(arg0, arg1) {
                arg0.y = arg1 >>> 0;
            },
            __wbg_set_y_3d6c599a88a9d48b: function(arg0, arg1) {
                arg0.y = arg1 >>> 0;
            },
            __wbg_set_z_44dae2609d70b666: function(arg0, arg1) {
                arg0.z = arg1 >>> 0;
            },
            __wbg_stack_575c4e0918581b9c: function(arg0, arg1) {
                const ret = arg1.stack;
                const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
                const len1 = WASM_VECTOR_LEN;
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
                getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
            },
            __wbg_static_accessor_GLOBAL_47606f218b307e03: function() {
                const ret = typeof global === 'undefined' ? undefined : global;
                return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
            },
            __wbg_static_accessor_GLOBAL_THIS_22ac21ed1560b23a: function() {
                const ret = typeof globalThis === 'undefined' ? undefined : globalThis;
                return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
            },
            __wbg_static_accessor_SELF_b39968026d1b6fb3: function() {
                const ret = typeof self === 'undefined' ? undefined : self;
                return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
            },
            __wbg_static_accessor_WINDOW_f2f01d66551f7b80: function() {
                const ret = typeof window === 'undefined' ? undefined : window;
                return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
            },
            __wbg_submit_8d87f9cb410e6352: function(arg0, arg1, arg2) {
                arg0.submit(getArrayJsValueViewFromWasm0(arg1, arg2));
            },
            __wbg_then_422d77e2c6507bf1: function(arg0, arg1, arg2) {
                const ret = arg0.then(arg1, arg2);
                return ret;
            },
            __wbg_then_4ddecc079612ca35: function(arg0, arg1) {
                const ret = arg0.then(arg1);
                return ret;
            },
            __wbg_then_b17062cf4c443ea4: function(arg0, arg1) {
                const ret = arg0.then(arg1);
                return ret;
            },
            __wbg_toString_27bb2e3fa63b3d43: function(arg0) {
                const ret = arg0.toString();
                return ret;
            },
            __wbg_unconfigure_9b44be57c8467275: function(arg0) {
                arg0.unconfigure();
            },
            __wbg_unmap_48f231ef442cb798: function(arg0) {
                arg0.unmap();
            },
            __wbg_valueOf_82272bdd9a00303a: function(arg0) {
                const ret = arg0.valueOf();
                return ret;
            },
            __wbg_value_f345d42ca4540d36: function(arg0) {
                const ret = arg0.value;
                return ret;
            },
            __wbg_values_b379e8ec60e0ea71: function(arg0) {
                const ret = arg0.values();
                return ret;
            },
            __wbg_warn_cf705b0450b1954e: function(arg0) {
                console.warn(arg0);
            },
            __wbg_width_885baa0a89226b3d: function(arg0) {
                const ret = arg0.width;
                return ret;
            },
            __wbg_width_9197546c9446f6a4: function(arg0) {
                const ret = arg0.width;
                return ret;
            },
            __wbg_writeBuffer_9e17fa50d69736ec: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
                arg0.writeBuffer(arg1, arg2, getArrayU8FromWasm0(arg3, arg4), arg5, arg6);
            }, arguments); },
            __wbg_writeTexture_79caa0350c508976: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
                arg0.writeTexture(arg1, getArrayU8FromWasm0(arg2, arg3), arg4, arg5);
            }, arguments); },
            __wbindgen_generic_0000000000000001: function(arg0, arg1) {
                // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 264, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
                const ret = makeMutClosure(arg0, arg1, wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___JsValue__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true_);
                return ret;
            },
            __wbindgen_generic_0000000000000002: function(arg0, arg1) {
                // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUDevice")], shim_idx: 158, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
                const ret = makeMutClosure(arg0, arg1, wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___sys__JsNullable_wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true_);
                return ret;
            },
            __wbindgen_generic_0000000000000003: function(arg0, arg1) {
                // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUDeviceLostInfo")], shim_idx: 189, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
                const ret = makeMutClosure(arg0, arg1, wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_);
                return ret;
            },
            __wbindgen_generic_0000000000000004: function(arg0, arg1) {
                // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUUncapturedErrorEvent")], shim_idx: 189, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
                const ret = makeMutClosure(arg0, arg1, wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true__43);
                return ret;
            },
            __wbindgen_generic_0000000000000005: function(arg0, arg1) {
                // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("any")], shim_idx: 158, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
                const ret = makeMutClosure(arg0, arg1, wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___sys__JsNullable_wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true__44);
                return ret;
            },
            __wbindgen_generic_0000000000000006: function(arg0, arg1) {
                // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("undefined")], shim_idx: 158, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
                const ret = makeMutClosure(arg0, arg1, wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___sys__JsNullable_wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true__45);
                return ret;
            },
            __wbindgen_generic_0000000000000007: function(arg0) {
                // Cast intrinsic for `F64 -> Externref`.
                const ret = arg0;
                return ret;
            },
            __wbindgen_generic_0000000000000008: function(arg0, arg1) {
                // Cast intrinsic for `Ref(Slice(F32)) -> NamedExternref("Float32Array")`.
                const ret = getArrayF32FromWasm0(arg0, arg1);
                return ret;
            },
            __wbindgen_generic_0000000000000009: function(arg0, arg1) {
                // Cast intrinsic for `Ref(Slice(U8)) -> NamedExternref("Uint8Array")`.
                const ret = getArrayU8FromWasm0(arg0, arg1);
                return ret;
            },
            __wbindgen_generic_000000000000000a: function(arg0, arg1) {
                // Cast intrinsic for `Ref(String) -> Externref`.
                const ret = getStringFromWasm0(arg0, arg1);
                return ret;
            },
            __wbindgen_generic_000000000000000b: function(arg0) {
                // Cast intrinsic for `RustStruct { name: "Simulator", unique_crate_identifier: "app-0cd1cead3f0174fd" } -> Externref`.
                const ret = Simulator.__wrap(arg0);
                return ret;
            },
            __wbindgen_init_externref_table: function() {
                const table = wasm.__wbindgen_externrefs;
                table.set(0, undefined);
                table.set(1024, undefined);
                table.set(1025, null);
                table.set(1026, true);
                table.set(1027, false);
            },
        };
        return {
            __proto__: null,
            "./app_bg.js": import0,
        };
    }

    function wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_(arg0, arg1, arg2) {
        wasm.wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_(arg0, arg1, arg2);
    }

    function wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true__43(arg0, arg1, arg2) {
        wasm.wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true__43(arg0, arg1, arg2);
    }

    function wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___JsValue__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true_(arg0, arg1, arg2) {
        const ret = wasm.wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___JsValue__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true_(arg0, arg1, arg2);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }

    function wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___sys__JsNullable_wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true_(arg0, arg1, arg2) {
        const ret = wasm.wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___sys__JsNullable_wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true_(arg0, arg1, arg2);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }

    function wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___sys__JsNullable_wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true__44(arg0, arg1, arg2) {
        const ret = wasm.wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___sys__JsNullable_wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true__44(arg0, arg1, arg2);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }

    function wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___sys__JsNullable_wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true__45(arg0, arg1, arg2) {
        const ret = wasm.wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___wasm_bindgen_90376bc165c8b1fe___sys__JsNullable_wgpu_99d2c201a464c157___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_90376bc165c8b1fe___JsError___true__45(arg0, arg1, arg2);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }

    function wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___js_sys_fa35f5bed128741___Function_fn_wasm_bindgen_90376bc165c8b1fe___JsValue_____wasm_bindgen_90376bc165c8b1fe___sys__Undefined___js_sys_fa35f5bed128741___Function_fn_wasm_bindgen_90376bc165c8b1fe___JsValue_____wasm_bindgen_90376bc165c8b1fe___sys__Undefined_______true_(arg0, arg1, arg2, arg3) {
        wasm.wasm_bindgen_90376bc165c8b1fe___convert__closures_____invoke___js_sys_fa35f5bed128741___Function_fn_wasm_bindgen_90376bc165c8b1fe___JsValue_____wasm_bindgen_90376bc165c8b1fe___sys__Undefined___js_sys_fa35f5bed128741___Function_fn_wasm_bindgen_90376bc165c8b1fe___JsValue_____wasm_bindgen_90376bc165c8b1fe___sys__Undefined_______true_(arg0, arg1, arg2, arg3);
    }


    const __wbindgen_enum_GpuAddressMode = ["clamp-to-edge", "repeat", "mirror-repeat"];


    const __wbindgen_enum_GpuAutoLayoutMode = ["auto"];


    const __wbindgen_enum_GpuBlendFactor = ["zero", "one", "src", "one-minus-src", "src-alpha", "one-minus-src-alpha", "dst", "one-minus-dst", "dst-alpha", "one-minus-dst-alpha", "src-alpha-saturated", "constant", "one-minus-constant", "src1", "one-minus-src1", "src1-alpha", "one-minus-src1-alpha"];


    const __wbindgen_enum_GpuBlendOperation = ["add", "subtract", "reverse-subtract", "min", "max"];


    const __wbindgen_enum_GpuBufferBindingType = ["uniform", "storage", "read-only-storage"];


    const __wbindgen_enum_GpuCanvasAlphaMode = ["opaque", "premultiplied"];


    const __wbindgen_enum_GpuCanvasToneMappingMode = ["standard", "extended"];


    const __wbindgen_enum_GpuCompareFunction = ["never", "less", "equal", "less-equal", "greater", "not-equal", "greater-equal", "always"];


    const __wbindgen_enum_GpuCullMode = ["none", "front", "back"];


    const __wbindgen_enum_GpuDeviceLostReason = ["unknown", "destroyed"];


    const __wbindgen_enum_GpuFilterMode = ["nearest", "linear"];


    const __wbindgen_enum_GpuFrontFace = ["ccw", "cw"];


    const __wbindgen_enum_GpuIndexFormat = ["uint16", "uint32"];


    const __wbindgen_enum_GpuLoadOp = ["load", "clear"];


    const __wbindgen_enum_GpuMipmapFilterMode = ["nearest", "linear"];


    const __wbindgen_enum_GpuPowerPreference = ["low-power", "high-performance"];


    const __wbindgen_enum_GpuPrimitiveTopology = ["point-list", "line-list", "line-strip", "triangle-list", "triangle-strip"];


    const __wbindgen_enum_GpuQueryType = ["occlusion", "timestamp"];


    const __wbindgen_enum_GpuSamplerBindingType = ["filtering", "non-filtering", "comparison"];


    const __wbindgen_enum_GpuStencilOperation = ["keep", "zero", "replace", "invert", "increment-clamp", "decrement-clamp", "increment-wrap", "decrement-wrap"];


    const __wbindgen_enum_GpuStorageTextureAccess = ["write-only", "read-only", "read-write"];


    const __wbindgen_enum_GpuStoreOp = ["store", "discard"];


    const __wbindgen_enum_GpuTextureAspect = ["all", "stencil-only", "depth-only"];


    const __wbindgen_enum_GpuTextureDimension = ["1d", "2d", "3d"];


    const __wbindgen_enum_GpuTextureFormat = ["r8unorm", "r8snorm", "r8uint", "r8sint", "r16unorm", "r16snorm", "r16uint", "r16sint", "r16float", "rg8unorm", "rg8snorm", "rg8uint", "rg8sint", "r32uint", "r32sint", "r32float", "rg16unorm", "rg16snorm", "rg16uint", "rg16sint", "rg16float", "rgba8unorm", "rgba8unorm-srgb", "rgba8snorm", "rgba8uint", "rgba8sint", "bgra8unorm", "bgra8unorm-srgb", "rgb9e5ufloat", "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat", "rg32uint", "rg32sint", "rg32float", "rgba16unorm", "rgba16snorm", "rgba16uint", "rgba16sint", "rgba16float", "rgba32uint", "rgba32sint", "rgba32float", "stencil8", "depth16unorm", "depth24plus", "depth24plus-stencil8", "depth32float", "depth32float-stencil8", "bc1-rgba-unorm", "bc1-rgba-unorm-srgb", "bc2-rgba-unorm", "bc2-rgba-unorm-srgb", "bc3-rgba-unorm", "bc3-rgba-unorm-srgb", "bc4-r-unorm", "bc4-r-snorm", "bc5-rg-unorm", "bc5-rg-snorm", "bc6h-rgb-ufloat", "bc6h-rgb-float", "bc7-rgba-unorm", "bc7-rgba-unorm-srgb", "etc2-rgb8unorm", "etc2-rgb8unorm-srgb", "etc2-rgb8a1unorm", "etc2-rgb8a1unorm-srgb", "etc2-rgba8unorm", "etc2-rgba8unorm-srgb", "eac-r11unorm", "eac-r11snorm", "eac-rg11unorm", "eac-rg11snorm", "astc-4x4-unorm", "astc-4x4-unorm-srgb", "astc-5x4-unorm", "astc-5x4-unorm-srgb", "astc-5x5-unorm", "astc-5x5-unorm-srgb", "astc-6x5-unorm", "astc-6x5-unorm-srgb", "astc-6x6-unorm", "astc-6x6-unorm-srgb", "astc-8x5-unorm", "astc-8x5-unorm-srgb", "astc-8x6-unorm", "astc-8x6-unorm-srgb", "astc-8x8-unorm", "astc-8x8-unorm-srgb", "astc-10x5-unorm", "astc-10x5-unorm-srgb", "astc-10x6-unorm", "astc-10x6-unorm-srgb", "astc-10x8-unorm", "astc-10x8-unorm-srgb", "astc-10x10-unorm", "astc-10x10-unorm-srgb", "astc-12x10-unorm", "astc-12x10-unorm-srgb", "astc-12x12-unorm", "astc-12x12-unorm-srgb"];


    const __wbindgen_enum_GpuTextureSampleType = ["float", "unfilterable-float", "depth", "sint", "uint"];


    const __wbindgen_enum_GpuTextureViewDimension = ["1d", "2d", "2d-array", "cube", "cube-array", "3d"];


    const __wbindgen_enum_GpuVertexFormat = ["uint8", "uint8x2", "uint8x4", "sint8", "sint8x2", "sint8x4", "unorm8", "unorm8x2", "unorm8x4", "snorm8", "snorm8x2", "snorm8x4", "uint16", "uint16x2", "uint16x4", "sint16", "sint16x2", "sint16x4", "unorm16", "unorm16x2", "unorm16x4", "snorm16", "snorm16x2", "snorm16x4", "float16", "float16x2", "float16x4", "float32", "float32x2", "float32x3", "float32x4", "uint32", "uint32x2", "uint32x3", "uint32x4", "sint32", "sint32x2", "sint32x3", "sint32x4", "unorm10-10-10-2", "unorm8x4-bgra"];


    const __wbindgen_enum_GpuVertexStepMode = ["vertex", "instance"];
    const SimulatorFinalization = (typeof FinalizationRegistry === 'undefined')
        ? { register: () => {}, unregister: () => {} }
        : new FinalizationRegistry(ptr => wasm.__wbg_simulator_free(ptr, 1));

    function addToExternrefTable0(obj) {
        const idx = wasm.__externref_table_alloc();
        wasm.__wbindgen_externrefs.set(idx, obj);
        return idx;
    }

    const CLOSURE_DTORS = (typeof FinalizationRegistry === 'undefined')
        ? { register: () => {}, unregister: () => {} }
        : new FinalizationRegistry(state => wasm.__wbindgen_destroy_closure(state.a, state.b));

    function debugString(val) {
        switch (typeof val) {
            // primitive types
            case 'number':
            case 'boolean':
            case 'undefined':
            return `${val}`;
            case 'string':
            return JSON.stringify(val);
            case 'bigint':
            return `${val}n`;
            case 'symbol':
            return val.description !== undefined
                ? `Symbol(${val.description})`
                : 'Symbol';
            case 'function':
            return typeof val.name === 'string' && val.name !== ''
                ? `Function(${val.name})`
                : 'Function';
            case 'object': {
                if (val === null) {
                    return 'null';
                }
                // objects
                if (Array.isArray(val)) {
                    return '[' + Array.from(val, debugString).join(', ') + ']';
                }
                // errors
                if (val instanceof Error) {
                    return `${val.name}: ${val.message}\n${val.stack}`;
                }

                const toStringOutput = toString.call(val);
                // Test for built-in
                const className = /\[object ([^\]]+)\]/.exec(toStringOutput)?.[1];

                // Failed to match the standard '[object ClassName]'
                if (className === undefined) {
                    return toStringOutput;
                }
                if (className === 'Object') {
                    // we're a user defined class or Object
                    // JSON.stringify avoids problems with cycles, and is generally much
                    // easier than looping through ownProperties of `val`.
                    try {
                        return 'Object(' + JSON.stringify(val) + ')';
                    } catch (_) {
                        return 'Object';
                    }
                }
                // TODO we could test for more things here, like `Set`s and `Map`s.
                return className;
            }
            // Per MDN: 'This list of values is exhaustive.'
            // https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/typeof#description
        }
    }

    function getArrayF32FromWasm0(ptr, len) {
        ptr = ptr >>> 0;
        return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
    }

    function getArrayJsValueViewFromWasm0(ptr, len) {
        ptr = ptr >>> 0;
        const mem = getDataViewMemory0();
        const result = [];
        for (let i = ptr; i < ptr + 4 * len; i += 4) {
            result.push(wasm.__wbindgen_externrefs.get(mem.getUint32(i, true)));
        }
        return result;
    }

    function getArrayU32FromWasm0(ptr, len) {
        ptr = ptr >>> 0;
        return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
    }

    function getArrayU8FromWasm0(ptr, len) {
        ptr = ptr >>> 0;
        return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
    }

    let cachedDataViewMemory0 = null;
    function getDataViewMemory0() {
        if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
            cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
        }
        return cachedDataViewMemory0;
    }

    let cachedFloat32ArrayMemory0 = null;
    function getFloat32ArrayMemory0() {
        if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
            cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
        }
        return cachedFloat32ArrayMemory0;
    }

    function getStringFromWasm0(ptr, len) {
        ptr = ptr >>> 0;
        if (len <= 12) {
            const mem = getUint8ArrayMemory0();
            const end = ptr + len;
            let str = '';
            let i = ptr;
            for (; i + 4 <= end; i += 4) {
                const a = mem[i], b = mem[i + 1], c = mem[i + 2], d = mem[i + 3];
                if ((a | b | c | d) > 0x7F) break;
                str += String.fromCharCode(a, b, c, d);
            }
            for (; i < end; i++) {
                if (mem[i] > 0x7F) break;
                str += String.fromCharCode(mem[i]);
            }
            if (i === end) return str;
        }
        return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
    }

    let cachedUint32ArrayMemory0 = null;
    function getUint32ArrayMemory0() {
        if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
            cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
        }
        return cachedUint32ArrayMemory0;
    }

    let cachedUint8ArrayMemory0 = null;
    function getUint8ArrayMemory0() {
        if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
            cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
        }
        return cachedUint8ArrayMemory0;
    }

    function handleError(f, args) {
        try {
            return f.apply(this, args);
        } catch (e) {
            const idx = addToExternrefTable0(e);
            wasm.__wbindgen_exn_store(idx);
            return null;
        }
    }

    function isLikeNone(x) {
        return x === undefined || x === null;
    }

    function makeMutClosure(arg0, arg1, f) {
        const state = { a: arg0, b: arg1, cnt: 1 };
        const real = (...args) => {

            // First up with a closure we increment the internal reference
            // count. This ensures that the Rust closure environment won't
            // be deallocated while we're invoking it.
            state.cnt++;
            const a = state.a;
            state.a = 0;
            try {
                return f(a, state.b, ...args);
            } finally {
                state.a = a;
                real._wbg_cb_unref();
            }
        };
        real._wbg_cb_unref = () => {
            if (--state.cnt === 0) {
                wasm.__wbindgen_destroy_closure(state.a, state.b);
                state.a = 0;
                CLOSURE_DTORS.unregister(state);
            }
        };
        CLOSURE_DTORS.register(real, state, state);
        return real;
    }

    function passStringToWasm0(arg, malloc, realloc) {
        if (realloc === undefined) {
            const buf = cachedTextEncoder.encode(arg);
            const ptr = malloc(buf.length, 1) >>> 0;
            getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
            WASM_VECTOR_LEN = buf.length;
            return ptr;
        }

        let len = arg.length;
        let ptr = malloc(len, 1) >>> 0;

        const mem = getUint8ArrayMemory0();

        let offset = 0;

        for (; offset < len; offset++) {
            const code = arg.charCodeAt(offset);
            if (code > 0x7F) break;
            mem[ptr + offset] = code;
        }
        if (offset !== len) {
            if (offset !== 0) {
                arg = arg.slice(offset);
            }
            ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
            const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
            const ret = cachedTextEncoder.encodeInto(arg, view);

            offset += ret.written;
            ptr = realloc(ptr, len, offset, 1) >>> 0;
        }

        WASM_VECTOR_LEN = offset;
        return ptr;
    }

    function takeFromExternrefTable0(idx) {
        const value = wasm.__wbindgen_externrefs.get(idx);
        wasm.__externref_table_dealloc(idx);
        return value;
    }

    let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
    cachedTextDecoder.decode();
    function decodeText(bytes) {
        return cachedTextDecoder.decode(bytes);
    }

    const cachedTextEncoder = new TextEncoder();

    if (!('encodeInto' in cachedTextEncoder)) {
        cachedTextEncoder.encodeInto = function (arg, view) {
            const buf = cachedTextEncoder.encode(arg);
            view.set(buf);
            return {
                read: arg.length,
                written: buf.length
            };
        };
    }

    let WASM_VECTOR_LEN = 0;

    let wasmModule, wasmInstance, wasm;
    function __wbg_finalize_init(instance, module) {
        wasmInstance = instance;
        wasm = instance.exports;
        wasmModule = module;
        cachedDataViewMemory0 = null;
        cachedFloat32ArrayMemory0 = null;
        cachedUint32ArrayMemory0 = null;
        cachedUint8ArrayMemory0 = null;
        wasm.__wbindgen_start();
        return wasm;
    }

    async function __wbg_load(module, imports) {
        if (typeof Response === 'function' && module instanceof Response) {
            if (!module.ok) {
                throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
            }

            if (typeof WebAssembly.instantiateStreaming === 'function') {
                try {
                    return await WebAssembly.instantiateStreaming(module, imports);
                } catch (e) {
                    const validResponse = expectedResponseType(module.type);

                    if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                        console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                    } else { throw e; }
                }
            }

            const bytes = await module.arrayBuffer();
            return await WebAssembly.instantiate(bytes, imports);
        } else {
            const instance = await WebAssembly.instantiate(module, imports);

            if (instance instanceof WebAssembly.Instance) {
                return { instance, module };
            } else {
                return instance;
            }
        }

        function expectedResponseType(type) {
            switch (type) {
                case 'basic': case 'cors': case 'default': return true;
            }
            return false;
        }
    }

    function initSync(module) {
        if (wasm !== undefined) return wasm;


        if (module !== undefined) {
            if (Object.getPrototypeOf(module) === Object.prototype) {
                ({module} = module)
            } else {
                console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
            }
        }

        const imports = __wbg_get_imports();
        if (!(module instanceof WebAssembly.Module)) {
            module = new WebAssembly.Module(module);
        }
        const instance = new WebAssembly.Instance(module, imports);
        return __wbg_finalize_init(instance, module);
    }

    let __wbg_init_promise;
    async function __wbg_init(module_or_path) {
        if (wasm !== undefined) return wasm;
        if (__wbg_init_promise === undefined) {
            __wbg_init_promise = __wbg_init_once(module_or_path);
            __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
        }
        return __wbg_init_promise;
    }

    async function __wbg_init_once(module_or_path) {

        if (module_or_path !== undefined) {
            if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
                ({module_or_path} = module_or_path)
            } else {
                console.warn('using deprecated parameters for the initialization function; pass a single object instead')
            }
        }

        if (module_or_path === undefined && script_src !== undefined) {
            module_or_path = script_src.replace(/\.js$/, "_bg.wasm");
        }
        const imports = __wbg_get_imports();

        if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
            module_or_path = fetch(module_or_path);
        }

        const { instance, module } = await __wbg_load(await module_or_path, imports);

        return __wbg_finalize_init(instance, module);
    }

    return Object.assign(__wbg_init, { initSync }, exports);
})({ __proto__: null });

return wasm_bindgen;
};
// What the pilot moves: keys, mouse, touch, and joysticks or RC transmitters, each made into the same two sticks. Elevator: back is +1;
// rudder: right is +1; throttle from 0 to 1.
'use strict';
(window.FeatherParts = window.FeatherParts || {}).Controls = (function () {
  const clamp = (v, a = -1, b = 1) => Math.max(a, Math.min(b, v));
  const read = (key, or) => { try { return { ...or, ...JSON.parse(localStorage.getItem(`feather-sim.${key}`) || '{}') }; } catch { return { ...or }; } };
  const keep = (key, value) => { try { localStorage.setItem(`feather-sim.${key}`, JSON.stringify(value)); } catch { /* Not allowed here: it lasts until the page is closed */ } };

  // Which stick has what, as RC pilots number them: [left: up and down, sideways; right: up and down, sideways]
  const MODES = {
    1: ['elevator', 'rudder', 'throttle', 'aileron'],
    2: ['throttle', 'rudder', 'elevator', 'aileron'],
    3: ['elevator', 'aileron', 'throttle', 'rudder'],
    4: ['throttle', 'aileron', 'elevator', 'rudder'],
  };
  const KEYS = {
    elevator: { arrowdown: 1, s: 1, arrowup: -1, w: -1 }, rudder: { arrowright: 1, d: 1, arrowleft: -1, a: -1 }, throttle: { shiftleft: 1, e: 1, pageup: 1, controlleft: -1, q: -1, pagedown: -1 },
  };
  const CLIMB = 0.6; // The throttle of the motor's key: at more, the airplane does not hold itself (sim/tables/hands_off.py), and the build steps climb at this
  const FULL_MOUSE = 260; // [px] From the middle to a full stick
  const TRIM = 0.02;

  class Controls {
    constructor(stage) {
      this.stage = stage;
      this.set = read('controls', { mode: 2, turn: 'aileron', expo: 0.3, rate: 1, deadZone: 0 });
      this.devices = read('devices', {});
      this.down = new Set();
      this.key = { elevator: 0, rudder: 0 };
      this.mouse = { on: false, held: false, elevator: 0, rudder: 0, motor: false };
      this.touch = { elevator: 0, rudder: 0 };
      this.pad = null; // The device in use: { id, elevator, rudder, throttle, named }
      this.throttle = 0;
      this.reach = 1; // How far a key pushes the stick
      this.motor = false; // Its key is held
      this.trim = { elevator: 0, rudder: 0 };
      this.now = { elevator: 0, rudder: 0, throttle: 0 };
      this.pressed = new Set();
    }
    save() { keep('controls', this.set); keep('devices', this.devices); }

    // The stick that turns the airplane: where the ailerons' is, as most who fly without ailerons have it, or the rudder's
    layout() { return MODES[this.set.mode].map(q => (q === this.set.turn ? 'rudder' : q === 'aileron' || q === 'rudder' ? null : q)); }

    ///// Joysticks

    // What each stick does on this device: as it was set up, or, on one of the standard layout, as the mode has it
    map(pad) {
      const own = this.devices[pad.id];
      if (own) return own;
      if (pad.mapping !== 'standard') return null;
      const at = this.layout(), axis = [1, 0, 3, 2], out = {};
      at.forEach((q, k) => { if (q === 'elevator' || q === 'rudder') out[q] = { axis: axis[k], low: -1, middle: 0, high: 1, way: 1 }; });
      out.throttle = { button: 7 }; // The right trigger: a gamepad's sticks spring back to the middle
      out.buttons = { launch: 0, view: 3, back: 2 };
      return out;
    }
    // A device's name without its numbers
    static name(id) { return id.replace(/\s*\((STANDARD GAMEPAD )?Vendor.*$/i, '').trim().slice(0, 40) || 'Joystick'; }
    static value(pad, m) {
      if (!m) return null;
      if (m.button != null) return pad.buttons[m.button] ? pad.buttons[m.button].value : 0;
      const v = pad.axes[m.axis];
      if (v == null) return null;
      const off = v - m.middle;
      return clamp(m.way * off / Math.max(0.05, off > 0 ? m.high - m.middle : m.middle - m.low));
    }
    shape(v) { // The dead middle, then softer about it and full at the end
      const { deadZone: dead, expo } = this.set, a = Math.max(0, Math.abs(v) - dead) / (1 - dead);
      return Math.sign(v) * ((1 - expo) * a + expo * a ** 3);
    }
    pads() { return [...(navigator.getGamepads ? navigator.getGamepads() : [])].filter(p => p && p.connected && p.axes.length > 1); }

    ///// Each frame

    // `dt` [s], `act(name)` for buttons
    update(dt, act) {
      const pads = this.pads(), pad = pads.find(p => this.pad && p.id === this.pad.id) || pads.find(p => this.map(p)) || pads[0], m = pad && this.map(pad);
      this.pad = pad ? { id: pad.id, name: Controls.name(pad.id), known: !!m } : null;
      const stick = { elevator: 0, rudder: 0 };
      if (m) {
        for (const q of ['elevator', 'rudder']) stick[q] = this.shape(Controls.value(pad, m[q]) || 0);
        const t = Controls.value(pad, m.throttle);
        if (t != null) {
          const open = m.throttle.button != null ? t : clamp((t + 1) / 2, 0, 1);
          if (this.padThrottle == null || Math.abs(open - this.padThrottle) > 0.004) { if (this.padThrottle != null || m.throttle.button == null) this.throttle = open < 0.03 ? 0 : open; this.padThrottle = open; }
        }
        for (const [what, k] of Object.entries(m.buttons || {})) {
          const on = pad.buttons[k] && pad.buttons[k].pressed;
          if (on && !this.pressed.has(what)) act(what);
          this.pressed[on ? 'add' : 'delete'](what);
        }
      } else this.padThrottle = null;
      // A key moves the stick as a hand would: out in a third of a second, and back sooner
      const want = q => [...this.down].reduce((s, k) => s + (KEYS[q][k] || 0), 0);
      for (const q of ['elevator', 'rudder']) {
        const w = this.reach * clamp(want(q)), v = this.key[q], back = w === 0 || w * v < 0, step = (back ? 6 : 2.6) * dt;
        this.key[q] = Math.abs(w - v) <= step ? w : v + Math.sign(w - v) * step;
      }
      this.throttle = clamp(this.throttle + want('throttle') * 0.8 * dt, 0, 1);
      for (const q of ['elevator', 'rudder']) this.now[q] = clamp(this.set.rate * (stick[q] + this.key[q] + this.mouse[q] + this.touch[q]) + this.trim[q]);
      this.now.throttle = this.motor || this.mouse.motor ? Math.max(CLIMB, this.throttle) : this.throttle;
      return this.now;
    }

    ///// Keys, mouse, touch

    moves(k) { return k === ' ' || Object.values(KEYS).some(m => k in m); }
    keyDown(k) {
      if (k === ' ') this.motor = true;
      else if (this.moves(k)) this.down.add(k);
      else return false;
      return true;
    }
    keyUp(k) { if (k === ' ') this.motor = false; this.down.delete(k); }
    dropMouse() { Object.assign(this.mouse, { held: false, elevator: 0, rudder: 0, motor: false }); }
    letGo() { this.down.clear(); this.motor = false; this.dropMouse(); Object.assign(this.touch, { elevator: 0, rudder: 0 }); }
    moveMouse(dx, dy) { // Toward you is back
      this.mouse.rudder = clamp(this.mouse.rudder + dx / FULL_MOUSE);
      this.mouse.elevator = clamp(this.mouse.elevator + dy / FULL_MOUSE);
    }
    trimBy(steps) { this.trim.elevator = clamp(this.trim.elevator + steps * TRIM, -0.8, 0.8); }

    // Two sticks under the thumbs, as the mode has them. The throttle's stays where it is left
    thumbs(parent) {
      const boxes = ['left', 'right'].map((side, k) => {
        const box = document.createElement('div'), knob = document.createElement('i');
        box.className = `touch ${side}`;
        box.append(knob);
        parent.append(box);
        const [v, h] = [this.layout()[2 * k], this.layout()[2 * k + 1]];
        const show = () => { const y = v === 'throttle' ? 1 - 2 * this.throttle : v ? this.touch[v] : 0, x = h ? this.touch[h] : 0; knob.style.transform = `translate(${46 * x}px, ${46 * y}px)`; };
        const put = e => {
          const r = box.getBoundingClientRect(), x = clamp((e.clientX - r.left - r.width / 2) / 50), y = clamp((e.clientY - r.top - r.height / 2) / 50);
          if (h) this.touch[h] = this.shape(x);
          if (v === 'throttle') this.throttle = clamp((1 - y) / 2, 0, 1); else if (v) this.touch[v] = this.shape(y);
          show();
        };
        box.onpointerdown = e => { e.preventDefault(); e.stopPropagation(); try { box.setPointerCapture(e.pointerId); } catch { /* Gone already */ } box.held = e.pointerId; put(e); };
        box.onpointermove = e => { if (box.held === e.pointerId) put(e); };
        box.onpointerup = box.onpointercancel = () => { box.held = null; if (h) this.touch[h] = 0; if (v && v !== 'throttle') this.touch[v] = 0; show(); };
        show();
        return box;
      });
      return () => boxes.forEach(b => b.remove());
    }
  }

  // Setting a device up: one stick after another is asked for, and what moved is taken. `step()` each frame
  const ASKS = [
    { text: 'Let go of the sticks, and close the throttle (its stick all the way toward you).', rest: true },
    { text: 'Pull the elevator stick all the way toward you, and hold it.', what: 'elevator', way: 1 },
    { text: 'Let go.', rest: true },
    { text: 'Push the stick that turns the airplane all the way to the right, and hold it.', what: 'rudder', way: 1 },
    { text: 'Let go.', rest: true },
    { text: 'Open the throttle all the way (its stick away from you), and hold it.', what: 'throttle', way: 1 },
    { text: 'Close the throttle.', closed: true },
    { text: 'Move every stick once round its whole edge, then press the button here.', round: true },
  ];
  class Setup {
    constructor(controls, id) { Object.assign(this, { controls, id, at: 0, since: 0, low: null, high: null, rest: null, map: { buttons: {} }, first: performance.now() }); }
    get ask() { return ASKS[this.at]; }
    get share() { return this.at / ASKS.length; }
    pad() { return this.controls.pads().find(p => p.id === this.id); }
    // 'ask', 'lost', or 'round' when it waits for the button
    step(now = performance.now()) {
      const pad = this.pad();
      if (!pad) return 'lost';
      const axes = [...pad.axes], ask = this.ask;
      this.low = axes.map((v, k) => Math.min(v, this.low ? this.low[k] : v));
      this.high = axes.map((v, k) => Math.max(v, this.high ? this.high[k] : v));
      const still = this.last && axes.every((v, k) => Math.abs(v - this.last[k]) < 0.02);
      if (!still) { this.since = now; this.last = axes; }
      const held = now - this.since > 600 && now - this.first > 900;
      if (ask.round) return 'round';
      const taken = Object.values(this.map).map(m => m.axis);
      const next = () => { this.at++; this.since = this.first = now; };
      if (ask.rest) {
        if (held && (!this.rest || axes.every((v, k) => Math.abs(v - this.rest[k]) < 0.25))) { this.rest = this.rest || axes; next(); }
      } else if (ask.closed) {
        if (held && Math.abs(axes[this.map.throttle.axis] - this.rest[this.map.throttle.axis]) < 0.25) next();
      } else if (held) {
        const moved = axes.map((v, k) => (taken.includes(k) ? 0 : v - this.rest[k])), k = moved.reduce((a, v, i) => (Math.abs(v) > Math.abs(moved[a]) ? i : a), 0);
        if (Math.abs(moved[k]) > 0.35) {
          this.map[ask.what] = { axis: k, middle: this.rest[k], low: 0, high: 0, way: Math.sign(moved[k]) };
          next();
        }
      }
      return 'ask';
    }
    done() {
      for (const q of ['elevator', 'rudder', 'throttle']) {
        const m = this.map[q];
        [m.low, m.high] = [this.low[m.axis], this.high[m.axis]];
        if (q === 'throttle') m.middle = (m.low + m.high) / 2;
      }
      this.controls.devices[this.id] = this.map;
      this.controls.padThrottle = null;
      this.controls.save();
    }
  }

  return Object.assign(Controls, { Setup, MODES, clamp, read, keep });
})();
// The instruments: each a small canvas that draws one moment of the flight. `Pfd` is the row at the bottom; `PANES` are those at the
// right. A flight's moment is `t`, the telemetry by its names (sim/flight/src/telemetry.rs), with what flight.js adds to it.
'use strict';
Object.assign(window.FeatherParts = window.FeatherParts || {}, (function () {
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), DEG = Math.PI / 180;
  const fix = (v, n = 1) => (Number.isFinite(v) ? (Math.abs(v) < 0.5 * 10 ** -n ? 0 : v).toFixed(n).replace('-', '−') : '–');
  const signed = (v, n = 1) => { const s = fix(v, n); return /^[−–]/.test(s) || !Number(s) ? s : `+${s}`; };
  const FONT = 'system-ui, "Segoe UI", Roboto, Arial, sans-serif';

  // The page's colors, light or dark, and those of the simulator's own things
  function colors(el) {
    const s = getComputedStyle(el), v = n => s.getPropertyValue(n).trim(), dark = matchMedia('(prefers-color-scheme: dark)').matches;
    return { ink: v('--ink'), ink2: v('--ink2'), ink3: v('--ink3'), rule: v('--rule'), bg: v('--bg'), a: v('--a'), b: v('--b'), context: v('--context'),
      good: dark ? '#52c48a' : '#1b7f4c', bad: dark ? '#ff7b6e' : '#c22f22', sky: dark ? '#2b4a68' : '#a9cbe8', land: dark ? '#3f4a33' : '#b9c39b', plum: dark ? '#b19cf0' : '#6a4fb0' };
  }

  class Canvas {
    constructor(w, h) {
      this.w = w;
      this.el = document.createElement('canvas');
      this.el.style.width = `${w}px`;
      this.g = this.el.getContext('2d');
      this.tall(h);
    }
    tall(h) { if (this.h === h) return; this.h = h; this.el.style.height = `${h}px`; this.ratio = null; this.sharpen(); }
    sharpen() {
      const r = Math.max(1, devicePixelRatio) * (innerHeight > 1200 ? 1.25 : 1); // As page.css enlarges them
      if (this.ratio === r) return;
      this.ratio = r;
      [this.el.width, this.el.height] = [Math.round(this.w * r), Math.round(this.h * r)];
    }
    begin() { this.sharpen(); const { g, ratio: r } = this; g.written = null; g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, this.w, this.h); return g; }
  }
  // `over`: the ground's color, to stand out by from the lines that it crosses
  function text(g, s, x, y, color, { size = 11, weight = 400, align = 'left', base = 'middle', over } = {}) {
    const font = `${weight} ${size}px ${FONT}`;
    if (g.written !== font) g.font = g.written = font; // (Each setting is read anew by the browser)
    g.fillStyle = color; g.textAlign = align; g.textBaseline = base;
    if (over) { g.strokeStyle = over; g.lineWidth = 3; g.lineJoin = 'round'; g.globalAlpha = 0.75; g.strokeText(s, x, y); g.globalAlpha = 1; }
    g.fillText(s, x, y);
  }
  function stroke(g, points, color, width = 1, dash = []) {
    g.beginPath(); points.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.lineJoin = 'round'; g.stroke(); g.setLineDash([]);
  }
  const dot = (g, x, y, r, color, ring) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = color; g.fill(); if (ring) { g.strokeStyle = ring; g.lineWidth = 1.5; g.stroke(); } };
  const back = g => { g.restore(); g.written = null; };
  const inside = (g, x, y, w, h, f) => { g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip(); f(); back(g); };

  ///// The row at the bottom: airspeed, attitude and heading, height, energy rate

  const PFD = { w: 446, h: 172 };
  // What each part of it is, for the pointer: [x, y, w, h, name, sentence]
  const ZONES = [
    [0, 0, 74, 172, 'Airspeed', 'Speed through the air, in m/s. In the red at its lower end the wing is stalled; that at its upper end is faster than it may ever fly. S marks the speed of least sink, G that of the best glide: in a turn, those of the turn. The air is thinner up here, so every speed is some 9% higher than on the other tabs.'],
    [82, 0, 204, 22, 'Heading and wind', 'Where the nose points. The small arrow shows where the wind blows to, seen from the airplane: down is a headwind.'],
    [82, 22, 204, 118, 'Attitude', 'The airplane’s pitch and bank against the horizon. The scale above shows the bank in steps of 15°.'],
    [82, 140, 204, 32, 'Sideslip', 'The angle between the nose and the oncoming air. After a rudder input the nose swings out, and that slip banks the airplane, because its wing has dihedral.'],
    [294, 0, 74, 172, 'Height over the ground', 'In meters, above the ground under the airplane.'],
    [376, 0, 70, 172, 'Energy rate', 'How fast height and speed together grow, as a climb in m/s. This is what a variometer in a glider shows: trading speed for height does not move it. The hollow mark shows how fast the air itself rises.'],
  ];

  class Pfd {
    constructor() { this.canvas = new Canvas(PFD.w, PFD.h); this.zones = ZONES; }

    tape(g, c, x, value, unit, { scale, step, labels, digits, marks = [], bands = [], right }) {
      const w = 74, h = PFD.h, mid = h / 2, Y = v => mid - (v - value) * scale;
      inside(g, x, 12, w, h - 12, () => {
        for (const [from, to, color] of bands) { const a = clamp(Y(to), 0, h), b = clamp(Y(from), 0, h); g.fillStyle = color; g.fillRect(right ? x : x + w - 6, a, 6, b - a); }
        const first = Math.ceil((value - h / 2 / scale) / step) * step;
        for (let v = first; Y(v) > 0; v += step) {
          if (v < -1e-9) continue;
          const big = Math.abs(v / labels - Math.round(v / labels)) < 1e-6;
          stroke(g, right ? [[x + 1, Y(v)], [x + (big ? 9 : 5), Y(v)]] : [[x + w - 1, Y(v)], [x + w - (big ? 9 : 5), Y(v)]], c.ink2, 1);
          if (big && Math.abs(Y(v) - mid) > 17) text(g, fix(v, digits), right ? x + 13 : x + w - 13, Y(v), c.ink2, { align: right ? 'left' : 'right' });
        }
        for (const [v, name, color] of marks) if (Math.abs(Y(v) - mid) < h / 2 + 8) {
          stroke(g, [[x + w - 12, Y(v)], [x + w, Y(v)]], color, 2.5);
          if (Math.abs(Y(v) - mid) > 17) text(g, name, x + 9, Y(v), color, { weight: 700 });
        }
      });
      g.fillStyle = c.bg; g.strokeStyle = c.ink2; g.lineWidth = 1;
      g.beginPath(); g.roundRect(x + 0.5, mid - 14, w - 1, 28, 5); g.fill(); g.stroke();
      for (const [v, , color] of marks) if (Math.abs(Y(v) - mid) < h / 2) { g.beginPath(); g.moveTo(x + w + 1, Y(v)); g.lineTo(x + w + 7, Y(v) - 4); g.lineTo(x + w + 7, Y(v) + 4); g.fillStyle = color; g.fill(); } // Not hidden by the box
      const s = fix(value, value >= 100 ? 0 : value >= 10 && right ? 1 : 2);
      text(g, s, x + w - 24, mid + 0.5, c.ink, { size: 17, weight: 650, align: 'right' });
      text(g, unit, x + w - 5, mid + 3, c.ink2, { size: 10.5, align: 'right' });
    }

    draw(t, c) {
      const g = this.canvas.begin(), k = t.known;
      text(g, 'Airspeed', 0, 5, c.ink2, { size: 10.5 }); text(g, 'Height', 294, 5, c.ink2, { size: 10.5 }); text(g, 'Energy rate', 376, 5, c.ink2, { size: 10.5 });
      const stall = k.turn.stall * Math.sqrt(Math.max(0.05, (t.load_factor || 1) / t.turning)); // A gust or a pull loads it over the turn's own
      this.tape(g, c, 0, t.airspeed, 'm/s', { scale: 46, step: 0.2, labels: 1, digits: 0, bands: [[-1, stall, c.bad], [k.never, 99, c.bad]], marks: [[k.turn.least, 'S', c.good], [k.turn.glide, 'G', c.a]] });
      this.tape(g, c, 294, t.height, 'm', { right: true, scale: t.height > 60 ? 1.6 : 6, step: t.height > 60 ? 10 : 1, labels: t.height > 60 ? 20 : 5, digits: 0, bands: [[-9, 0, c.b]] });
      this.attitude(g, c, t);
      this.heading(g, c, t);
      this.climb(g, c, t);
    }

    attitude(g, c, t) {
      const x = 82, y = 24, w = 204, h = 114, cx = x + w / 2, cy = y + h / 2 + 6, px = 2.1; // [px/deg]
      inside(g, x, y, w, h, () => {
        g.save();
        g.translate(cx, cy); g.rotate(-t.bank * DEG); g.translate(0, t.pitch * px);
        g.globalAlpha = 0.72;
        g.fillStyle = c.sky; g.fillRect(-300, -600, 600, 600); g.fillStyle = c.land; g.fillRect(-300, 0, 600, 600);
        g.globalAlpha = 1;
        stroke(g, [[-300, 0], [300, 0]], c.ink, 1.4);
        for (let p = -80; p <= 80; p += 10) if (p) {
          const r = p % 20 ? 11 : 20;
          stroke(g, [[-r, -p * px], [r, -p * px]], c.ink2, 1);
          if (p % 20 === 0) text(g, String(Math.abs(p)), r + 4, -p * px, c.ink2, { size: 10 });
        }
        back(g);
        // The bank's scale: fixed, its pointer turns
        for (const a of [-60, -45, -30, -15, 0, 15, 30, 45, 60]) { const s = Math.sin(a * DEG), q = Math.cos(a * DEG), R = 58; stroke(g, [[cx + R * s, cy - R * q], [cx + (R + (a % 30 ? 4 : 7)) * s, cy - (R + (a % 30 ? 4 : 7)) * q]], c.ink, a ? 1 : 2); }
        const b = clamp(t.bank, -75, 75) * DEG, s = Math.sin(b), q = Math.cos(b);
        g.beginPath(); g.moveTo(cx + 57 * s, cy - 57 * q); g.lineTo(cx + 49 * s - 4.5 * q, cy - 49 * q - 4.5 * s); g.lineTo(cx + 49 * s + 4.5 * q, cy - 49 * q + 4.5 * s); g.fillStyle = c.b; g.fill();
      });
      stroke(g, [[cx - 40, cy], [cx - 14, cy], [cx - 7, cy + 6], [cx, cy], [cx + 7, cy + 6], [cx + 14, cy], [cx + 40, cy]], c.b, 2.6);
      text(g, `${fix(Math.abs(t.bank), 0)}°`, x + 5, y + h - 8, c.ink, { weight: 600 });
      text(g, `${fix(t.load_factor, 2)} g`, x + w - 5, y + h - 8, c.ink, { weight: 600, align: 'right' });
      // Sideslip: the ball where the air comes from
      const by = 152, X = v => cx + clamp(v, -20, 20) * 4;
      stroke(g, [[cx - 82, by], [cx + 82, by]], c.rule, 1);
      for (const v of [-20, -10, 0, 10, 20]) stroke(g, [[X(v), by - 5], [X(v), by + 5]], c.ink3, v ? 1 : 1.6);
      dot(g, X(t.beta), by, 5.5, Math.abs(t.beta) > 12 ? c.b : c.ink2, c.bg);
      text(g, `${fix(Math.abs(t.beta), 0)}°`, x + w, by, c.ink2, { align: 'right', size: 10.5 });
      text(g, 'Slip', x, by, c.ink2, { size: 10.5 });
    }

    heading(g, c, t) {
      const x = 82, w = 204, px = 1.7, cx = x + w / 2;
      inside(g, x, 0, w, 22, () => {
        for (let a = Math.floor((t.heading - 62) / 10) * 10; a < t.heading + 62; a += 10) {
          const at = cx + (a - t.heading) * px, n = ((a % 360) + 360) % 360, name = { 0: 'N', 90: 'E', 180: 'S', 270: 'W' }[n];
          stroke(g, [[at, 18], [at, n % 30 ? 21 : 22]], c.ink2, 1);
          if (n % 30 === 0) text(g, name || String(n), at, 10, name ? c.ink : c.ink2, { align: 'center', weight: name ? 700 : 400 });
        }
      });
      g.beginPath(); g.moveTo(cx, 18); g.lineTo(cx - 4, 24); g.lineTo(cx + 4, 24); g.fillStyle = c.b; g.fill();
      if (t.toward != null) { // The way to the ring; at the edge, if it is farther round
        const off = ((t.toward - t.heading + 540) % 360) - 180, at = cx + clamp(off, -58, 58) * px;
        g.beginPath(); g.moveTo(at, 21); g.lineTo(at - 5, 14); g.lineTo(at + 5, 14); g.fillStyle = c.good; g.fill();
      }
      const speed = Math.hypot(t.wind_x, t.wind_y);
      if (speed > 0.05) { // To where it blows, the nose up
        const a = Math.atan2(t.wind_x, t.wind_y) - t.heading * DEG, ax = x + 17, ay = 40;
        g.save(); g.translate(ax, ay); g.rotate(a);
        stroke(g, [[0, 8], [0, -4]], c.ink, 1.8); g.beginPath(); g.moveTo(0, -9); g.lineTo(-4, -2); g.lineTo(4, -2); g.fillStyle = c.ink; g.fill();
        back(g);
        text(g, `${fix(speed, 1)}`, ax + 12, ay, c.ink, { size: 11 });
      }
    }

    climb(g, c, t) {
      const x = 376, mid = PFD.h / 2, R = 66, Y = v => mid - Math.sign(v) * R * Math.sqrt(Math.min(1, Math.abs(v) / 2)); // Finer about zero, 2 m/s at the ends
      stroke(g, [[x + 6, mid - R], [x + 6, mid + R]], c.rule, 1);
      for (const v of [-2, -1, -0.5, -0.2, 0, 0.2, 0.5, 1, 2]) {
        stroke(g, [[x + 6, Y(v)], [x + 12, Y(v)]], c.ink2, v ? 1 : 1.8);
        if (Math.abs(v) !== 0.2 && v) text(g, String(Math.abs(v)), x + 16, Y(v), c.ink2, { size: 10 });
      }
      const v = t.vario, up = v > 0;
      g.fillStyle = up ? c.good : c.b; g.globalAlpha = 0.8; g.fillRect(x + 1, Math.min(mid, Y(v)), 8, Math.abs(Y(v) - mid)); g.globalAlpha = 1;
      const n = Y(clamp(t.netto, -2, 2));
      g.beginPath(); g.moveTo(x + 5, n); g.lineTo(x + 10, n - 4); g.lineTo(x + 15, n); g.lineTo(x + 10, n + 4); g.closePath(); g.fillStyle = c.bg; g.fill(); g.strokeStyle = c.a; g.lineWidth = 1.6; g.stroke();
      text(g, signed(v, 2), x + 70, mid - 1, c.ink, { size: 15, weight: 650, align: 'right' });
      text(g, 'm/s', x + 70, mid + 13, c.ink2, { size: 10.5, align: 'right' });
    }
  }

  ///// The panes at the right

  const W = 274;
  // A round step of some `n` to the span: 1, 2 or 5 times a power of ten
  const round = (span, n) => { const e = 10 ** Math.floor(Math.log10(span / n)), q = span / n / e; return (q > 5 ? 10 : q > 2 ? 5 : q > 1 ? 2 : 1) * e; };
  const steps = (a, b, step) => { const out = []; for (let v = Math.ceil(a / step - 1e-6) * step; v <= b + 1e-6 * step; v += step) out.push(v); return out; };
  const places = step => Math.max(0, Math.ceil(-Math.log10(step) - 1e-9));
  // Axes in a box, with some `n` round steps each: { X, Y }
  function axes(g, c, box, xr, yr, [nx, ny], unit = '', xunit = '') {
    const X = v => box.x + (v - xr[0]) / (xr[1] - xr[0]) * box.w, Y = v => box.y + box.h - (v - yr[0]) / (yr[1] - yr[0]) * box.h, dx = nx && round(xr[1] - xr[0], nx), dy = round(yr[1] - yr[0], ny);
    if (nx) for (const v of steps(...xr, dx)) { stroke(g, [[X(v), box.y], [X(v), box.y + box.h]], c.rule, 0.7); if (!xunit || X(v) < box.x + box.w - 30) text(g, fix(v, places(dx)), X(v), box.y + box.h + 8, c.ink2, { size: 10.5, align: 'center' }); }
    text(g, xunit, box.x + box.w, box.y + box.h + 8, c.ink3, { size: 10, align: 'right' });
    for (const v of steps(...yr, dy)) { stroke(g, [[box.x, Y(v)], [box.x + box.w, Y(v)]], c.rule, 0.7); text(g, fix(v, places(dy)) + unit, box.x - 5, Math.max(6, Y(v)), c.ink2, { size: 10.5, align: 'right' }); }
    return { X, Y };
  }
  // The last seconds as a fading line of dots
  function trail(g, c, past, at) {
    const n = past.length, steps = 6;
    g.fillStyle = c.b;
    for (let s = 0; s < steps; s++) {
      g.beginPath();
      for (let k = Math.floor(n * s / steps); k < Math.floor(n * (s + 1) / steps); k++) { const [x, y] = at(past[k]); g.moveTo(x + 1.7, y); g.arc(x, y, 1.7, 0, 7); }
      g.globalAlpha = 0.08 + 0.5 * ((s + 1) / steps) ** 2; g.fill();
    }
    g.globalAlpha = 1;
  }
  // The track of the last three minutes for the map, in meters: by its age, whether the energy grew, and how fast, one path for each. Made anew as the log grows
  const AGES = 4, WIDTHS = 5;
  function track(S) {
    const { log, prefs: { ground } } = S, last = log[log.length - 1], was = S.track;
    if (was && was.last === last && was.ground === ground) return was;
    const past = S.recent(180), paths = Array.from({ length: 2 * AGES * WIDTHS }, () => null), at = p => (ground ? [p.x, p.y] : [p.x - p.blown_x, p.y - p.blown_y]);
    let before = -1;
    for (let k = 1; k < past.length; k++) {
      const v = past[k].vario, i = 2 * (WIDTHS * Math.floor(AGES * k / past.length) + Math.min(WIDTHS - 1, Math.floor(WIDTHS * Math.abs(v)))) + (v > 0), path = paths[i] || (paths[i] = new Path2D());
      if (i !== before) path.moveTo(...at(past[k - 1]));
      path.lineTo(...at(past[k]));
      before = i;
    }
    return (S.track = { last, ground, paths });
  }
  function arrow(g, [x, y], [u, v], color) {
    const far = Math.hypot(u - x, v - y), [a, b] = [(u - x) / far, (v - y) / far], r = Math.min(7, far);
    stroke(g, [[x, y], [u - a * r, v - b * r]], color, 2);
    g.beginPath(); g.moveTo(u, v); g.lineTo(u - r * a - 0.6 * r * b, v - r * b + 0.6 * r * a); g.lineTo(u - r * a + 0.6 * r * b, v - r * b - 0.6 * r * a); g.fillStyle = color; g.fill();
  }

  // Each with its name, whole and short; the heights that it can do with and would like [px]; and `now`, its one value, beside its name
  const PANES = [
    {
      id: 'energy', name: 'Energy rate', short: 'Energy', h: [70, 100],
      teaches: 'Energy height is the height that the airplane would reach if it traded all its speed for height. Drag takes from it all the time. Only the motor and rising air add to it.',
      now: t => `${signed(t.vario, 2)} m/s`,
      draw(g, c, w, h, t, S) {
        // The last minute
        const past = S.recent(60), e = past.map(p => p.energy), lo = Math.min(...e, t.energy), hi = Math.max(...e, t.energy), pad = Math.max(0.4, 0.1 * (hi - lo)), top = h - 46;
        const Y = v => top - 2 - (v - lo + pad) / (hi - lo + 2 * pad) * (top - 14);
        text(g, `Energy height ${signed(t.energy, 1)} m over the launch`, 10, 6, c.ink2, { size: 10.5 }); text(g, 'last minute', w - 10, 6, c.ink3, { size: 10, align: 'right' });
        if (past.length > 1) stroke(g, past.map(p => [10 + (w - 20) * (1 + (p.time - t.time) / 60), Y(p.energy)]), c.a, 1.8);
        // Who gives and who takes
        const zero = 142, px = 70 / S.scale('energy', Math.max(Math.abs(t.drain), t.push, Math.abs(t.netto), 0.25)), rows = [['Drag', -t.drain, c.b], ['Motor', t.push, c.plum], ['Air', t.netto, c.a]];
        rows.forEach(([name, v, color], k) => {
          const y = top + 8 + 14 * k, x = clamp(v * px, -70, 70);
          text(g, name, 10, y, c.ink2);
          g.fillStyle = color; g.fillRect(Math.min(zero, zero + x), y - 5, Math.max(1, Math.abs(x)), 10);
          text(g, `${signed(v, 2)} m/s`, w - 10, y, c.ink, { align: 'right' });
        });
        stroke(g, [[zero, top + 1], [zero, top + 43]], c.ink2, 1);
      },
    },
    {
      id: 'sink', name: 'Sink over airspeed', short: 'Sink', h: [100, 164],
      teaches: 'How fast the airplane sinks at each speed. The thin curve is for still air. Rising air lifts the whole curve, and sinking air lowers it: the thick curve is for the air that you are in, and the dot by it is your climb or sink without the motor. The number at the top is only the airplane’s own sink through the air. Above the zero line you climb. The dashed line starts at the wind’s speed and touches the thick curve at the best glide over the ground, which is faster in sinking air. The least sink here is about 0.22 m/s. At sea level it is 0.19: up here the thinner air adds some 9%, and in a calm morning the very smooth air adds 7%, as the flow over the wing stays laminar for longer and then separates.',
      now: t => `${fix(t.own_sink, 2)} m/s`,
      draw(g, c, w, h, t, S) {
        const k = t.known, box = { x: 34, y: 2, w: w - 44, h: h - 18 }, air = t.air || 0, past = S.recent(12), at = p => p.air - p.own_sink;
        const say = [[`Least sink ${fix(k.least.sink, 2)} at ${fix(k.least.V, 1)}`, c.good], k.go ? [`Best glide at ${fix(k.go.V, 1)}${Math.abs(k.go.wind) > 0.2 ? `, ${k.go.wind > 0 ? 'headwind' : 'tailwind'} ${fix(Math.abs(k.go.wind), 1)}` : ''}`, c.ink2] : [k.rises ? 'This air carries it' : 'No headway into this wind', c.ink2]];
        if (k.banked) say.unshift(k.banked.curve ? [`Dashed: in ${k.banked.bank}° of bank`, c.plum] : [`${k.banked.bank}° of bank: too steep to hold`, c.bad]);
        const clear = 1 - (10 + 12 * say.length) / box.h; // The share of the height over these words, in which the curve begins
        const { X, Y } = axes(g, c, box, S.reach('sink x', [Math.min(0.85 * k.stall, 1.9), Math.max(4.6, 1.95 * k.stall)], [t.airspeed, ...past.map(p => p.airspeed)], [0, 14]),
          S.reach('sink y', [-0.6, 0], [air - t.own_sink, air - k.least.sink, (air - k.least.sink) / clear, ...past.map(at)], [-5, 5]), [4, 4], '', 'm/s');
        const curve = (rows, up) => rows.map(p => [X(p.V), Y(up - p.sink)]), moved = Math.abs(air) > 0.04;
        inside(g, box.x, box.y, box.w + 6, box.h, () => {
          stroke(g, [[box.x, Y(0)], [box.x + box.w, Y(0)]], c.ink2, 1);
          if (moved) { // What the air does to the curve
            g.beginPath(); [...curve(k.curve, 0), ...curve(k.curve, air).reverse()].forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
            g.fillStyle = c.a; g.globalAlpha = 0.13; g.fill(); g.globalAlpha = 0.6; stroke(g, curve(k.curve, 0), c.a, 1.1); g.globalAlpha = 1;
          }
          stroke(g, curve(k.curve, air), c.a, 2);
          if (k.banked && k.banked.curve) stroke(g, curve(k.banked.curve, air), c.plum, 1.6, [4, 3]);
          const best = k.go; // With the wind along the path, and in this air
          if (best) {
            stroke(g, [[X(best.wind), Y(0)], [X(2 * best.V - best.wind), Y(2 * (air - best.sink))]], c.ink2, 1, [5, 4]);
            dot(g, X(best.V), Y(air - best.sink), 3.2, c.ink2);
          }
          dot(g, X(k.least.V), Y(air - k.least.sink), 3.2, c.good);
          trail(g, c, past, p => [X(p.airspeed), Y(at(p))]);
        });
        const x = clamp(X(t.airspeed), box.x, box.x + box.w), y = clamp(Y(air - t.own_sink), box.y, box.y + box.h), from = clamp(Y(-t.own_sink), box.y, box.y + box.h);
        if (moved && Math.abs(y - from) > 9) {
          arrow(g, [x, from], [x, y + Math.sign(from - y) * 5], c.a);
          const left = x > box.x + box.w - 70;
          text(g, `air ${signed(air, 2)}`, x + (left ? -7 : 7), (from + y) / 2, c.a, { size: 10.5, weight: 600, align: left ? 'right' : 'left', over: c.bg });
        }
        dot(g, x, y, 5, c.b, c.bg);
        say.reverse().forEach(([s, color], i) => text(g, s, box.x + 4, box.y + box.h - 7 - 12 * i, color, { size: 10.5, over: c.bg }));
      },
    },
    {
      id: 'lift', name: 'Lift over drag', short: 'Lift/drag', h: [106, 164],
      teaches: 'Lift divided by drag is the glide ratio: the dashed line marks the best one. In slow flight most of the drag comes from making lift (induced), in fast flight from the wing’s section (profile).',
      now: t => fix(clamp(t.lift_to_drag, -99, 99), 1),
      draw(g, c, w, h, t, S) {
        const k = t.known, box = { x: 34, y: 2, w: w - 44, h: h - 46 }, past = S.recent(12);
        const { X, Y } = axes(g, c, box, S.reach('lift x', [0, 0.12], [t.cd, ...past.map(q => q.cd)], [0, 1.5]), S.reach('lift y', [-0.1, 1.3], [t.cl, ...past.map(q => q.cl)], [-1.5, 2.5]), [4, 3]);
        text(g, 'drag coefficient', box.x + box.w, box.y + box.h - 7, c.ink3, { size: 10, align: 'right' });
        inside(g, box.x, box.y, box.w, box.h, () => {
          const p = k.curve.filter(q => q.CD);
          if (p.length) {
            stroke(g, p.map(q => [X(q.CD), Y(q.CL)]), c.a, 2);
            const best = p.reduce((a, q) => (q.CL / q.CD > a.CL / a.CD ? q : a)), per = best.CD / best.CL;
            stroke(g, [[X(0), Y(0)], [X(3 * per), Y(3)]], c.ink2, 1, [5, 4]);
            const x = Math.max(X(0.95 * per) - 5, box.x + 52), y = Y(0.95);
            text(g, `best ${fix(k.best, 1)}`, x, y, c.ink2, { size: 10.5, align: 'right', over: c.bg });
            if (y > box.y + 20 || x > box.x + 130) text(g, 'lift coefficient', box.x + 4, box.y + 7, c.ink3, { size: 10 });
          }
          trail(g, c, past, q => [X(q.cd), Y(q.cl)]);
        });
        dot(g, clamp(X(t.cd), box.x, box.x + box.w), clamp(Y(t.cl), box.y, box.y + box.h), 5, c.b, c.bg);
        // What the drag is made of
        const parts = [['Profile', t.cd_wing_profile, c.a], ['Induced', t.cd_induced, c.plum], ['Tail', t.cd_tail, c.good], ['Body', t.cd_body, c.context]], sum = t.phase === 1 ? parts.reduce((s, q) => s + Math.max(0, q[1]), 0) : 0; // On the ground it says nothing
        let x = 10;
        parts.forEach(([name, v, color], i) => {
          const wide = sum > 0 ? Math.max(0, v) / sum * (w - 20) : 0, at = [10, 82, 157, 212][i];
          g.fillStyle = color; g.fillRect(x, h - 25, Math.max(0, wide - 1), 8); x += wide;
          dot(g, at + 3, h - 8, 3, color); text(g, `${name}${sum > 0 ? ` ${fix(100 * Math.max(0, v) / sum, 0)}%` : ''}`, at + 9, h - 8, c.ink2, { size: 10.5 });
        });
      },
    },
    {
      id: 'span', name: 'Along the span', short: 'Span', h: [66, 100],
      teaches: 'Seen from behind. Blue: the angle of attack along the wing. Red: the angle at which each part stalls. In a turn the inner wing flies slower. The side that reaches the red line first will drop.',
      now: t => `${fix(t.alpha, 1)}°`,
      draw(g, c, w, h, t) {
        const box = { x: 30, y: 2, w: w - 40, h: h - 18 }, s = t.span;
        const { X, Y } = axes(g, c, box, [-1, 1], [-4, 16], [0, 4], '°');
        text(g, 'left tip', box.x, box.y + box.h + 8, c.ink2, { size: 10.5 }); text(g, 'right tip', box.x + box.w, box.y + box.h + 8, c.ink2, { size: 10.5, align: 'right' }); text(g, 'pod', X(0), box.y + box.h + 8, c.ink2, { size: 10.5, align: 'center' });
        if (!s) return;
        inside(g, box.x, box.y, box.w, box.h, () => {
          stroke(g, s.map(q => [X(q.y), Y(q.stall)]), c.bad, 1.4, [4, 3]);
          stroke(g, s.map(q => [X(q.y), Y(q.alpha)]), c.a, 2);
          for (const q of s) if (q.alpha > q.stall) dot(g, X(q.y), Y(clamp(q.alpha, -4, 16)), 2.6, c.bad);
        });
        const near = s.reduce((a, q) => (q.stall - q.alpha < a.stall - a.alpha ? q : a));
        text(g, `${near.alpha > near.stall ? `Stalled by ${fix(near.alpha - near.stall, 0)}°` : `${fix(near.stall - near.alpha, 1)}° below the stall`} ${Math.abs(near.y) < 0.15 ? 'at the middle' : `on the ${near.y < 0 ? 'left' : 'right'}, ${fix(100 * Math.abs(near.y), 0)}% out`}`, box.x + 3, 8, near.alpha > near.stall ? c.bad : c.ink, { size: 10.5, over: c.bg });
      },
    },
    {
      id: 'wing', name: 'Load on the wing', short: 'Load', h: [50, 78],
      teaches: 'The wing’s bend, to scale, seen from the front, and how much of the spar’s strength it uses, up to the red mark: below zero it is bent down. The possible load grows with the square of the speed: pull gently when you are fast.',
      now: t => `${fix(100 * t.bending_share, 0)}%`,
      draw(g, c, w, h, t) {
        const mid = w / 2, y = h - 22, half = mid - 16, px = half / 0.745, rise = Math.tan((t.known.dihedral || 0) * DEG);
        const side = (sign, tip) => Array.from({ length: 13 }, (_, k) => { const s = k / 12; return [mid + sign * half * s, y - px * (rise * 0.745 * s + tip * s * s * (3 - s) / 2)]; });
        stroke(g, [...side(1, 0).slice(0).reverse(), ...side(-1, 0)], c.rule, 1.4);
        stroke(g, [...side(1, t.tip_left).reverse(), ...side(-1, t.tip_right)], c.ink, 2.6); // From ahead, its left is at the right
        dot(g, mid, y + 2, 3.5, c.ink);
        text(g, `${fix(t.load_factor, 2)} g, tips ${signed(500 * (t.tip_left + t.tip_right), 0)} mm`, mid, 7, c.ink2, { size: 10.5, align: 'center' });
        const load = Math.abs(t.bending_share), share = clamp(load, 0, 1.2) / 1.2, limit = 10 + (w - 20) / 1.2;
        g.fillStyle = c.rule; g.fillRect(10, h - 12, w - 20, 7); g.fillStyle = load > 0.8 ? c.bad : c.a; g.fillRect(10, h - 12, (w - 20) * share, 7);
        stroke(g, [[limit, h - 15], [limit, h - 2]], c.bad, 1.6);
      },
    },
    {
      id: 'motor', name: 'Motor and battery', short: 'Battery', h: [60, 60],
      teaches: 'What the motor draws from the battery, and how much is left. The voltage sags under load. A full battery climbs faster than the Performance tab says, which counts with its mean voltage. Keep the last tenth for the landing.',
      now: t => `${fix(100 * t.charge_left, 0)}%`,
      draw(g, c, w, h, t) {
        g.fillStyle = c.rule; g.fillRect(10, 2, w - 20, 7); g.fillStyle = t.charge_left < 0.15 ? c.bad : c.good; g.fillRect(10, 2, (w - 20) * clamp(t.charge_left, 0, 1), 7);
        [['Throttle', `${fix(100 * t.throttle, 0)}%`], ['Speed', `${fix(t.rpm, 0)} rpm`], ['Thrust', `${fix(1000 * t.thrust / 9.80665, 0)} g`], ['Voltage', `${fix(t.voltage, 2)} V`], ['Current', `${fix(t.current, 2)} A`], ['Power', `${fix(t.power, 1)} W`]].forEach(([n, v], k) => {
          const x = 10 + (k % 3) * 88, y = 16 + Math.floor(k / 3) * 24;
          text(g, n, x, y, c.ink2, { size: 10.5 }); text(g, v, x, y + 11.5, c.ink, { size: 12.5, weight: 600 });
        });
      },
    },
    {
      id: 'map', name: 'Map', short: 'Map', each: true, h: [104, 210],
      teaches: 'The flight seen from above, north up, with the airplane in the middle: orange where it gained energy, blue where it lost energy, and wider where that went faster. To center a thermal, move the circle toward the wide orange part. “Air” draws the track in the air, as if there were no wind, so that a circle stays a circle: thermals drift with the wind too. “Ground” draws it over the ground. “Auto” zooms to the last 20 seconds of the flight. The wheel, − and + set a zoom of your own.',
      now: t => `${fix(t.distance, 0)} m away`,
      draw(g, c, w, h, t, S) {
        const px = Math.min(w, h) / 2 / S.mapped(t), X = x => w / 2 + (x - t.x) * px, Y = y => h / 2 - (y - t.y) * px, step = round(w / px, 5);
        for (const v of steps(t.x - w / 2 / px, t.x + w / 2 / px, step)) stroke(g, [[X(v), 0], [X(v), h]], c.rule, 0.6);
        for (const v of steps(t.y - h / 2 / px, t.y + h / 2 / px, step)) stroke(g, [[0, Y(v)], [w, Y(v)]], c.rule, 0.6);
        g.save(); g.lineCap = g.lineJoin = 'round';
        g.transform(px, 0, 0, -px, w / 2 + (S.prefs.ground ? -t.x : t.blown_x - t.x) * px, h / 2 - (S.prefs.ground ? -t.y : t.blown_y - t.y) * px);
        track(S).paths.forEach((path, i) => {
          if (!path) return;
          const k = i >> 1, age = Math.floor(k / WIDTHS);
          g.globalAlpha = 0.25 + 0.75 * ((age + 1) / AGES) ** 2; g.strokeStyle = i % 2 ? c.b : c.a; g.lineWidth = (1.4 + 4 * (k % WIDTHS) / WIDTHS) / px;
          g.stroke(path);
        });
        back(g);
        // A place: itself, or where it lies and how far, if it is off the map
        const place = (x, y, name, color, shape) => {
          const dx = X(x) - w / 2, dy = Y(y) - h / 2, out = Math.max(Math.abs(dx) / (w / 2 - 7), Math.abs(dy) / (h / 2 - (dy > 0 ? 20 : 7)));
          if (out <= 1) return shape(X(x), Y(y));
          const [u, v] = [w / 2 + dx / out, h / 2 + dy / out], a = Math.atan2(dy, dx), left = dx < 0;
          arrow(g, [u - 9 * Math.cos(a), v - 9 * Math.sin(a)], [u + 4 * Math.cos(a), v + 4 * Math.sin(a)], color);
          text(g, `${name} ${fix(Math.hypot(x - t.x, y - t.y), 0)} m`, clamp(u + (left ? 14 : -14), 10, w - 10), clamp(v + (Math.abs(dy) * w > Math.abs(dx) * h ? -15 * Math.sign(dy) : 0), 30, h - 30), color, { size: 10.5, align: left ? 'left' : 'right' });
        };
        place(0, 0, 'launch', c.ink, (x, y) => { stroke(g, [[x - 6, y], [x + 6, y]], c.ink, 1.5); stroke(g, [[x, y - 6], [x, y + 6]], c.ink, 1.5); });
        if (S.target) place(S.target.x, S.target.y, 'ring', c.good, (x, y) => { g.beginPath(); g.arc(x, y, Math.max(3, S.target.r * px), 0, 7); g.strokeStyle = c.good; g.lineWidth = 1.6; g.stroke(); });
        g.save(); g.translate(w / 2, h / 2); g.rotate(t.heading * DEG); g.beginPath(); g.moveTo(0, -8); g.lineTo(5, 6); g.lineTo(0, 3); g.lineTo(-5, 6); g.closePath(); g.fillStyle = c.ink; g.fill(); g.strokeStyle = c.bg; g.lineWidth = 1; g.stroke(); back(g);
        text(g, 'N', w - 12, 10, c.ink, { weight: 700, align: 'center' });
        stroke(g, [[10, h - 8], [10 + step * px, h - 8]], c.ink, 2); text(g, `${fix(step, places(step))} m`, 15 + step * px, h - 8, c.ink2, { size: 10.5 });
      },
    },
  ];

  return { Pfd, PANES, PANE_WIDTH: W, Canvas, colors, fix, signed, clamp, draw: { text, stroke, dot, inside } };
})());
// What a pilot would hear, made by Web Audio from noise and tones: no recordings. Everything of the airplane goes through a delay of
// its distance over the speed of sound, which brings the Doppler shift with it.
'use strict';
(window.FeatherParts = window.FeatherParts || {}).Sound = (function () {
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), C = 340;
  const rnd = (a, b) => a + Math.random() * (b - a);

  class Sound {
    constructor() { this.on = this.wanted = false; this.vario = true; this.volume = 0.8; }

    // A browser that has seen no click or key yet lets it wait for one: then asked again
    async start() {
      if (!this.ctx) this.build();
      this.wanted = true;
      await this.ctx.resume();
      if (!this.wanted || !this.ctx) return;
      this.on = true;
      this.master.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.1);
    }
    stop() {
      this.on = this.wanted = false;
      if (!this.ctx) return;
      this.master.gain.setTargetAtTime(0, this.ctx.currentTime, 0.03);
      setTimeout(() => { if (!this.on && this.ctx) this.ctx.suspend(); }, 250);
    }
    close() { if (this.ctx) this.ctx.close(); this.ctx = null; this.on = this.wanted = false; }

    build() {
      const x = this.ctx = new AudioContext({ latencyHint: 'interactive' });
      const gain = (v, to) => { const g = x.createGain(); g.gain.value = v; if (to) g.connect(to); return g; };
      const filter = (type, f, q, to) => { const b = x.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; b.connect(to); return b; };
      const limit = x.createDynamicsCompressor();
      limit.threshold.value = -10; limit.connect(x.destination);
      this.master = gain(0, limit);
      // Noise: white, and with less of the high (each octave as strong as the next)
      const white = x.createBuffer(1, 5 * x.sampleRate, x.sampleRate), pink = x.createBuffer(1, 7 * x.sampleRate, x.sampleRate);
      const w = white.getChannelData(0), p = pink.getChannelData(0);
      for (let k = 0; k < w.length; k++) w[k] = 2 * Math.random() - 1;
      for (let k = 0, a = 0, b = 0, c = 0; k < p.length; k++) { const n = 2 * Math.random() - 1; a = 0.99765 * a + n * 0.099046; b = 0.963 * b + n * 0.2965164; c = 0.57 * c + n * 1.0526913; p[k] = 0.2 * (a + b + c + n * 0.1848); }
      const loop = (buffer, to, rate = 1) => { const s = x.createBufferSource(); s.buffer = buffer; s.loop = true; s.playbackRate.value = rate; s.connect(to); s.start(0, Math.random() * buffer.duration); return s; };
      this.white = white;

      // The valley answers: two seconds of fading noise between the cliffs
      const echo = x.createBuffer(2, 2.6 * x.sampleRate, x.sampleRate);
      for (let ch = 0; ch < 2; ch++) { const e = echo.getChannelData(ch); let low = 0; for (let k = 0; k < e.length; k++) { const t = k / x.sampleRate; low += 0.25 * ((2 * Math.random() - 1) - low); e[k] = low * Math.exp(-t / 0.6) * (t < 0.12 ? 0.15 : 1); } }
      this.valley = x.createConvolver(); this.valley.buffer = echo; this.valley.connect(gain(0.5, this.master));

      // The airplane's own bus
      this.pan = x.createStereoPanner(); this.pan.connect(this.master);
      this.far = filter('lowpass', 16000, 0.3, this.pan); // The air swallows the high notes over a distance
      this.delay = x.createDelay(4); this.delay.connect(this.far);
      this.craft = gain(1, this.delay);
      // Air over the wing: a hiss about a pitch that goes with the speed; separated flow rumbles lower
      this.hiss = gain(0, this.craft); this.hissAt = filter('bandpass', 900, 0.7, this.hiss); loop(white, this.hissAt);
      this.rumble = gain(0, this.craft); this.rumbleAt = filter('bandpass', 160, 0.9, this.rumble); loop(pink, this.rumbleAt);
      // The film between the ribs flutters: noise in bursts, some 38 a second
      this.film = gain(0, this.craft); const shake = gain(0.5, this.film); this.flap = x.createOscillator(); this.flap.type = 'triangle'; this.flap.frequency.value = 38; this.flap.connect(shake.gain); this.flap.start(); loop(white, filter('bandpass', 2300, 0.8, shake));
      // Propeller: two blades, their passing and its harmonics, and the noise they shed; the motor: its magnets over its teeth
      this.prop = gain(0, this.craft); const soft = filter('lowpass', 1800, 0.4, this.prop);
      this.blades = x.createOscillator(); this.blades.setPeriodicWave(x.createPeriodicWave(new Float32Array(9), new Float32Array([0, 1, 0.62, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07]))); this.blades.connect(soft); this.blades.start();
      this.shed = gain(0, this.craft); this.shedAt = filter('bandpass', 1500, 0.6, this.shed); loop(white, this.shedAt);
      this.whine = gain(0, this.craft); this.magnets = x.createOscillator(); this.magnets.type = 'triangle'; this.magnets.connect(this.whine); this.magnets.start();

      // The listener's own: wind in the ears, and in the grass
      this.ears = gain(0, this.master); this.earsAt = filter('lowpass', 260, 0.5, this.ears); loop(pink, this.earsAt, 0.8);
      this.grass = gain(0, this.master); loop(white, filter('highpass', 2600, 0.3, filter('lowpass', 7500, 0.3, this.grass)));
      // Crickets of the meadow, by day in summer
      this.crickets = gain(0, this.master); const chirp = gain(0.5, this.crickets), beat = x.createOscillator(); beat.frequency.value = 17; beat.type = 'square'; beat.connect(chirp.gain); beat.start(); loop(white, filter('bandpass', 7200, 14, chirp));

      // The variometer: a tone that beeps in lift and drones in strong sink
      this.beeps = gain(0, this.master); this.tone = x.createOscillator(); this.tone.type = 'triangle'; this.tone.connect(this.beeps); this.tone.start();
      this.nextBeep = this.nextBell = this.nextBird = 0;
    }

    // One struck bell of a cow: the partials of a bent sheet of steel
    bell(at, f, loud, pan) {
      const x = this.ctx, out = x.createGain(), side = x.createStereoPanner();
      side.pan.value = pan; out.gain.value = loud; out.connect(side); side.connect(this.master); side.connect(this.valley);
      for (const [r, a, t] of [[1, 1, 0.5], [1.48, 0.6, 0.35], [2.09, 0.55, 0.3], [2.71, 0.3, 0.2], [3.92, 0.22, 0.12]]) {
        const o = x.createOscillator(), g = x.createGain();
        o.frequency.value = f * r; g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(a * 0.3, at + 0.003); g.gain.exponentialRampToValueAtTime(1e-4, at + t);
        o.connect(g); g.connect(out); o.start(at); o.stop(at + t + 0.05);
      }
    }
    // A bird's phrase: short whistles that sweep
    bird(at, loud, pan) {
      const x = this.ctx, out = x.createGain(), side = x.createStereoPanner(), base = rnd(2600, 4600), n = 2 + Math.floor(rnd(0, 7)), gap = rnd(0.07, 0.19), sweep = rnd(-0.3, 0.35);
      side.pan.value = pan; out.gain.value = loud; out.connect(side); side.connect(this.master); side.connect(this.valley);
      for (let k = 0; k < n; k++) {
        const t = at + k * gap, o = x.createOscillator(), g = x.createGain(), f = base * rnd(0.9, 1.12), long = gap * rnd(0.45, 0.85);
        o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(f * (1 + sweep), t + long);
        g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.25, t + 0.012); g.gain.linearRampToValueAtTime(0, t + long);
        o.connect(g); g.connect(out); o.start(t); o.stop(t + long + 0.02);
      }
    }
    // A knock: the airplane on the grass, or balsa that breaks
    knock(kind, loud = 1) {
      if (!this.on) return;
      const x = this.ctx, at = x.currentTime;
      const burst = (f, q, long, a, when = 0) => { const s = x.createBufferSource(), b = x.createBiquadFilter(), g = x.createGain(); s.buffer = this.white; b.type = 'bandpass'; b.frequency.value = f; b.Q.value = q; g.gain.setValueAtTime(a * loud, at + when); g.gain.exponentialRampToValueAtTime(1e-4, at + when + long); s.connect(b); b.connect(g); g.connect(this.craft); s.start(at + when, Math.random() * 4); s.stop(at + when + long); };
      if (kind === 'crack') { for (const [when, a] of [[0, 1], [0.018, 0.7], [0.05, 0.4]]) burst(rnd(1400, 2600), 1.4, 0.07, 2.4 * a, when); burst(320, 1.2, 0.2, 1.6); }
      else { burst(140, 1, 0.16, 1.5); burst(3200, 0.5, 0.35, 0.5, 0.01); } // The pod, then the grass along it
    }

    // `t`: the flight's moment; `ear`: { x, y, z, vx, vy, vz, right: [x, y, z] }; `view`; `running`: time passes
    update(t, ear, view, running) {
      if (!this.on) return;
      const x = this.ctx, now = x.currentTime, to = (param, v, slow = 0.06) => param.setTargetAtTime(v, now, slow);
      const d = [t.x - ear.x, t.y - ear.y, t.z - ear.z], far = Math.hypot(...d), aboard = view === 'onboard', live = running ? 1 : 0;
      const near = 1 / Math.max(0.9, far); // Pressure falls as the distance
      to(this.delay.delayTime, clamp(far / C, 0, 3.9), 0.08);
      to(this.pan.pan, far > 0.3 ? clamp((d[0] * ear.right[0] + d[1] * ear.right[1] + d[2] * ear.right[2]) / far, -1, 1) * 0.85 : 0);
      to(this.far.frequency, clamp(16000 / (1 + far / 60), 1500, 16000));
      const V = t.phase === 1 ? t.airspeed : 0, stalled = clamp(t.stalled_left + t.stalled_right - 0.7, 0, 1), over = clamp(t.alpha / 9, 0, 2);
      to(this.hiss.gain, live * near * 0.03 * V ** 2.2 * (1 + 0.4 * over)); to(this.hissAt.frequency, 320 + 330 * V);
      to(this.rumble.gain, live * near * (0.02 + 0.5 * stalled) * V * 0.35); to(this.rumbleAt.frequency, 70 + 38 * V);
      to(this.film.gain, live * near * clamp(0.0016 * V ** 2.4 * (0.25 + stalled + clamp(V - 3.6, 0, 3)), 0, 0.6)); to(this.flap.frequency, 24 + 5 * V);
      const n = Math.max(0, t.rpm) / 60, r = Math.max(0, t.rpm) / 6000, load = clamp(t.thrust / 0.4, 0, 1.5);
      to(this.blades.frequency, Math.max(1, 2 * n), 0.03); to(this.prop.gain, live * near * 0.5 * r ** 2.4 * (0.4 + load));
      to(this.shedAt.frequency, 500 + 1500 * r); to(this.shed.gain, live * near * 0.28 * r ** 2.6 * (0.3 + load));
      to(this.magnets.frequency, clamp(7 * n, 1, 9000), 0.03); to(this.whine.gain, live * near * 0.05 * Math.min(1, r) * (0.4 + load));

      const riding = view === 'pilot' ? 0 : aboard ? 0.55 : 0.25, high = Math.max(0, ear.z - (t.z - t.height));
      const breeze = Math.hypot(t.wind_x - riding * ear.vx, t.wind_y - riding * ear.vy, t.wind_z) * (view === 'pilot' ? 0.75 : 1), gust = 0.75 + 0.25 * Math.sin(now * 0.7) + 0.2 * Math.sin(now * 1.9 + 1);
      to(this.ears.gain, live * clamp(0.016 * breeze ** 1.8 * gust, 0, 0.8), 0.25); to(this.earsAt.frequency, 140 + 60 * breeze, 0.25);
      to(this.grass.gain, live * clamp(0.0035 * Math.hypot(t.wind_x, t.wind_y) ** 1.6 * gust, 0, 0.12) / (1 + high / 6), 0.25);
      const hour = t.hour, sunny = clamp(Math.min(hour - 9, 20 - hour), 0, 1);
      to(this.crickets.gain, live * 0.018 * sunny / (1 + high / 9), 0.5);

      if (!running) { to(this.beeps.gain, 0, 0.02); return; }
      const v = t.vario;
      if (this.vario && t.phase === 1 && v > 0.04) { // Higher and quicker the stronger the climb
        if (now >= this.nextBeep) {
          const every = 0.62 / (1 + 2.6 * Math.min(v, 2)), f = 520 * 2 ** Math.min(v * 0.9, 1.9);
          this.tone.frequency.setValueAtTime(f, now); this.tone.frequency.linearRampToValueAtTime(f * 1.05, now + every / 2);
          this.beeps.gain.cancelScheduledValues(now); this.beeps.gain.setValueAtTime(0, now); this.beeps.gain.linearRampToValueAtTime(0.07, now + 0.012); this.beeps.gain.setValueAtTime(0.07, now + 0.5 * every); this.beeps.gain.linearRampToValueAtTime(0, now + 0.5 * every + 0.02);
          this.nextBeep = now + every;
        }
      } else if (this.vario && t.phase === 1 && v < -0.6) { to(this.tone.frequency, 330 + 120 * Math.max(v, -2)); to(this.beeps.gain, 0.03, 0.05); this.nextBeep = 0; }
      else if (now > this.nextBeep) to(this.beeps.gain, 0, 0.03);

      if (now > this.nextBell) { // A herd down the valley: each cow has her own bell
        const n = 1 + Math.floor(rnd(0, 4)), f = [523, 610, 688, 742, 851][Math.floor(rnd(0, 5))];
        for (let k = 0, at = now + 0.05; k < n; k++, at += rnd(0.22, 0.7)) this.bell(at, f * rnd(0.997, 1.003), rnd(0.012, 0.045), rnd(-0.9, 0.4));
        this.nextBell = now + rnd(0.5, hour > 5 && hour < 21 ? 4 : 14);
      }
      if (now > this.nextBird) {
        const dawn = Math.exp(-(((hour - 5.6) / 1.5) ** 2)), dusk = 0.6 * Math.exp(-(((hour - 20.3) / 1) ** 2)), day = hour > 5 && hour < 20.5 ? 0.12 : 0;
        const busy = Math.min(1, dawn + dusk + day);
        if (busy > 0.02) this.bird(now + 0.05, rnd(0.02, 0.09) * (0.4 + busy) / (1 + high / 80), rnd(-1, 1));
        this.nextBird = now + rnd(0.2, 1) / Math.max(0.06, busy);
      }
    }
  }
  return Sound;
})();
// The lessons, in a flight school's order. A lesson sets the day and the start, says each moment what to do (`hint`), knows when it is
// over (`over`), and judges by numbers (`judge`: rows of [what, yours, asked, good]). `s` is the flight: s.log, ten moments a second;
// s.known, the airplane's own curve at this density; s.m, the lesson's own notes, new with each try. `help`: the only help with the sticks that it can be
// flown with, and `why`. `least`: trimmed for least sink, and not for wind and the motor. `again`: what changes once it has been passed. flight.js runs them.
'use strict';
(window.FeatherParts = window.FeatherParts || {}).LESSONS = (function () {
  const { fix, clamp } = window.FeatherParts;
  const mean = (q, k) => (q.length ? q.reduce((s, p) => s + p[k], 0) / q.length : NaN);
  const down = t => t.phase >= 2;
  const most = (q, k) => q.reduce((s, p) => Math.max(s, Math.abs(p[k])), 0);
  const CALM = { hour: 6.5, wind_speed: 0, turbulence: 0, thermals: 0 };
  const m1 = v => `${fix(v, 1)} m`, ms = v => `${fix(v, 2)} m/s`, s0 = v => `${fix(v, 0)} s`, deg = v => `${fix(v, 0)}°`;
  // The hint for a speed that should be held
  const speed = (t, want, within) => (t.airspeed < want - within ? 'Too slow: stick a little forward (↑).' : t.airspeed > want + within ? 'Too fast: stick a little back (↓).' : null);
  // How long all of it was right, without a break: for lessons that ask to hold something
  const held = (s, t, good) => { s.m.held = good ? (s.m.held || 0) + (t.time - (s.m.last ?? t.time)) : 0; s.m.last = t.time; s.m.best = Math.max(s.m.best || 0, s.m.held); return s.m.held; };

  return [
    {
      id: 'glide', name: 'First glide', aim: 'Launch Feather level, and let it glide straight ahead until it lands.',
      watch: 'The airspeed. A good launch is just as fast as the airplane glides.', weather: CALM, start: { height: 1.8, pitch: -3 }, least: true, view: 'pilot', last: 40,
      hint: (t, s) => (t.time < 1.5 ? 'Hands off: let it find its speed.' : Math.abs(t.bank) > 12 ? `It leans ${t.bank > 0 ? 'right: a touch of left (←)' : 'left: a touch of right (→)'}.` : speed(t, s.known.least.V, 0.35) || 'Good. Small corrections, then let go again.'),
      over: t => down(t),
      judge: (s, t) => {
        const far = Math.hypot(t.x, t.y), air = s.log.filter(p => p.phase === 1), lean = most(air.slice(5), 'bank');
        return [['Glided', m1(far), 'at least 14 m', far >= 14], ['Steepest bank', deg(lean), 'under 20°', lean < 20], ['In the air', s0(t.time), '', true]];
      },
    },
    {
      id: 'speed', name: 'Speed and least sink', aim: 'Hold the speed of least sink for 20 seconds.',
      watch: 'The S on the airspeed scale, and the orange dot on “Sink over airspeed”. The stick sets the speed: back is slower. After each change, wait for the speed to settle.', weather: CALM, start: { height: 45 }, least: true, view: 'chase', last: 150, open: ['sink'],
      hint: (t, s) => speed(t, s.known.least.V, 0.18) || `Good. Hold it: ${fix(20 - (s.m.held || 0), 0)} s more.`,
      step: (t, s) => clamp(held(s, t, Math.abs(t.airspeed - s.known.least.V) < 0.2) / 20, 0, 1),
      over: (t, s) => s.m.held >= 20 || down(t),
      judge: s => { const p = s.log.slice(-200), sink = mean(p, 'own_sink'), best = s.known.least.sink; return [['Held for', s0(s.m.best || 0), '20 s', s.m.best >= 20], ['Mean sink in it', ms(sink), `under ${ms(1.25 * best)}`, sink < 1.25 * best]]; },
    },
    {
      id: 'wind', name: 'Best glide into the wind', aim: 'Use 20 m of height to glide as far as you can into the wind.',
      watch: 'The dashed line on “Sink over airspeed”. In a headwind it touches the curve at a higher speed: fly at that speed.', weather: { hour: 7.5, wind_speed: 1.4, turbulence: 0.3, thermals: 0 }, start: { height: 32 }, view: 'chase', last: 200, open: ['sink'],
      hint: (t, s) => {
        const into = Math.abs(((t.heading * Math.PI / 180 - Math.atan2(-t.wind_x, -t.wind_y) + 9 * Math.PI) % (2 * Math.PI)) - Math.PI) * 180 / Math.PI;
        return into > 25 ? 'Turn into the wind: the small arrow at the horizon should point down.' : (s.known.go && speed(t, s.known.go.V, 0.3)) || `Good. ${fix(20 - (s.log[0].above_launch - t.above_launch), 0)} m of height left.`;
      },
      step: (t, s) => clamp((s.log[0].above_launch - t.above_launch) / 20, 0, 1),
      over: (t, s) => s.log[0].above_launch - t.above_launch >= 20 || down(t),
      judge: (s, t) => {
        const a = s.log[0], wind = Math.max(0.05, mean(s.log, 'wind')), lost = Math.max(1, a.above_launch - t.above_launch), along = ((t.x - a.x) * -t.wind_x + (t.y - a.y) * -t.wind_y) / Math.max(0.05, Math.hypot(t.wind_x, t.wind_y));
        const could = Math.max(...s.known.curve.map(p => (p.V - wind) / p.sink));
        return [['Distance upwind', m1(along), '', true], ['Distance per meter of height', m1(along / lost), `at least ${m1(0.75 * could)}`, along / lost >= 0.75 * could], ['Best possible', m1(could), '', true]];
      },
    },
    {
      id: 'turns', name: 'Steady turns', aim: 'Circle twice at a steady bank of 20 to 30°, without losing more height than you must.',
      watch: 'The bank angle, and the airspeed: a turn needs a little more of it than straight flight.', weather: CALM, start: { height: 50 }, least: true, view: 'chase', last: 150, open: ['sink'],
      hint: (t, s) => { const b = Math.abs(t.bank); return b < 17 ? 'More bank: stick into the turn (→ or ←).' : b > 33 ? 'Less bank: stick out of the turn for a moment.' : speed(t, s.known.turn.least, 0.45) || `Steady: keep the stick there. ${fix(Math.max(0, 720 - Math.abs(s.m.turned || 0)) / 360, 1)} circles to go.`; },
      step: (t, s) => { const h = t.heading; if (s.m.was != null) { const d = ((h - s.m.was + 540) % 360) - 180; s.m.turned = Math.abs(t.bank) > 10 ? (s.m.turned || 0) + d : 0; } s.m.was = h; return clamp(Math.abs(s.m.turned || 0) / 720, 0, 1); },
      over: (t, s) => Math.abs(s.m.turned || 0) >= 720 || down(t),
      judge: (s, t) => {
        const p = s.log.filter(q => Math.abs(q.bank) > 10), b = mean(p.map(q => ({ b: Math.abs(q.bank) })), 'b'), off = Math.sqrt(mean(p.map(q => ({ d: (Math.abs(q.bank) - b) ** 2 })), 'd'));
        const sink = p.length > 1 ? (p[0].energy - t.energy) / (t.time - p[0].time) : NaN, best = s.known.least.sink * Math.cos(b * Math.PI / 180) ** -1.5;
        return [['Circles', fix(Math.abs(s.m.turned || 0) / 360, 1), '2', Math.abs(s.m.turned || 0) >= 715], ['Mean bank', `${deg(b)} ± ${deg(off)}`, '17 to 33°, within ± 6°', b > 17 && b < 33 && off < 6], ['Mean sink', ms(sink), `under ${ms(1.5 * best)}`, sink < 1.5 * best]];
      },
    },
    {
      id: 'stall', name: 'Stall and recovery', aim: 'Stall the wing three times, and recover each time with little height lost.', help: 1, why: '“Aided” prevents stalls, so this lesson uses “Damped”.',
      watch: 'The red part of the airspeed scale, and “Along the span”: where the blue line passes the red one, the wing is stalled.', weather: CALM, start: { height: 70 }, least: true, view: 'chase', last: 200, open: ['span'],
      hint: (t, s) => (s.m.in ? 'Stalled: stick forward (↑), level the wings, and let it gather speed.' : t.airspeed > 1.25 * s.known.stall ? `Pull the stick back slowly (↓), and keep pulling. ${s.m.falls ? `${s.m.falls.length} of 3 done.` : ''}` : 'Nearly there. Keep pulling (↓).'),
      step: (t, s) => {
        const m = s.m; m.falls = m.falls || [];
        const gone = t.stalled_left + t.stalled_right > 1.1; // Of 2: a part of the flow is always off at so small a size
        if (!m.in && gone) m.in = { from: t.energy, time: t.time };
        else if (m.in && !gone && t.airspeed > 1.05 * s.known.stall && t.time - m.in.time > 0.5) { m.falls.push(m.in.from - t.energy); m.in = null; }
        return m.falls.length / 3;
      },
      over: (t, s) => (s.m.falls || []).length >= 3 || down(t),
      judge: s => { const q = s.m.falls || [], worst = Math.max(...q, 0); return [['Stalls recovered', String(q.length), '3', q.length >= 3], ['Most height lost in one', m1(worst), 'under 1.5 m', q.length > 0 && worst < 1.5]]; },
    },
    {
      id: 'climb', name: 'Climb and glide', aim: 'Climb to 40 m with the motor, close the throttle, and settle into a glide.',
      watch: 'The nose rises as the motor starts: ease it down (↑). With “Aided” Feather climbs straight; otherwise it circles to the right, unless you hold the wings level (← →) and keep the stick a little forward. Level off before you close the throttle. Climb at 60%: only “Aided” holds full power.', weather: CALM, start: { height: 1.8, pitch: 5 }, view: 'chase', last: 150, open: ['motor', 'energy'],
      hint: (t, s) => (s.m.top ? (speed(t, s.trimmed, 0.9) || 'Good: let go of the stick. It finds its glide by itself.') : t.above_launch > 40 ? 'High enough: level the nose, and close the throttle.' : t.throttle < 0.5 ? 'Open the throttle: hold Space.' : t.airspeed < 2.2 ? 'Too steep: stick forward (↑).' : t.airspeed > 5.2 ? 'Too flat: stick back (↓).' : `Climbing. ${fix(40 - t.above_launch, 0)} m to go.`),
      step: (t, s) => { if (!s.m.top && t.above_launch > 38 && t.throttle < 0.05) s.m.top = { time: t.time, used: t.charge_used }; if (s.m.top) held(s, t, Math.abs(t.airspeed - s.trimmed) < 0.45); return s.m.top ? 0.7 + 0.03 * (s.m.held || 0) : clamp(0.7 * t.above_launch / 40, 0, 0.7); },
      over: (t, s) => s.m.held >= 10 || down(t),
      judge: s => { const p = s.log.filter(q => q.throttle > 0.3), v = p.length > 1 ? (p[p.length - 1].z - p[0].z) / (p[p.length - 1].time - p[0].time) : NaN; return [['Reached 40 m', s.m.top ? `after ${s0(s.m.top.time)}` : 'no', 'yes', !!s.m.top], ['Mean climb', ms(v), 'at least 0.5 m/s', v >= 0.5], ['Charge used', s.m.top ? `${fix(s.m.top.used, 1)} mAh` : '–', '', true], ['Steady glide after', s0(s.m.held || 0), '10 s', s.m.held >= 10]]; },
    },
    {
      id: 'thermal', name: 'Finding a thermal', aim: 'Gain 20 m in rising air, without the motor. The green mark on the heading scale leads you to it.', lift: true, guide: true,
      watch: 'The hollow mark beside “Energy rate”: it shows whether the air itself rises. When it goes up, wait two seconds and circle. While the lift grows, bank less; when it fades, bank more. Key R draws the air’s motion.', weather: { hour: 10.5, wind_speed: 0.5, turbulence: 0.5, thermals: 1 }, start: { height: 100 }, view: 'chase', last: 800, open: ['energy', 'map'],
      hint: (t, s) => { const p = s.recent(4), was = mean(p.slice(0, 15), 'netto'), now = mean(p.slice(-12), 'netto'), turns = Math.abs(t.bank) > 12; return t.throttle > 0.05 ? 'Without the motor: close the throttle.' : s.thermal && !(now > 0.3) ? 'Steer to the green mark on the heading scale: the air rises there.' : now > 0.12 && !turns ? 'Rising air: circle here.' : turns && now > was + 0.12 ? 'The lift grows: a little less bank.' : turns && now < was - 0.12 ? 'The lift fades: more bank, back to where it was strong.' : turns && now > 0.1 ? 'Good: keep circling.' : turns && now < -0.1 ? 'Sinking air: fly straight, and look elsewhere.' : 'Fly straight, and watch for rising air: over dry, sunny ground, and downwind of it.'; },
      step: (t, s) => { s.m.low = Math.min(s.m.low ?? t.energy, t.energy); if (t.throttle > 0.05) s.m.low = t.energy; s.m.gain = Math.max(s.m.gain || 0, t.energy - s.m.low); return clamp(s.m.gain / 20, 0, 1); },
      over: (t, s) => s.m.gain >= 20 || down(t),
      judge: s => [['Height gained', m1(s.m.gain || 0), '20 m', s.m.gain >= 20], ['Best 10 s', ms(s.log.length > 100 ? Math.max(...s.log.slice(100).map((p, k) => (p.energy - s.log[k].energy) / 10)) : NaN), '', true]],
    },
    {
      id: 'land', name: 'Landing on the spot', aim: 'Land within 10 m of the middle of the ring, into the wind, without the motor.',
      again: { aim: 'You have landed within 10 m. Now within 5 m of the middle of the ring.', target: 5 },
      watch: 'The green mark on the heading scale: it points to the ring. Compare your height with the distance left: Feather glides far, so come in low. Level off at knee height.', weather: { hour: 9, wind_speed: 1, turbulence: 0.4, thermals: 0 }, start: { height: 10, downwind: 70 }, view: 'chase', last: 150, target: 10, open: ['map'],
      hint: (t, s) => {
        const x = s.target.x - t.x, y = s.target.y - t.y, far = Math.max(0.5, Math.hypot(x, y)), g = s.known.glide, headwind = -(t.wind_x * x + t.wind_y * y) / far;
        const off = Math.abs(((Math.atan2(x, y) * 180 / Math.PI - t.heading + 540) % 360 + 360) % 360 - 180), reach = Math.max(0, t.height - 0.4) * Math.max(0.3, g.V - headwind) / g.sink; // [m] As far as it glides over the ground
        if (t.height < 1.2) return 'Level off, wings level, and let it settle.';
        if (off > 90 && far > 0.5 * s.target.r) return t.height > 4 ? 'You are past it: turn back.' : 'You are past it, and low: land straight ahead.';
        return reach > 1.15 * far + 4 ? 'Too high: make an S-turn, or fly faster.' : reach < 0.95 * far ? `Low: straight to the ring at ${fix(s.known.go ? s.known.go.V : g.V, 1)} m/s.` : 'Good. Keep the green mark in the middle.';
      },
      over: t => down(t) && t.ground_speed < 0.15,
      judge: (s, t) => {
        const off = Math.hypot(t.x - s.target.x, t.y - s.target.y), hit = s.log.findIndex(p => p.phase >= 2), p = s.log[Math.max(0, hit - 1)], v = p ? Math.hypot(p.vx, p.vy) : NaN; // The last moment in the air
        return [['From the middle', m1(off), `under ${s.target.r} m`, off <= s.target.r], ['Ground speed at touchdown', ms(v), 'under 3 m/s', v < 3], ['Airplane', t.phase === 3 ? `broken: ${s.sim.damage().replace(/ [\d.]+(, .*)?$/, '')}` : 'whole', 'whole', t.phase !== 3]];
      },
    },
    {
      id: 'soar', name: 'Soaring', aim: 'Stay up for five minutes from 100 m, without the motor. The green mark on the heading scale leads you to rising air.', lift: true, guide: true, minutes: 5,
      again: { aim: 'You have stayed up for five minutes. Now ten, without the motor, and without the green mark after the first thermal.', guide: false, minutes: 10, last: 620 },
      watch: 'The hollow mark beside “Energy rate”. In rising air, circle at the speed of least sink. In sinking air, fly faster until you are out of it.', weather: { hour: 10.5, wind_speed: 0.5, turbulence: 0.5, thermals: 1 }, start: { height: 100 }, view: 'chase', last: 320, open: ['energy', 'map'],
      hint: (t, s) => (t.throttle > 0.05 ? 'Without the motor: close the throttle.' : t.netto > 0.15 ? 'Rising air: circle, and stay in it.' : s.thermal ? 'Steer to the green mark on the heading scale: the air rises there.' : t.netto < -0.2 ? 'Sinking air: fly a little faster, and out of it.' : `${fix(Math.max(0, s.lesson.minutes - t.time / 60), 1)} minutes to go. In still air your height would last ${fix(Math.max(0, t.height) / s.known.least.sink / 60, 1)}.`),
      step: (t, s) => clamp(t.time / 60 / s.lesson.minutes, 0, 1),
      over: (t, s) => t.time >= 60 * s.lesson.minutes || down(t),
      judge: (s, t) => { const run = s.log.some(p => p.throttle > 0.05), asked = s.lesson.minutes; return [['In the air', `${fix(t.time / 60, 1)} min`, `${asked} min`, t.time >= 60 * asked], ['Motor', run ? 'used' : 'not used', 'not used', !run], ['Mean sink', ms((s.log[0].energy - t.energy) / t.time), '', true]]; },
    },
  ];
})();
// The simulator in its tab, once it is loaded: the canvas, the instruments over it, the sheets, and the lessons. It asks the module
// (sim/app/src/simulator.rs) for each picture and for the flight's numbers.
'use strict';
window.FeatherSimulator = (function () {
  const { Controls, Pfd, PANES, PANE_WIDTH, Canvas, colors, fix, signed, clamp, Sound, LESSONS } = window.FeatherParts;
  const { read, keep } = Controls, DEG = Math.PI / 180;
  const VIEWS = [['pilot', 'Ground', 'From where you stand'], ['chase', 'Chase', 'From behind the airplane'], ['onboard', 'Onboard', 'From the airplane'], ['orbit', 'Around', 'Close to the airplane: drag to go round it']];
  // What the build steps trim it for in wind and under power [m/s, at sea level]: at least sink, gusts stall it (sim/tables/hands_off.py)
  const TRIMMED = 3;
  // The control modes: who holds the airplane, the pilot or the help (sim/app/src/assist.rs)
  const HELP = [
    ['None', 'Your sticks move the tail directly, as on the real transmitter. Key T.'],
    ['Damped', 'As the real airplane with its gyro switched on: it calms gusts and swoops. It does not level the wings. Key T.'],
    ['Aided', 'Let go, and it glides straight and level by itself. Left and right set the bank, up and down the speed.'],
  ];
  const GYRO = 65; // The sensitivity of its gyro (sim/flight/src/gyro.rs)
  const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4];
  // The first weather that a newcomer gets: an early morning in July, nearly calm
  const KEEP = ['time', 'x', 'y', 'z', 'height', 'above_launch', 'airspeed', 'ground_speed', 'vx', 'vy', 'vz', 'bank', 'pitch', 'heading', 'alpha', 'beta', 'load_factor', 'cl', 'cd', 'lift_to_drag', 'energy', 'vario', 'netto', 'drain', 'push', 'own_sink', 'elevator', 'rudder', 'throttle', 'rpm', 'charge_used', 'wind_x', 'wind_y', 'wind', 'bending_share', 'stalled_left', 'stalled_right', 'phase'];
  const IN_HAND = Object.fromEntries(['airspeed', 'vario', 'netto', 'drain', 'push', 'own_sink', 'cl', 'cd', 'lift_to_drag', 'beta', 'load_factor', 'alpha', 'bending_share', 'tip_left', 'tip_right'].map(k => [k, NaN]));
  const UNITS = { time: 's', x: 'm east', y: 'm north', z: 'm', height: 'm', above_launch: 'm', airspeed: 'm/s', ground_speed: 'm/s', vx: 'm/s', vy: 'm/s', vz: 'm/s', bank: 'deg', pitch: 'deg', heading: 'deg', alpha: 'deg', beta: 'deg', load_factor: 'g', energy: 'm', vario: 'm/s', netto: 'm/s', drain: 'm/s', push: 'm/s', own_sink: 'm/s', rpm: 'rev/min', charge_used: 'mAh', wind_x: 'm/s', wind_y: 'm/s', wind: 'm/s' };

  // Toward the sun, as render::scene::sun_direction: elevation and azimuth [deg]
  function sun(hour, day, latitude = 0.81838) {
    const dec = Math.asin(0.39795 * Math.cos(0.98563 * (day - 173) * DEG)), a = 15 * (hour - 12) * DEG, [sd, cd, sl, cl] = [Math.sin(dec), Math.cos(dec), Math.sin(latitude), Math.cos(latitude)];
    const x = -cd * Math.sin(a), y = sd * cl - cd * sl * Math.cos(a), z = sd * sl + cd * cl * Math.cos(a);
    return { up: Math.asin(z) / DEG, from: (Math.atan2(x, y) / DEG + 360) % 360 };
  }
  const clock = h => `${Math.floor(h)}:${String(Math.floor(60 * (h % 1) + 1e-6)).padStart(2, '0')}`;

  class Flight {
    constructor(box, { design, kit, ended }, sim, canvas, card, table) {
      Object.assign(this, { box, design, kit, ended, sim, canvas, card, table });
      this.prefs = read('prefs', { view: 'chase', help: 2, sound: true, volume: 0.8, vario: true, air: false, forces: false, along: 'lift', wall: 'pressure', trail: true, picture: '', cards: {}, map: null, ground: false });
      this.dihedral = (design.params || {}).wing_dihedral;
      this.never = ((design.package || {}).never || {}).speed; // [m/s at sea level] Never faster, as the Summary has it
      this.weather = this.ownWeather();
      this.passed = read('lessons', {});
      this.start = { pitch: -3, height: 1.8 };
      this.born = performance.now();
      this.pace = 1; this.paused = false; this.ready = true; // Ready: in the pilot's hand
      this.scales = {}; this.ends = {}; this.times = {}; this.log = []; this.m = {}; this.t = {}; this.smooth = {};
      this.names = this.constructor.names;
      this.c = colors(box);
      this.sound = new Sound();
      Object.assign(this.sound, { volume: this.prefs.volume, vario: this.prefs.vario });
      this.build();
      this.controls = new Controls(this.stage);
      this.bind();
      this.polars = new Map();
      for (const k of ['air', 'forces', 'trail']) this.showIn(k, this.prefs[k]);
      sim.set_weather(JSON.stringify(this.weather));
      this.view(this.prefs.view);
      this.noise(this.prefs.sound);
      this.prepare();
      if (!this.prefs.knows && !this.thumbs) this.keys(true); // Once, to whoever is new
      this.resized();
      box.scrollIntoView({ block: 'start' });
      this.frame = requestAnimationFrame(t => this.tick(t));
    }
    save() { keep('prefs', this.prefs); }
    $(q) { return this.box.querySelector(q); }

    ///// What there is on the screen

    build() {
      const { box } = this;
      box.className = 'viewer fly flying';
      box.innerHTML = `
        <div class="bar top"><span class="seg" role="group" aria-label="Views">${VIEWS.map(([k, n, what], i) => `<button type="button" data-view="${k}" title="${what}. Key ${i + 1}">${n}</button>`).join('')}</span>
          <span class="seg"><button type="button" data-do="again">Restart</button><button type="button" data-do="pause" title="Key P">Pause</button><button type="button" data-do="back" title="Go back five seconds in time. Key B: hold it to go further">Back 5 s</button><select data-pace title="How fast time goes">${SPEEDS.map(v => `<option value="${v}"${v === 1 ? ' selected' : ''}>${v}×</option>`).join('')}</select></span>
          <span class="seg"><button type="button" data-sheet="lessons" title="Key L">Lessons</button><button type="button" data-sheet="weather">Weather</button><button type="button" data-sheet="debrief" title="Key J">Debrief</button></span>
          <span class="seg"><button type="button" data-do="air" title="How the air moves: orange where it rises, blue where it sinks. Key R">Air</button><button type="button" data-do="forces" title="What the air does to the airplane, and where. Key F">Forces</button><button type="button" data-do="trail" title="The path of the last two minutes: orange where the airplane gained energy, blue where it lost energy">Trail</button></span>
          <span class="seg"><button type="button" data-do="keys" title="Key K">Keys</button><button type="button" data-sheet="settings" title="Joystick, trim, picture, volume">Settings</button><button type="button" data-do="sound" title="Key N">Sound on</button></span>
          <span class="keep"><button type="button" data-do="fold" aria-expanded="true">Hide controls</button><button type="button" data-do="full" title="Key M">Full screen</button></span></div>
        <div class="stage" tabindex="0" role="application" aria-label="Flight simulator">
          <div class="over"><div class="tell"></div><div class="rail"></div><div class="glass shades"><i></i>air sinks <i></i>rises</div>
            <div class="glass sticks"></div><div class="glass pfd"><div class="zones"></div><div class="line"></div></div></div></div>`;
      this.stage = this.$('.stage');
      this.stage.prepend(this.canvas);
      this.canvas.style.cssText = '';
      this.over = this.$('.over'); this.tellBox = this.$('.tell'); this.rail = this.$('.rail');
      this.pfd = new Pfd();
      this.$('.pfd').prepend(this.pfd.canvas.el);
      const zones = this.$('.zones');
      for (const [x, y, w, h, name, what] of this.pfd.zones) { const i = document.createElement('i'); i.style.cssText = `left:${8 + x}px;top:${6 + y}px;width:${w}px;height:${h}px`; i.dataset.tip = `${name}|${what}`; zones.append(i); }
      this.sticks = new Canvas(136, 70);
      this.$('.sticks').append(this.sticks.el, Object.assign(document.createElement('div'), { className: 'trimmed' }));
      this.$('.sticks').insertAdjacentHTML('beforeend', this.modes());
      this.panes = PANES.map(p => {
        const el = document.createElement('div'), canvas = new Canvas(PANE_WIDTH, p.h);
        el.className = `glass pane ${p.id}`;
        el.innerHTML = `<button type="button" aria-expanded="true" title="Fold it">${p.name}<span></span></button>`;
        el.append(canvas.el);
        if (p.id === 'map') el.insertAdjacentHTML('beforeend', '<div class="zoom"><button type="button" data-map="1.4" title="Show more of it">−</button><button type="button" data-map="0.714" title="Show it larger">+</button><button type="button" data-map="0" title="Zoom to the last 20 seconds of the flight">Auto</button><span></span><button type="button" data-track="air" title="The track in the air, without the wind’s drift">Air</button><button type="button" data-track="ground" title="The track over the ground">Ground</button></div>');
        el.insertAdjacentHTML('beforeend', `<p>${p.teaches}</p>`);
        const chip = Object.assign(document.createElement('button'), { type: 'button', className: 'glass', title: p.name, innerHTML: `${p.short}<span></span>` }); // What is left of it when it is folded
        chip.setAttribute('aria-expanded', false);
        this.rail.append(el);
        const pane = { ...p, el, canvas, chip, head: el.querySelector('span'), value: chip.querySelector('span'), show: on => { pane.shown = on; el.hidden = !on; chip.hidden = on; this.fitted = null; }, open: on => { pane.show(on); this.prefs.cards[p.id] = on; this.save(); } };
        el.firstElementChild.onclick = () => pane.open(false);
        chip.onclick = () => pane.open(true);
        const text = el.querySelector('p'); // The sentence shows with a click on the drawing, and stays away otherwise
        text.hidden = true;
        canvas.el.onclick = () => { text.hidden = !text.hidden; this.fitted = null; };
        canvas.el.title = 'Click for what it teaches';
        pane.show(this.paneOpen(p.id));
        return pane;
      });
      this.rail.append(this.chips = Object.assign(document.createElement('div'), { className: 'chips' }));
      this.chips.append(...this.panes.map(p => p.chip));
      this.$('[data-map="0"]').setAttribute('aria-pressed', !this.prefs.map);
      this.trackBy(this.prefs.ground);
      this.spanPane = this.panes.find(p => p.id === 'span');
    }
    // The open diagrams share the height that there is: each gets what it would like, or all of them less by the same share of what they can spare; in a low window
    // they are also drawn smaller
    fit() {
      const open = this.panes.filter(p => p.shown), key = `${this.size}|${innerHeight}|${innerWidth}`;
      if (this.fitted === key) return;
      this.fitted = key;
      const at = share => { for (const p of open) p.canvas.tall(Math.round(p.h[0] + share * (p.h[1] - p.h[0]))); return this.rail.scrollHeight - this.rail.clientHeight; };
      let [low, high] = [0, 1];
      this.rail.classList.remove('more');
      this.rail.style.zoom = '';
      for (const zoom of [0.9, 0.8]) if (at(0) > 0 && innerWidth > 1100) this.rail.style.zoom = zoom;
      if (at(1) > 0) { for (let k = 0; k < 6; k++) { const mid = (low + high) / 2; if (at(mid) > 0) high = mid; else low = mid; } if (at(low) > 0) this.rail.classList.add('more'); }
    }

    paneOpen(id) { return innerWidth > 1100 && !!this.prefs.cards[id]; } // Folded where they would hide the airplane, until they are clicked
    // A tip under the pointer: data-tip="Name|Sentence"
    tip(target, x, y) {
      if (target === this.tipped) return;
      this.tipped = target;
      if (this.tipBox) this.tipBox.remove();
      this.tipBox = null;
      if (!target) return;
      const [name, what] = target.dataset.tip.split('|'), b = this.tipBox = document.createElement('div'), r = this.stage.getBoundingClientRect();
      b.className = 'glass tip'; b.innerHTML = `<b>${name}</b><br>${what}`;
      this.stage.append(b);
      // Over it; or beside the card that it is on, if that has other choices
      const at = target.getBoundingClientRect(), card = target.closest('.forces, .sticks, .sheet'), edge = card && card.getBoundingClientRect(), left = !card ? x - r.left - b.offsetWidth / 2 : edge.left - r.left > r.width / 3 ? edge.left - r.left - b.offsetWidth - 8 : edge.right - r.left + 8;
      b.style.left = `${clamp(left, 6, r.width - b.offsetWidth - 6)}px`;
      b.style.top = `${clamp(at.top - r.top - (card ? 8 : b.offsetHeight + 8), 6, Math.max(6, r.height - b.offsetHeight - 6))}px`;
    }

    // The card at the top left: what is asked now
    tell(html) { if (this.told !== html) { this.told = html; this.tellBox.innerHTML = html ? `<div class="glass">${html}</div>` : ''; } }
    big(html) { let b = this.$('.middle'); if (!html) { if (b) b.remove(); this.bigTold = null; return; } if (this.bigTold === html) return; this.bigTold = html; if (!b) { b = document.createElement('div'); b.className = 'glass middle'; this.stage.append(b); } b.innerHTML = html; }

    ///// Launching

    // In the hand, before the throw; a lesson's start may be in the air
    prepare() {
      if (!this.known) this.sense(0);
      const s = this.lesson ? { pitch: -3, ...this.lesson.start } : this.start, [east, north, gusts] = this.sim.air_at_hand();
      // As a pilot throws: into the wind
      this.gusts = gusts;
      this.heading = Math.hypot(east, north) > 0.05 ? (Math.atan2(-east, -north) / DEG + 360) % 360 : 60; // (No wind: along the valley)
      const lift = this.lesson && this.lesson.lift ? this.sim.wait_for_lift(s.height) : [];
      if (lift.length) this.heading = lift[0]; // Toward a thermal that is there
      this.thermal = lift.length ? { x: lift[1] * Math.sin(lift[0] * DEG), y: lift[1] * Math.cos(lift[0] * DEG) } : null;
      this.hold(true);
      this.pause(false);
      if (this.keyed) this.keys(false);
      Object.assign(this, { done: false, log: [], m: {}, smooth: {}, landed: 0, began: null, guided: 0, lift: null, target: null, best: null });
      this.sim.launch(s.height, this.thrown, s.height > 3 ? -4 : s.pitch, this.heading);
      if (this.lesson && this.lesson.target) {
        const h = this.heading * DEG, far = s.downwind || 60;
        this.target = { x: Math.sin(h) * far, y: Math.cos(h) * far, r: this.lesson.target };
      }
      if (this.sim.mark) this.sim.mark(this.target ? this.target.x : 0, this.target ? this.target.y : 0, this.target ? this.target.r : 0);
      this.controls.throttle = 0;
      this.big('');
      this.sense(0);
      this.sense(0);
      if (!(Math.abs(this.trimmedFor - this.trimmed) < 0.05)) this.trimTo(); // Else the pilot's own trim stays
      this.ask();
    }
    // The speed of the throw [m/s]: as fast as it glides, and faster in gusts
    get thrown() { return ((this.lesson && this.lesson.start) || this.start).speed || this.trimmed + Math.min(1, 1.5 * this.gusts); }
    // Who holds the airplane, the pilot or the help: beside his sticks
    modes() { return `<span class="seg modes" role="group" aria-label="Control mode">${HELP.map(([n, what], k) => `<button type="button" data-help="${k}" data-tip="${n}|${what}">${n}</button>`).join('')}</span>`; }
    // In his hand or not: there is nothing yet to start anew, to pause, or to go back in
    hold(on) { this.ready = on; for (const what of ['again', 'pause', 'back']) this.$(`.top [data-do=${what}]`).disabled = on; }
    // The card before the throw
    ask() {
      const L = this.lesson, own = L && L.help != null;
      this.tell(`${L ? `<h3>${L.name}</h3><p>${L.aim}</p><p class="aim"><b>Watch:</b> ${L.watch}</p>` : ''}<div class="bar"><button type="button" class="launch" data-do="throw"><b>${L && L.start.height > 3 ? 'Fly' : 'Launch'}</b> ${this.thumbs ? '' : Flight.cap('motor', 'Space')}</button>${L ? '<button type="button" data-do="leave">Leave the lesson</button>' : ''}</div>${own ? `<p><small>${L.why}</small></p>` : ''}${this.thumbs ? this.modes() : ''}`);
      this.press();
    }
    press() { this.box.querySelectorAll('[data-help]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.help === this.helped)); }
    throwIt() {
      if (!this.ready) return;
      this.hold(false);
      this.pause(false);
      this.shut();
      if (this.keyed) this.keys(false);
      this.tell('');
      this.stage.focus({ preventScroll: true });
      this.frames = 0;
      if (this.thumbs && innerHeight < 500) this.full(true); // A phone that lies: the sticks would be below its screen
      this.prefs.throws = (this.prefs.throws || 0) + 1;
      this.save();
      this.short = !this.lesson && !this.mousy && this.prefs.throws <= 4 ? 12 : 0; // [s] For how long a newcomer sees what the keys do
      if (this.short) this.tell(this.thumbs ? '<p>Left thumb: up is more motor. Right thumb: sideways turns, up is faster, down is slower.</p>' : this.controls.pad && this.controls.pad.known ? `<p>${Flight.cap('motor', 'Space')} hold: climb</p>` : `<p class="caps">${Flight.cap('motor', 'Space')}<span>hold: climb</span>${Flight.cap('steer', '←')}${Flight.cap('steer', '→')}<span>turn</span>${Flight.cap('steer', '↑')}<span>nose down</span>${Flight.cap('steer', '↓')}<span>nose up</span></p>`);
      if (this.lesson && this.lesson.open) for (const p of this.panes) p.show(this.lesson.open.includes(p.id)); // Those that it is about; the pilot's own come back after it
    }

    ///// Numbers

    // The airplane's own curve at this air's density and a bank, by the flight model (sim/flight/examples/polars.rs), or else by the design's
    // analysis: that of the nearest density, with its speeds brought to this one, and between ordinary and very smooth air as the wing meets it
    // (`smooth`, 0 to 1). At a bank that it cannot hold: null
    polar(bank, density, smooth = Math.round(10 * (this.smooth.smooth || 0)) / 10) {
      const key = `${bank}|${density.toFixed(2)}|${smooth}`;
      if (!this.polars.has(key)) {
        const P = this.table, i = P.densities.reduce((a, d, k) => (Math.abs(d - density) < Math.abs(P.densities[a] - density) ? k : a), 0), s = Math.sqrt(P.densities[i] / density);
        const b = P.banks.indexOf(bank), other = new Map(smooth && P.smooth ? (P.smooth[i][b] || []).map(q => [q[0], q]) : []); // Both at the same speeds
        const mixed = (P.polars[i][b] || []).filter(q => !other.size || other.has(q[0])).map(q => (other.size ? q.map((v, k) => v + smooth * (other.get(q[0])[k] - v)) : q));
        const rows = mixed.map(([V, sink, CL, CD, elevator]) => ({ V: V * s, sink: sink * s, CL, CD, elevator }));
        this.polars.set(key, rows.length > 3 ? rows : null);
      }
      return this.polars.get(key);
    }
    learn(t) {
      const curve = this.polar(0, t.density), least = curve.reduce((a, q) => (q.sink < a.sink ? q : a)), glide = curve.reduce((a, q) => (q.V / q.sink > a.V / a.sink ? q : a));
      const bank = 5 * Math.round(Math.abs(this.smooth.bank || 0) / 5), headwind = -((this.smooth.wx || 0) * Math.sin(t.heading * DEG) + (this.smooth.wy || 0) * Math.cos(t.heading * DEG)); // Against the nose: in a strong wind it goes backward over the ground
      const air = this.smooth.air || 0; // None, where the air rises faster than it sinks
      const go = air >= least.sink ? null : curve.filter(q => q.V > headwind + 0.15).reduce((a, q) => (!a || (q.V - headwind) / (q.sink - air) > (a.V - headwind) / (a.sink - air) ? q : a), null);
      // The speeds of the turn that it flies now, between those of the table's banks; steeper than it can hold, by the load alone
      const banks = this.table.banks.filter(b => this.polar(b, t.density)), now = Math.abs(this.smooth.bank || 0), k = banks.findIndex(b => b >= now), [a, b] = k < 0 ? [banks.at(-1), banks.at(-1)] : [banks[Math.max(0, k - 1)], banks[k]];
      const more = Math.sqrt(Math.max(1, Math.cos(b * DEG) * t.turning)), f = b > a ? clamp((now - a) / (b - a), 0, 1) : 0;
      const at = pick => { const [u, v] = [a, b].map(q => pick(this.polar(q, t.density)).V); return (k < 0 ? more : 1) * (u + (v - u) * f); };
      const turn = { least: at(c => c.reduce((a, q) => (q.sink < a.sink ? q : a))), glide: at(c => c.reduce((a, q) => (q.V / q.sink > a.V / a.sink ? q : a))), stall: 0.985 * at(c => c[0]) };
      this.known = { curve, turn, least, glide, stall: curve[0].V * 0.985, best: glide.CL / glide.CD, go: go && { V: go.V, sink: go.sink, wind: headwind }, rises: air >= least.sink, banked: bank >= 10 ? { bank, curve: this.polar(bank, t.density) } : null, dihedral: this.dihedral, never: (this.never || 99) * Math.sqrt(1.225 / t.density) };
    }
    sense(dt) {
      const v = this.sim.telemetry(), t = this.t, names = this.names, s = this.smooth;
      for (let k = 0; k < names.length; k++) t[names[k]] = v[k];
      if (this.began == null) this.began = t.time;
      t.time -= this.began; // Of this flight, and not of the day
      const ease = (key, value, slow) => (s[key] = s[key] == null || !dt ? value : s[key] + (value - s[key]) * (1 - Math.exp(-dt / slow)));
      ease('bank', t.bank, 0.6); ease('smooth', t.smooth, 3); ease('wx', t.wind_x, 3); ease('wy', t.wind_y, 3);
      [t.blown_x, t.blown_y] = [s.blown_x, s.blown_y] = ['x', 'y'].map(k => (s[`blown_${k}`] || 0) + (s[`w${k}`] || 0) * dt); // How far the wind has carried the air since the launch [m]
      t.air = ease('air', t.air_climb, 1.5); // What the diagram of the sink is moved by
      // Energy by the speed through the air, as a total-energy variometer has it: by the speed over the ground it would swing in every circle in a wind
      t.energy = t.above_launch + t.airspeed ** 2 / 19.6133;
      t.drain = ease('drain', -t.drag_loss_rate, 0.5); t.push = ease('push', t.thrust_gain_rate, 0.5); t.netto = ease('netto', t.air_climb, 0.6);
      t.vario = t.push + t.netto - t.drain;
      for (const k of ['cd_wing_profile', 'cd_induced', 'cd_tail', 'cd_body']) t[k] = ease(k, t[k], 1.5); // Gusts make them jump
      t.own_sink = t.drain;
      t.turning = 1 / Math.max(0.2, Math.cos(Math.min(75, Math.abs(s.bank)) * DEG));
      t.wind = Math.hypot(t.wind_x, t.wind_y);
      t.elevator = this.controls ? this.controls.now.elevator : 0; t.rudder = this.controls ? this.controls.now.rudder : 0;
      if (this.spanPane.shown && this.every('span', 100)) { const q = this.sim.span(); t.span = q.length ? Array.from({ length: q.length / 3 }, (_, k) => ({ y: q[3 * k], alpha: q[3 * k + 1], stall: q[3 * k + 2] })) : null; }
      const mark = this.target || this.thermal;
      const guide = this.lesson && this.lesson.guide && !this.ready;
      if (this.thermal && Math.hypot(this.thermal.x - t.x, this.thermal.y - t.y) < 6) { this.lift = this.thermal; this.thermal = null; } // Found: from here on the energy rate leads
      if (guide && t.time > this.guided + 2) { // Out of the lift, the mark leads back to it, or to the best within reach
        this.guided = t.time;
        const q = this.recent(5), was = this.thermal || this.lift, at = this.sim.lift_near(was && was.x, was && was.y), lifts = q.length > 20 && q.reduce((s, p) => s + p.netto, 0) / q.length > 0.12;
        this.lift = at.length ? { x: at[0], y: at[1] } : null;
        this.thermal = lifts ? null : this.lift;
      }
      t.toward = mark ? Math.atan2(mark.x - t.x, mark.y - t.y) / DEG : null;
      this.learn(t);
      t.known = this.known;
    }
    recent(seconds) { const from = this.t.time - seconds; let k = this.log.length; while (k && this.log[k - 1].time >= from) k--; return this.log.slice(k); }
    // A scale that grows at once and shrinks only when the value is well below: by `levels`, or by thirds
    scale(id, value, levels) {
      if (!Number.isFinite(value)) value = 0;
      const up = levels || Array.from({ length: 24 }, (_, k) => 0.1 * 10 ** (k / 6)), now = this.scales[id];
      if (now == null || value > now || value < 0.55 * now) this.scales[id] = up.find(v => v >= value) || up[up.length - 1];
      return this.scales[id];
    }
    // The two ends of a diagram's axis: `base`, and as far beyond it as the `values` go, within `most`. It goes there gently, and back more slowly
    reach(id, base, values, most) {
      const was = this.ends[id] || (this.ends[id] = { at: this.last, ends: [...base] }), dt = clamp((this.last - was.at) / 1000, 0, 0.1), room = 0.07 * (base[1] - base[0]);
      const seen = values.filter(Number.isFinite).map(v => clamp(v, ...most)), to = [Math.min(base[0], ...seen.map(v => v - room)), Math.max(base[1], ...seen.map(v => v + room))];
      was.at = this.last;
      was.ends = was.ends.map((v, k) => v + (to[k] - v) * (1 - Math.exp(-dt / ((k ? to[k] > v : to[k] < v) ? 0.5 : 2.5))));
      return was.ends;
    }
    // How far the map shows round the airplane [m]: the pilot's own, or what the last 20 seconds took. So a circle fills it, and a straight glide shows where it goes
    mapped(t) {
      const to = this.prefs.map || clamp(1.25 * Math.max(...this.recent(20).map(p => this.tracked(p, t)).map(([x, y]) => Math.hypot(x - t.x, y - t.y)), 0), 12, 400), was = this.ends.map || (this.ends.map = { at: this.last, size: to });
      was.size *= (to / was.size) ** (1 - Math.exp(-clamp((this.last - was.at) / 1000, 0, 0.1) / (this.prefs.map ? 0.12 : 1)));
      was.at = this.last;
      return was.size;
    }
    // Where a place of the track is on the map: in the air it has drifted with it since
    tracked(p, t) { return this.prefs.ground ? [p.x, p.y] : [p.x + t.blown_x - p.blown_x, p.y + t.blown_y - p.blown_y]; }
    trackBy(ground) { this.prefs.ground = ground; this.rail.querySelectorAll('[data-track]').forEach(b => b.setAttribute('aria-pressed', (b.dataset.track === 'ground') === ground)); this.save(); }
    // Larger or smaller by so much, or by itself again
    zoomMap(by) {
      this.prefs.map = by ? clamp((this.ends.map ? this.prefs.map || this.ends.map.size : 40) * by, 5, 2000) : null;
      this.rail.querySelector('[data-map="0"]').setAttribute('aria-pressed', !this.prefs.map);
      this.save();
    }

    ///// The loop

    // Whether `ms` have gone by since the last time that this said yes for `what`
    every(what, ms) { const now = this.last; if (now - (this.times[what] ?? -1e9) < ms - 4) return false; this.times[what] = now; return true; } // (4: what a refresh may come early)
    tick(now) {
      if (this.gone) return;
      this.frame = requestAnimationFrame(t => this.tick(t));
      if (!this.stage.clientWidth || this.stage.offsetParent === null) return this.away(now);
      if (!this.sim.due(now)) return;
      const began = performance.now(), dt = Math.min((now - (this.last || now)) / 1000, 0.1);
      this.last = now;
      if (this.left) { this.left = 0; this.box.scrollIntoView({ block: 'start' }); this.stage.focus({ preventScroll: true }); if (this.prefs.sound) this.sound.start(); } // Back from another tab of the page: the keys are the flight's again
      this.resized();
      const u = this.controls.update(dt, what => this.act(what)), running = !this.ready && !this.paused;
      if (this.setup) this.stepSetup();
      if (this.aimed) this.aims();
      this.sim.controls(u.elevator, u.rudder, u.throttle);
      if (this.rewinding && !this.ready) { this.owed = (this.owed || 0) + 4 * dt; if (this.owed >= 0.1) { this.goBack(this.owed); this.owed = 0; } this.sense(0); } // Four times as fast as it went
      else if (running) this.on(dt * this.pace);
      this.sim.set_speed(running ? this.pace : 0);
      this.sim.draw(dt);
      if (!running) this.sense(0);
      const t = this.t;
      if (this.sound.on) { const e = this.sim.listener(); this.sound.update(t, { x: e[0], y: e[1], z: e[2], vx: e[3], vy: e[4], vz: e[5], right: [e[6], e[7], e[8]] }, this.viewed, running && this.pace <= 1.01); }
      if (!this.over.hidden) this.instruments(t);
      if (this.every('picture', 500)) this.watch();
      if (this.gone) return; // It ended there: the graphics card was lost
      this.sim.worked(performance.now() - began); // It keeps the picture to what the computer can draw in time (sim/app/src/pace.rs)
    }

    // Time passes: the flight goes on, is written down, and followed
    on(dt) {
      this.sim.advance(dt);
      this.sense(dt);
      const t = this.t;
      if (!this.log.length || t.time - this.log[this.log.length - 1].time >= 0.0999) this.log.push({ ...Object.fromEntries(KEEP.map(k => [k, t[k]])), air: t.air, blown_x: t.blown_x, blown_y: t.blown_y });
      this.follow(t, dt);
    }

    // How the picture goes; and once, if the graphics card is too slow even for the plainest: what a visitor may do about it
    watch() {
      const p = this.picture = JSON.parse(this.sim.pace()), said = this.$('[data-now]');
      if (said) said.textContent = this.pictured();
      if (p.lost) return this.end(null, null, `lost: ${p.level}`);
      if (p.wrong && !this.pictureWrong) { this.pictureWrong = true; if (performance.now() - this.born < 20000) return this.end(null, null, `picture: ${p.wrong}`); } // Later, something small may be missing: let him fly on
      if (!p.slow || this.ready || this.prefs.told_slow) return;
      this.prefs.told_slow = true;
      this.save();
      const el = document.createElement('div');
      el.className = 'glass slow';
      el.innerHTML = `<button type="button" class="close" title="Close">Close</button><p><b>The simulator runs slowly on this graphics card.</b> If this is a laptop, plug it in: on its battery the graphics card is held back.${/Windows/.test(navigator.userAgent) ? ' If it has a second, faster graphics card, tell Windows 11 to use it: Settings, System, Display, Graphics, this browser (or “Add desktop app”), “GPU preference”, “High performance”. In older versions: Options, High performance. Then close all of the browser’s windows and open it again.' : ''}</p>`;
      el.querySelector('button').onclick = () => { el.remove(); this.stage.focus({ preventScroll: true }); };
      this.stage.append(el);
    }
    pictured() { const p = this.picture; return `Now ${p.level}, ${p.width} × ${p.height} of ${this.canvas.width} × ${this.canvas.height} pixels, ${fix(p.rate, 0)} a second${this.card ? `. Your browser names the graphics card “${this.card}”` : ''}.`; }
    resized() {
      const r = Math.max(1, devicePixelRatio), w = Math.round(this.stage.clientWidth * r), h = Math.round(this.stage.clientHeight * r), size = `${w}x${h}`;
      if (this.size === size) return;
      this.size = size;
      this.box.style.setProperty('--bar', `${this.$('.top').offsetHeight}px`); // In a narrow window it takes more than one row
      const wide = innerWidth > 1100;
      if (this.wide != null && wide !== this.wide && !(this.lesson && this.lesson.open)) for (const p of this.panes) p.show(this.paneOpen(p.id));
      this.wide = wide;
      if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
      this.sim.resize(w, h, most(w, h));
    }
    // The tab was left: it stands still, and after a minute it frees the graphics card
    away(now) {
      if (!this.left) { this.left = now; if (!this.ready) this.pause(true); this.sound.stop(); }
      if (now - this.left > 60000) this.end('The simulator closed because you were on another tab for a minute. Your settings are kept.');
    }

    // What the flight comes to: landings, breaks, the lesson
    follow(t, dt) {
      const L = this.lesson, was = this.phase;
      this.phase = t.phase;
      if (t.phase >= 2 && was === 1) this.sound.knock(t.phase === 3 ? 'crack' : 'touch', clamp(Math.abs((this.log[this.log.length - 3] || t).vz) + 0.3, 0.3, 2));
      this.landed = t.phase >= 2 && t.ground_speed < 0.15 ? this.landed + dt : 0;
      if (L) {
        const share = L.step ? L.step(t, this) : 0;
        if (this.frames++ % 30 === 0) this.hint = L.hint(t, this) || this.hint;
        this.tell(`<h3>${L.name}</h3><p class="aim">${L.aim}</p><p class="hint"></p>${L.step ? '<meter min="0" max="1"></meter>' : ''}<button type="button" data-do="leave">Leave the lesson</button>`);
        const hint = this.$('.tell .hint'), meter = this.$('.tell meter'); // Only what changes is written, so that the button can be clicked
        if (hint.told !== this.hint) hint.innerHTML = hint.told = this.hint || '';
        if (meter) meter.value = share;
        if (L.over(t, this) || t.time > L.last || this.landed > 1.5) this.judge(t);
      } else if (this.short && t.time > this.short) { this.short = 0; this.tell(''); } else if (this.landed > 1.2 || (t.phase === 3 && this.landed > 0.4)) {
        this.paused = this.done = true;
        this.short = 0;
        this.tell('');
        this.lend();
        const far = Math.hypot(t.x, t.y);
        const broke = this.sim.damage().split(', ').filter(Boolean).map(q => q.replace(/ [\d.]+$/, '')); // The first is what gave way, and the rest follows
        this.big(`<b>${broke.length ? `Broken: the ${broke[0]}` : 'Landed'}</b>${broke.length > 1 ? `, then the ${broke.slice(1, 3).join(' and the ')}` : ''}<br>${fix(far, 0)} m from where you stand, after ${fix(t.time, 0)} s<br><button type="button" data-do="again"><b>Launch again</b> ${Flight.cap('motor', 'Space')}</button><button type="button" data-do="back">Back 5 s</button><button type="button" data-sheet="debrief">Debrief</button>`);
      }
    }
    judge(t) {
      const L = this.lesson, rows = L.judge(this, t), good = rows.every(r => r[3]), next = LESSONS[LESSONS.findIndex(l => l.id === L.id) + 1];
      this.paused = this.done = true;
      this.lend();
      if (good) { this.passed[L.id] = true; keep('lessons', this.passed); }
      this.tell('');
      this.big(`<b class="${good ? 'passed' : ''}">${L.name}: ${good ? 'passed' : 'not yet'}</b><table>${rows.map(r => `<tr><th>${r[0]}</th><td class="num">${r[1]}</td><td>${r[2] ? `asked: ${r[2]}` : ''}</td><td class="${r[3] ? 'passed' : 'bad'}">${r[2] ? (r[3] ? '✓' : '✗') : ''}</td></tr>`).join('')}</table>
        <button type="button" data-do="again">${good ? 'Again' : `<b>Try again</b> ${Flight.cap('motor', 'Space')}`}</button>${good && next ? `<button type="button" data-lesson="${next.id}"><b>Next: ${next.name}</b></button>` : ''}<button type="button" data-sheet="debrief">Debrief</button><button type="button" data-do="leave">Fly freely</button>`);
    }
    instruments(t) {
      if (this.ready || t.phase >= 2) t = { ...t, ...IN_HAND, span: null }; // Before the launch and after the landing it does not fly, whatever the flow over it is
      const c = this.c, plain = this.picture && this.picture.level === 'low' ? 50 : 0, texts = this.every('texts', 200);
      this.fit();
      if (this.every('pfd', plain)) this.pfd.draw(t, c);
      const due = this.every('panes', 50 + plain);
      for (const p of this.panes) if (p.shown && (due || p.each && !plain)) p.draw(p.canvas.begin(), c, PANE_WIDTH, p.canvas.h, t, this); // The map moves as the airplane does
      if (this.every('sticks', plain || 33)) this.drawSticks();
      if (texts) {
        if (this.forced) this.tellForces();
        for (const p of this.panes) p.head.textContent = p.value.textContent = p.now(t);
        this.tellTrim();
        const line = [`<span title="Time in flight">${Math.floor(t.time / 60)}:${String(Math.floor(t.time % 60)).padStart(2, '0')}</span>`, `<span title="Height above the launch point">launch <b>${signed(t.above_launch, 1)} m</b></span>`, `<span title="Height above the sea">sea <b>${fix(t.altitude, 0)} m</b></span>`, `<span title="Angle of attack">α <b>${fix(t.alpha, 1)}°</b></span>`, this.thumbs ? `<span>battery <b>${fix(100 * t.charge_left, 0)}%</b></span>` : '', this.pace !== 1 ? `<span><b>${this.pace}×</b> time</span>` : ''].join('');
        if (line !== this.lined) this.$('.pfd .line').innerHTML = this.lined = line;
      }
    }
    // Both sticks as the mode has them: the filled dot is the pilot's, the ring what the airplane gets
    drawSticks() {
      const { g, c } = { g: this.sticks.begin(), c: this.c }, { stroke, dot, text } = window.FeatherParts.draw, C = this.controls, at = C.layout(), f = this.sim.flown();
      const flown = { elevator: f[0], rudder: f[1], throttle: f[2] };
      [34, 102].forEach((x, k) => {
        const [v, h] = [at[2 * k], at[2 * k + 1]], R = 24, y = 28;
        g.strokeStyle = c.ink3; g.lineWidth = 1; g.beginPath(); g.roundRect(x - R - 4, y - R - 3, 2 * R + 8, 2 * R + 6, 8); g.stroke();
        stroke(g, [[x - R, y], [x + R, y]], c.rule, 1); stroke(g, [[x, y - R], [x, y + R]], c.rule, 1);
        const place = s => [x + (h ? s[h] : 0) * R, y + (v === 'throttle' ? 1 - 2 * s.throttle : v ? s[v] : 0) * R];
        const [a, b] = place(flown);
        if (this.helped) { g.beginPath(); g.arc(a, b, 5, 0, 7); g.strokeStyle = c.a; g.lineWidth = 1.6; g.stroke(); }
        dot(g, ...place(C.now), 4, c.b);
        text(g, [v, h].filter(Boolean).map(q => q[0].toUpperCase() + q.slice(1)).join(', '), x, 65, c.ink2, { size: 9, align: 'center' });
      });
    }
    tellTrim() {
      const C = this.controls;
      const trim = `Trim ${signed(100 * C.trim.elevator, 0)}%${C.pad ? `<br>${C.pad.known ? '' : '<button type="button" data-sheet="settings">Set up '}${this.kit.esc(C.pad.name.slice(0, 24))}${C.pad.known ? '' : '</button>'}` : ''}`;
      if (trim !== this.trimTold) this.$('.trimmed').innerHTML = this.trimTold = trim;
    }

    ///// What the pilot asks for

    act(what) {
      const say = {
        throw: () => this.throwIt(), launch: () => (this.ready ? this.throwIt() : this.prepare()), again: () => this.prepare(),
        pause: () => this.pause(!this.paused), back: () => { this.goBack(5); if (!this.ready) this.pause(false); },
        sound: () => this.noise(!this.prefs.sound), full: () => this.full(!this.before), view: () => this.view(VIEWS[(VIEWS.findIndex(v => v[0] === this.viewed) + 1) % 4][0]),
        fold: () => { const folded = this.box.classList.toggle('folded'), b = this.$('[data-do=fold]'); b.textContent = folded ? 'Show controls' : 'Hide controls'; b.setAttribute('aria-expanded', !folded); },
        leave: () => { this.lesson = null; this.shut(); this.help(this.prefs.help); this.view(this.prefs.view); for (const p of this.panes) p.show(this.paneOpen(p.id)); this.setWeather(this.ownWeather()); this.prepare(); },
        trim: () => this.trimTo(), close: () => this.shut(), mouse: () => (this.controls.mouse.on ? document.exitPointerLock() : this.flyByMouse()),
        keys: () => this.keys(!this.keyed), csv: () => this.csv(), air: () => this.showIn('air', !this.prefs.air), trail: () => this.showIn('trail', !this.prefs.trail), forces: () => this.showIn('forces', !this.prefs.forces), end: () => this.end(),
      };
      if (say[what]) say[what]();
    }
    pause(on) {
      if (on && (this.ready || this.done)) return;
      this.paused = on;
      if (on) this.lend(); else if (!this.ready) this.take();
      this.box.classList.toggle('paused', on);
      this.$('[data-do=pause]').textContent = on ? 'Go on' : 'Pause';
      this.big(on ? 'Paused<br><button type="button" data-do="pause"><b>Go on</b> <kbd class="motor">Space</kbd></button>' : '');
    }
    goBack(seconds) {
      if (this.ready || !this.sim.rewind) return;
      this.sim.rewind(seconds);
      const v = this.sim.telemetry(), time = v[this.names.indexOf('time')] - this.began;
      while (this.log.length && this.log[this.log.length - 1].time > time) this.log.pop();
      const last = this.log[this.log.length - 1];
      if (last) [this.smooth.blown_x, this.smooth.blown_y] = [last.blown_x, last.blown_y];
      this.landed = 0;
      this.done = false;
      this.big('');
    }
    // `own`: the pilot's choice, and not that of a lesson, which lasts as long as the lesson does
    view(name, own = true) { this.viewed = name; if (own) this.prefs.view = name; this.sim.set_view(name); this.box.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', b.dataset.view === name)); this.save(); }
    help(level, own = true) {
      this.helped = level;
      if (own && !(this.lesson && this.lesson.help != null)) this.prefs.help = level;
      this.controls.reach = level === 2 ? 1 : 0.6; // A key is all or nothing: too much for the surfaces themselves
      this.press();
      if (this.known) this.trimTo();
      if (this.known && this.ready) { this.sim.hold(this.thrown); this.sense(0); this.ask(); } // It is still in his hand
      this.save();
      if (this.sheetName === 'settings') this.redraw(); // It shows the speed that this trims for
    }
    showIn(what, on) { this.prefs[what] = on; this.sim.show(what, on); if (what === 'forces') this.forcesCard(on); if (what === 'air') this.box.classList.toggle('airy', on); const b = this.$(`.top [data-do=${what}]`); if (b) b.setAttribute('aria-pressed', on); this.save(); }
    noise(on) { this.prefs.sound = on; this.save(); if (on) this.sound.start(); else this.sound.stop(); this.$('[data-do=sound]').textContent = on ? 'Sound off' : 'Sound on'; }
    // The speed to fly at with the stick let go: the pilot's, or that of the build steps; of least sink where the help holds it, and in lessons about it
    get trimmed() { return this.trimSpeed || (this.helped === 2 || (this.lesson && this.lesson.least) ? this.known.least.V : TRIMMED * Math.sqrt(1.225 / this.t.density)); }
    // The elevator trim for it; what holds the speed by itself needs none
    trimTo(speed = this.trimmed) {
      const q = this.known.curve, k = q.findIndex(p => p.V >= speed), a = q[Math.max(0, k - 1)], b = q[Math.max(0, k)], s = b.V > a.V ? (speed - a.V) / (b.V - a.V) : 0;
      this.trimmedFor = speed;
      this.controls.trim.elevator = this.helped === 2 ? 0 : clamp(a.elevator + (b.elevator - a.elevator) * s, -0.8, 0.8);
      this.sim.set_help(this.helped, speed, this.prefs.gyro ?? GYRO);
    }
    setWeather(some) {
      this.weather = { ...this.weather, ...some };
      try { this.sim.set_weather(JSON.stringify(this.weather)); } catch (e) { console.warn(e); }
      this.polars.clear();
    }
    teach(id) {
      const L = LESSONS.find(l => l.id === id);
      this.lesson = this.passed[id] ? { ...L, ...L.again } : L; // Passed once, some ask for more
      this.help(L.help ?? this.prefs.help, false);
      const day = JSON.parse(this.sim.weather());
      this.setWeather({ ...day, turbulence: 1, thermals: 1, ...this.lesson.weather });
      if (this.lesson.view) this.view(this.lesson.view, false);
      this.shut();
      this.prepare();
    }
    // While the mouse is the stick: how far it is pushed, by a crosshair about the middle
    aim(on) {
      if (this.aimed) this.aimed.remove();
      this.aimed = null;
      if (!on) return;
      this.tip(null); // The pointer is no longer there
      const el = this.aimed = document.createElement('div');
      el.className = 'cross';
      el.innerHTML = `<svg viewBox="-20 -20 40 40"><path d="M-4 0H4M0-4V4"/></svg><svg viewBox="-20 -20 40 40" data-cross><circle r="9"/><path d="M0-17V-5M0 17V5M-17 0H-5M17 0H5"/></svg>${this.controls.mouse.on ? `<p class="glass caps">${Flight.cap('motor', 'click')}<span>hold: climb</span>${Flight.cap('motor', 'wheel')}<span>power</span>${Flight.cap('mouse', 'C')}<span>free the mouse</span></p>` : ''}`;
      this.stage.append(el);
    }
    aims() { const { mouse } = this.controls, far = Math.min(260, 0.4 * this.stage.clientHeight); this.aimed.querySelector('[data-cross]').style.transform = `translate(${mouse.rudder * far}px, ${mouse.elevator * far}px)`; }
    ownWeather() { return { ...JSON.parse(this.sim.weather()), ...read('weather', JSON.parse(this.sim.weather_presets())[0][1]) }; }
    flyByMouse() { if (this.stage.requestPointerLock) { const p = this.stage.requestPointerLock(); if (p && p.catch) p.catch(() => {}); } }
    // The mouse that flies is free for what is to be clicked (a landing, a pause, a sheet), and then flies again
    lend() { if (this.controls.mouse.on) { this.lent = true; document.exitPointerLock(); } }
    take() { if (this.mousy && !this.controls.mouse.on) this.flyByMouse(); }

    bind() {
      const { box, stage, controls } = this, { signal } = this.off = new AbortController();
      const on = (target, types, f, o) => types.split(' ').forEach(type => target.addEventListener(type, f, { signal, ...o }));
      on(box, 'click', e => {
        const b = e.target.closest('button');
        if (!b) return;
        const q = b.dataset;
        if (q.view) this.view(q.view); else if (q.do) this.act(q.do); else if (q.sheet) this.sheet(q.sheet); else if (q.lesson) this.teach(q.lesson); else if (q.map) this.zoomMap(+q.map); else if (q.track) this.trackBy(q.track === 'ground'); else if (q.help) this.help(+q.help);
        if (!q.sheet && !b.closest('.sheet')) stage.focus({ preventScroll: true }); // So that Space is the motor's again
      });
      const pace = this.$('[data-pace]');
      on(pace, 'change', () => { this.pace = +pace.value; stage.focus({ preventScroll: true }); });
      on(stage, 'pointermove', () => { if (document.activeElement === pace) stage.focus({ preventScroll: true }); }); // The same speed chosen again is no change
      on(box, 'pointerup', e => { if (e.target.matches('input')) setTimeout(() => stage.focus({ preventScroll: true })); }); // A slider let go: the keys are the flight's
      const visible = () => { const r = stage.getBoundingClientRect(); return r.height && r.bottom > 0.3 * r.height && r.top < innerHeight - 0.3 * r.height; };
      const named = e => ({ ShiftLeft: 'shiftleft', ControlLeft: 'controlleft' }[e.code] || e.key.toLowerCase());
      // With left Ctrl, which is the throttle's, the other keys are the flight's too, and the browser's again when it does not fly
      const ours = e => (!e.ctrlKey || controls.moves(named(e)) || controls.down.has('controlleft') && !this.ready && !this.paused) && !e.metaKey && !e.altKey && visible() && !(e.target.closest && e.target.closest('input, select, textarea')) && (document.activeElement === document.body || box.contains(document.activeElement));
      on(document, 'keydown', e => {
        if (e.key === 'Escape') { if (this.keyed) this.keys(false); else if (this.setup || this.$('.sheet')) this.shut(); else if (this.before) this.full(false); else return; e.preventDefault(); e.stopPropagation(); return; }
        if (!ours(e)) return;
        const k = named(e), onButton = document.activeElement && document.activeElement.tagName === 'BUTTON';
        if (k === 'enter' || (onButton && k === ' ')) return;
        const once = !e.repeat, view = VIEWS[(/^(?:Digit|Numpad)(\d)$/.exec(e.code) || [, k])[1] - 1]; // (With Shift held, 1 is another sign)
        this.lit(k, true);
        // Space throws it, goes on, or begins anew, whichever is next; in flight it is the motor's key
        if (k === ' ' && once && (this.done || this.paused)) { e.preventDefault(); if (this.done) return this.prepare(); this.shut(); return this.pause(false); }
        if (k === ' ' && once && this.ready) this.throwIt();
        if (controls.keyDown(k)) return e.preventDefault();
        if (k === 'b') { this.rewinding = true; this.big(''); if (once) this.goBack(1); if (this.paused) this.pause(false); }
        else if (k === '.' || k === '>') controls.trimBy(1); else if (k === ',' || k === '<') controls.trimBy(-1);
        else if (k === '+' || k === '=') this.sim.look(0, 0, 1.15); else if (k === '-' || k === '_') this.sim.look(0, 0, 1 / 1.15);
        else if (k === 'o') { if (!this.ready && !this.done) { if (!this.paused) this.pause(true); this.big(''); this.sim.advance(1 / 60); } }
        else if (!once) { if (e.ctrlKey) e.preventDefault(); return; }
        else if (view) this.view(view[0]);
        else if (k === 'p') this.act('pause'); else if (k === 'v') this.act('view'); else if (k === 'm') this.act('full'); else if (k === 'n') this.act('sound'); else if (k === 't') this.help(this.helped === 1 ? 0 : 1); else if (k === '/') this.trimTo(); else if (k === 'c') this.act('mouse');
        else if (k === 'x') controls.throttle = 0; else if (k === 'z') controls.throttle = 1;
        else if (k === 'r') this.act('air'); else if (k === 'f') this.act('forces'); else if (k === 'k') this.act('keys');
        else if (k === 'h') this.over.hidden = !this.over.hidden;
        else if (k === 'l') this.sheet('lessons'); else if (k === 'j') this.sheet('debrief');
        else return;
        e.preventDefault();
      }, { capture: true });
      on(document, 'keyup', e => { const k = named(e); controls.keyUp(k); this.lit(k, false); if (k === 'b') this.rewinding = false; });
      // Ctrl is the throttle's, and with W it would close the page: then the browser asks first. (No page can keep that key from it, but in Chrome's full screen: `full`)
      on(window, 'beforeunload', e => { if (controls.down.has('controlleft')) { controls.letGo(); if (!this.ready) e.preventDefault(); } });
      on(window, 'blur', () => { controls.letGo(); this.rewinding = false; });
      on(document, 'visibilitychange', () => { if (document.hidden) { controls.letGo(); this.pause(true); this.sound.stop(); } else { this.last = 0; if (this.prefs.sound && !this.left) this.sound.start(); } });
      on(document, 'pointerdown keydown', () => { if (this.prefs.sound && !this.sound.on && !this.left) this.sound.start(); }, { capture: true }); // Where the browser waited for it
      on(document, 'fullscreenchange', () => { if (!document.fullscreenElement) this.full(false); });
      on(document, 'pointerlockchange', () => {
        const on = controls.mouse.on = document.pointerLockElement === stage;
        if (!on) controls.dropMouse();
        if (on || !this.lent) this.mousy = on;
        this.lent = false;
        if (on && (this.paused || this.sheetBox)) return this.lend(); // From when it goes on
        this.aim(on);
      });
      on(matchMedia('(prefers-color-scheme: dark)'), 'change', () => { this.c = colors(box); });

      // The picture: drag looks round, the right button is the stick while it is held, two fingers zoom
      const down = new Map();
      let apart = 0;
      on(this.canvas, 'pointerdown', e => {
        stage.focus({ preventScroll: true });
        try { this.canvas.setPointerCapture(e.pointerId); } catch { /* Gone already */ }
        down.set(e.pointerId, [e.clientX, e.clientY]);
        if (e.button === 2) { controls.mouse.held = true; this.aim(true); }
        if (e.pointerType === 'touch') this.touched();
      });
      on(document, 'pointermove', e => {
        if (controls.mouse.on) return controls.moveMouse(e.movementX, e.movementY);
        const target = e.target.closest && e.target.closest('[data-tip]');
        this.tip(e.pointerType === 'mouse' && box.contains(target) ? target : null, e.clientX);
        const p = down.get(e.pointerId);
        if (!p) return;
        const dx = e.clientX - p[0], dy = e.clientY - p[1];
        down.set(e.pointerId, [e.clientX, e.clientY]);
        if (controls.mouse.held) return controls.moveMouse(dx * 1.6, dy * 1.6);
        if (down.size > 1) { const [a, b] = [...down.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (apart) this.sim.look(0, 0, d / apart); apart = d; return; }
        const per = (this.viewed === 'pilot' || this.viewed === 'onboard' ? 0.0022 : 0.005);
        this.sim.look(per * dx, -per * dy, 1);
      });
      on(document, 'pointerup pointercancel', e => { down.delete(e.pointerId); apart = 0; if (controls.mouse.held && e.button === 2) { controls.dropMouse(); this.aim(false); } controls.mouse.motor = false; });
      on(stage, 'pointerdown', e => { if (!controls.mouse.on || e.button) return; if (this.ready) this.throwIt(); controls.mouse.motor = true; });
      on(this.canvas, 'contextmenu', e => e.preventDefault());
      on(this.canvas, 'dblclick', () => this.sim.set_view(this.viewed));
      on(stage, 'wheel', e => {
        const map = e.target.closest('.map canvas');
        if (e.target.closest('.sheet, .rail') && !map) return;
        e.preventDefault();
        const step = clamp(e.deltaY * (e.deltaMode === 1 ? 16 : 1), -240, 240);
        if (map) return this.zoomMap(Math.exp(0.0016 * step));
        if (controls.mouse.on || controls.mouse.held) controls.throttle = clamp(controls.throttle - step / 1200, 0, 1); else this.sim.look(0, 0, Math.exp(-0.0012 * step));
      }, { passive: false });
      if (matchMedia('(pointer: coarse)').matches && !matchMedia('(any-pointer: fine)').matches) this.touched();
      this.help(this.prefs.help);
    }

    // A finger: two sticks to hold
    touched() { if (!this.thumbs) { this.thumbs = this.controls.thumbs(this.over); this.box.classList.add('thumbs'); } }

    // As the 3D view's (explorer/viewer.js): over the page, and over the whole screen where the browser can
    full(on) {
      const { box, before } = this, button = this.$('[data-do=full]');
      if (on === !!before) return;
      if (!on && document.fullscreenElement === box) { document.exitFullscreen(); return; }
      this.before = on ? { x: scrollX, y: scrollY } : null;
      box.classList.toggle('full', on);
      button.textContent = on ? 'Leave full screen' : 'Full screen';
      button.title = on ? 'Key M or Esc' : 'Key M';
      if (this.keyed) this.keys(true); // Its own button for it goes, or comes
      this.stage.focus({ preventScroll: true });
      if (on && this.thumbs && !box.classList.contains('folded')) this.act('fold'); // A phone's screen is small enough
      if (on) {
        if (box.requestFullscreen) box.requestFullscreen().then(() => { if (!this.before) return document.exitFullscreen(); if (navigator.keyboard && navigator.keyboard.lock) navigator.keyboard.lock(['KeyW']).catch(() => {}); }, () => { /* Not allowed here: over the page, then */ });
        return;
      }
      scrollTo(before.x, before.y);
    }

    // `text`: why, if it was not asked for; `failed`: what `start` would have thrown
    end(text, button, failed) { this.dispose(); this.ended(text, button, failed); }
    dispose() {
      if (this.gone) return;
      this.gone = true;
      cancelAnimationFrame(this.frame);
      this.off.abort();
      this.sound.close();
      if (document.pointerLockElement) document.exitPointerLock();
      if (this.sim.close) this.sim.close();
      this.sim.free();
    }
  }

  // The most of the picture's side as rendered over the canvas's: more pixels than 2560 x 1440 are not worth their time
  const most = (w, h) => Math.min(1, Math.sqrt(2560 * 1440 / (w * h)));
  // The graphics card as the browser names it, if it does. WebGPU's word may be blank (Firefox), and WebGL's tells no more than the family
  function cardOf({ description, vendor = '', architecture = '' }) {
    const gl = description || vendor ? null : document.createElement('canvas').getContext('webgl'), told = gl && gl.getExtension('WEBGL_debug_renderer_info');
    const name = description || `${vendor} ${architecture}`.trim() || (gl ? String(gl.getParameter(told ? told.UNMASKED_RENDERER_WEBGL : gl.RENDERER)).replace(/^ANGLE \([^,]*, ?|(\(0x[0-9A-F]+\) ?)?Direct3D.*$/gi, '').trim() : '');
    if (gl) gl.getExtension('WEBGL_lose_context')?.loseContext();
    return name;
  }

  // Most of the start is the graphics driver's: it compiles some eighty pipelines, one after another if they are asked for as wgpu does. Asked for
  // by their asynchronous call they are compiled side by side. wgpu gets a stand-in for each, that every `setPipeline` looks into: what is needed
  // before it is there is made at once. `featherPipelines()` waits for all of them. Not on Intel's: in 5 of 57 starts Chrome's graphics process
  // came down with a corrupted heap, and in none of 97 with one after another.
  function sideBySide() {
    const made = [];
    for (const kind of ['Render', 'Compute']) {
      const name = `create${kind}Pipeline`, make = GPUDevice.prototype[name], P = window[`GPU${kind}PassEncoder`].prototype, set = P.setPipeline;
      if (make.ours) continue;
      GPUDevice.prototype[name] = function (what) {
        const it = { now: () => (it.pipeline ||= make.call(this, what)) };
        made.push(this[`${name}Async`](what).then(p => { it.pipeline ||= p; }, () => {})); // Its error comes again with `now`
        return it;
      };
      GPUDevice.prototype[name].ours = true;
      P.setPipeline = function (it) { set.call(this, it.now ? it.now() : it); };
    }
    if (!window.featherPipelines) window.featherPipelines = () => Promise.all(made.splice(0));
  }

  // Rejects when the module comes down, which then says no more, or when the graphics card is lost that is asked for next; until `signal`
  function loss(signal) {
    return new Promise((_, failed) => {
      const all = GPUAdapter.prototype, ask = all.requestDevice;
      let device;
      for (const type of ['error', 'unhandledrejection']) {
        addEventListener(type, e => {
          const why = e.error || e.reason;
          if (!(why instanceof WebAssembly.RuntimeError)) return;
          if (device) device.destroy();
          failed(`picture: ${why.message}`);
        }, { signal });
      }
      all.requestDevice = async function (...how) {
        all.requestDevice = ask;
        device = await ask.apply(this, how);
        device.lost.then(why => { if (!why || why.reason !== 'destroyed') failed('lost: '); }); // (Not by us)
        return device;
      };
    });
  }

  function oneColor(canvas) {
    const small = document.createElement('canvas');
    [small.width, small.height] = [64, 36];
    const g = small.getContext('2d', { willReadFrequently: true });
    g.drawImage(canvas, 0, 0, 64, 36);
    const all = g.getImageData(0, 0, 64, 36).data, low = [255, 255, 255], high = [0, 0, 0];
    for (let i = 0; i < all.length; i++) if (i % 4 < 3) { low[i % 4] = Math.min(low[i % 4], all[i]); high[i % 4] = Math.max(high[i % 4], all[i]); }
    return high.every((v, k) => v - low[k] < 8);
  }

  // The module started, and the flight on the page. `files`: a Map of names to promises of bytes, pictures and the module, which may still be on their way;
  // `tell(share)` as it goes; once `gone()`, all stops and the graphics card is free. Throws `picture: ...` where the browser cannot draw it, and
  // `lost: ` where the graphics driver stopped
  async function start(box, { files, design, kit, ended, tell, gone }) {
    const module = window.featherModule(), info = ((await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) || {}).info || {};
    if (info.vendor !== 'intel') sideBySide();
    await module({ module_or_path: await files.get('app.wasm') });
    files.delete('app.wasm');
    const steady = await files.get('page-polars.json'), p = design.polar;
    const table = steady ? JSON.parse(new TextDecoder().decode(steady)) : { densities: [1.225], banks: [0], polars: [[p.speed.map((V, k) => [V, p.sink_rate[k], p.CL[k], p.CL[k] / p.LD[k], 0]).filter(q => Number.isFinite(q[1]))]] };
    files.delete('page-polars.json');
    const canvas = document.createElement('canvas'), stage = box.querySelector('.stage'), r = Math.max(1, devicePixelRatio);
    [canvas.width, canvas.height] = [Math.round(stage.clientWidth * r), Math.round(stage.clientHeight * r)];
    const small = matchMedia('(pointer: coarse)').matches && !matchMedia('(any-pointer: fine)').matches; // A phone or tablet
    const make = async () => {
      const sim = await module.Simulator.create(canvas, files, most(canvas.width, canvas.height), read('once', {}).picture || read('prefs', {}).picture || '', small, async share => { if (gone()) throw 'stopped'; tell(share); await new Promise(next => setTimeout(next)); });
      keep('once', {});
      // A browser may refuse a part of the picture without a word, and show the instruments over nothing
      sim.draw(0);
      const wrong = gone() ? 'stopped' : oneColor(canvas) && 'picture: the whole canvas has one color';
      if (wrong) { sim.close(); sim.free(); throw wrong; }
      return sim;
    };
    // What fails because the graphics card is lost may fail a moment before the browser says so
    const made = new AbortController(), sim = await Promise.race([loss(made.signal), make().catch(e => new Promise((_, failed) => setTimeout(failed, 500, e)))]).finally(() => made.abort());
    Flight.names = module.Simulator.telemetry_names().split(' ');
    const viewer = new Flight(box, { design, kit, ended }, sim, canvas, kit.esc(cardOf(info)), table);
    performance.mark('feather flies');
    viewer.stays = true; // Not drawn anew while it flies
    box.viewer = viewer;
    return viewer;
  }
  return { start, Flight, GYRO, UNITS, KEEP, sun, clock, most };
})();
// The sheets over the world: weather, settings and the setting up of a stick, lessons, the debrief. They extend the flight
// of flight.js.
'use strict';
(function () {
  const { Flight, GYRO, UNITS, KEEP, sun, clock, most } = window.FeatherSimulator, { Controls, LESSONS, fix, signed, clamp } = window.FeatherParts, { keep } = Controls;
  const DEG = Math.PI / 180;
  // A slider with its name, value and what it does. `show`: the value as text
  const slider = (id, label, value, min, max, step, show, help) => `<label class="row"><span${help ? ` data-tip="${label}|${help.replace(/"/g, '&quot;')}"` : ''}>${label}</span><input type="range" data-set="${id}" min="${min}" max="${max}" step="${step}" value="${value}"><output>${show(value)}</output>${help ? `<small>${help}</small>` : ''}</label>`;
  const tick = (id, label, on, help) => `<p><label><input type="checkbox" data-tick="${id}" ${on ? 'checked' : ''}> <span${help ? ` data-tip="${label}|${help}"` : ''}>${label}</span></label></p>`;
  const choices = (name, list, now) => `<span class="seg" role="group">${list.map(([v, text, title]) => `<button type="button" data-${name}="${v}" aria-pressed="${String(now) === String(v)}" ${title ? `title="${title}"` : ''}>${text}</button>`).join('')}</span>`;

  Object.assign(Flight.prototype, {
    sheet(name) {
      this.tip(null); // Not over the sheet
      const same = this.sheetName === name;
      this.shut();
      if (same) return;
      const el = this.sheetBox = document.createElement('div');
      el.className = `glass sheet ${name === 'debrief' ? 'wide' : ''}`;
      this.sheetName = name;
      this.stage.append(el);
      this.box.querySelectorAll('[data-sheet]').forEach(b => b.classList.toggle('on', b.dataset.sheet === name));
      if (!this.ready && name !== 'weather' && (!this.paused || /^Paused/.test(this.bigTold))) { this.pause(true); this.big(''); this.pausedFor = true; }
      const draw = () => { el.innerHTML = `<button type="button" class="close" data-do="close" title="Key Esc">Close</button>`; this[`${name}Sheet`](el, draw); };
      draw();
      el.scrollTop = 0;
      this.redraw = draw;
      this.lend();
      this.stage.focus({ preventScroll: true }); // Space is not the button's that opened it
    },
    shut() {
      const was = this.sheetBox;
      if (was) { was.remove(); this.stage.focus({ preventScroll: true }); } // The keys are the flight's again, and not the button's
      this.setup = this.sheetBox = this.sheetName = null;
      this.box.querySelectorAll('[data-sheet].on').forEach(b => b.classList.remove('on'));
      if (this.pausedFor) { this.pausedFor = false; if (this.paused) this.pause(true); } else if (was) this.take();
    },
    // A sheet's inputs: `f(id, value, output)` as they move
    listen(el, f) {
      el.querySelectorAll('[data-set]').forEach(q => { q.oninput = () => { const text = f(q.dataset.set, +q.value); if (text != null) q.parentNode.querySelector('output').textContent = text; }; });
      el.querySelectorAll('[data-tick]').forEach(q => { q.onchange = () => f(q.dataset.tick, q.checked); });
    },

    ///// The weather

    weatherSheet(el, draw) {
      const w = this.weather, fields = JSON.parse(this.sim.weather_fields()), presets = JSON.parse(this.sim.weather_presets()), of = JSON.stringify;
      const said = presets.find(p => Object.entries(p[1]).every(([k, v]) => of(w[k]) === of(v)));
      const unit = f => ({ deg: '°', 'deg C': ' °C', '': '' })[f.unit] ?? ` ${f.unit}`, show = f => v => f.name === 'day' ? new Date(2026, 0, v).toLocaleDateString('en', { month: 'long', day: 'numeric' }) : `${fix(v, f.step >= 1 ? 0 : f.step < 0.1 ? 2 : 1)}${unit(f)}`;
      const wide = 480, X = h => 14 + h / 24 * (wide - 28), Y = up => 96 - up * 1.2, points = Array.from({ length: 97 }, (_, k) => k / 4).map(h => [X(h), Y(sun(h, w.day).up)]);
      const now = () => { const s = sun(w.hour, w.day); return `<circle cx="${X(w.hour)}" cy="${Y(s.up)}" r="8" fill="${s.up > 0 ? '#f0a020' : 'var(--context)'}" stroke="var(--bg)" stroke-width="2"/><text x="${clamp(X(w.hour), 60, wide - 60)}" y="${s.up > 45 ? Y(s.up) + 24 : Y(s.up) - 13}" text-anchor="middle" style="paint-order: stroke; stroke: var(--bg); stroke-width: 5px">${clock(w.hour)}, ${s.up > 0 ? `${fix(s.up, 0)}° high in the ${['north', 'northeast', 'east', 'southeast', 'south', 'southwest', 'west', 'northwest'][Math.round(s.from / 45) % 8]}` : 'below the horizon'}</text>`; };
      el.insertAdjacentHTML('beforeend', `<h2>Weather and time of day</h2><div class="choices">${presets.map(([n, , what], k) => `<button type="button" data-preset="${k}" title="${what}" aria-pressed="${said === presets[k]}">${n}</button>`).join('')}</div><p><small>${said ? said[2] : 'Your own weather.'}</small></p>
        <h3>The sun</h3><svg class="throw" viewBox="0 0 ${wide} 128"><path d="M0 96H${wide}" stroke="var(--rule)" stroke-width="1.5"/><path d="M${points.map(p => p.map(v => v.toFixed(1)).join(' ')).join('L')}" fill="none" stroke="var(--ink3)" stroke-width="1.5" stroke-dasharray="4 4"/>${[0, 6, 12, 18, 24].map(h => `<text x="${X(h)}" y="122" text-anchor="middle">${h} h</text>`).join('')}<g data-sun>${now()}</g></svg>
        <p><small>Drag the sun. ${(fields.find(f => f.name === 'hour') || {}).help || ''}</small></p>
        ${fields.filter(f => f.name !== 'hour').map(f => slider(f.name, f.label, w[f.name] ?? 0, f.min, f.max, f.step, show(f), f.help)).join('')}`);
      const put = some => { this.setWeather(some); keep('weather', this.weather); };
      let due;
      const soon = some => { Object.assign(this.weather, some); clearTimeout(due); due = setTimeout(() => put({}), 60); }; // The air takes a moment to make: not for every step of a slider
      this.listen(el, (k, v) => { soon({ [k]: v }); const f = fields.find(q => q.name === k); if (k === 'day') setTimeout(draw, 80); return show(f)(v); });
      el.querySelectorAll('[data-preset]').forEach(b => { b.onclick = () => { put(presets[+b.dataset.preset][1]); if (this.ready) this.prepare(); draw(); }; });
      const svg = el.querySelector('svg');
      let held = false;
      const at = e => { const r = svg.getBoundingClientRect(); soon({ hour: Math.round(12 * clamp(((e.clientX - r.left) / r.width * wide - 14) / (wide - 28) * 24, 0, 23.95)) / 12 }); el.querySelector('[data-sun]').innerHTML = now(); };
      svg.onpointerdown = e => { held = true; svg.setPointerCapture(e.pointerId); at(e); };
      svg.onpointermove = e => held && at(e);
      svg.onpointerup = () => { held = false; };
    },

    ///// The controls

    settingsSheet(el, draw) {
      const C = this.controls, p = this.prefs, s = C.set, pads = C.pads(), names = { elevator: 'elevator', rudder: 'turn', throttle: 'throttle' }, at = C.layout().map(q => names[q] || 'nothing'), share = v => `${fix(100 * v, 0)}%`;
      el.insertAdjacentHTML('beforeend', `<h2>Settings</h2>
        <h3>Joystick, gamepad, or RC transmitter</h3>
        ${pads.length ? pads.map((p, k) => `<p><b>${this.kit.esc(Controls.name(p.id))}</b> ${C.devices[p.id] ? 'is set up.' : p.mapping === 'standard' ? 'works as it is.' : 'is not set up yet.'} <button type="button" data-setup="${k}">${C.devices[p.id] || p.mapping === 'standard' ? 'Set it up again' : 'Set it up'}</button>${C.devices[p.id] ? ` <button type="button" data-turn="elevator" data-pad="${k}">Reverse elevator</button> <button type="button" data-turn="rudder" data-pad="${k}">Reverse turn</button>` : ''}</p>${C.map(p) ? this.buttonsOf(p, k) : ''}`).join('') : '<p>None found. Plug it into USB, then move a stick or press a button: the browser shows it only after that. An RC transmitter must be in joystick mode (with EdgeTX or OpenTX, choose “USB Joystick (HID)” when you plug it in).</p>'}
        ${pads.length || this.thumbs ? `<p>${choices('mode', [1, 2, 3, 4].map(m => [m, `Mode ${m}`]), s.mode)} Turn with ${choices('stick', [['aileron', 'the aileron stick'], ['rudder', 'the rudder stick']], s.turn)}<br><small>Left stick: up and down ${at[0]}, sideways ${at[1]}. Right stick: up and down ${at[2]}, sideways ${at[3]}. Feather has no ailerons: its V-tail turns it.</small></p>
        ${slider('expo', 'Expo', s.expo, 0, 0.9, 0.05, share, 'Makes the stick gentler near the middle, and the same at full stick.')}${slider('deadZone', 'Dead zone', s.deadZone, 0, 0.15, 0.01, share, 'For sticks that do not quite return to the middle.')}` : ''}
        <h3>Airplane</h3>
        ${slider('trim', 'Trim speed', +this.trimmed.toFixed(2), 2.1, 5, 0.05, v => `${fix(v, 2)} m/s`, 'The speed that it flies when you let go of the stick. “Aided” holds it; otherwise the elevator is trimmed for it. Least sink is slower, but there gusts stall it, and the motor lifts the nose further.')}
        ${slider('rate', 'Full travel', s.rate, 0.3, 1, 0.05, share, 'How far the control surfaces move at full stick.')}
        ${slider('gyro', 'Gyro sensitivity', this.prefs.gyro ?? GYRO, 0, 125, 5, v => fix(v, 0), 'Of “Damped”. The stabilizer SR3X on Feather’s receiver board (MXL-RX62E-G) has it from 0 to 125, in two sets that a switch on the transmitter chooses between: 45 and 65 as it comes. How far 100 moves the surfaces is not published. Here it is 0.6% of full stick for each degree per second, as in FlightStab, a similar stabilizer whose code is public.')}
        <h3>Picture</h3>${choices('picture', [['', 'Automatic'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']], p.picture)}<p><small><span data-now>${this.pictured()}</span><br>${p.picture ? 'The number of pixels follows' : 'The level and the number of pixels follow'} what your graphics card can draw in time. The ground stays as detailed as when the simulator started: to change that, end it and start again.</small></p>
        <h3>Sound</h3>${slider('volume', 'Volume', p.volume, 0, 1, 0.05, v => `${fix(100 * v, 0)}%`)}${tick('vario', 'A tone for the energy rate', p.vario, 'Like a variometer in a glider: it beeps while the airplane gains energy, faster and higher the more it gains, and hums low when it loses much.')}
        <p><button type="button" data-do="end">End the simulator</button></p>`);
      this.listen(el, (k, v) => { if (k === 'trim') { this.trimSpeed = v; this.trimTo(v); return `${fix(v, 2)} m/s`; } if (k === 'volume') { p.volume = this.sound.volume = v; if (this.sound.on) this.sound.start(); this.save(); return `${fix(100 * v, 0)}%`; } if (k === 'vario') { p.vario = this.sound.vario = v; return this.save(); } if (k === 'gyro') { this.prefs.gyro = v; this.sim.set_help(this.helped, this.trimmedFor, v); this.save(); return fix(v, 0); } s[k] = v; C.save(); return `${fix(100 * v, 0)}%`; });
      const on = (name, f) => el.querySelectorAll(`[data-${name}]`).forEach(b => { b.onclick = () => { f(b.dataset[name], b); draw(); }; });
      on('mode', v => { s.mode = +v; C.save(); this.rethumb(); }); on('stick', v => { s.turn = v; C.save(); this.rethumb(); });
      on('turn', (q, b) => { const m = C.devices[pads[+b.dataset.pad].id][q]; m.way *= -1; C.save(); });
      el.querySelectorAll('[data-picture]').forEach(b => { b.onclick = () => { p.picture = b.dataset.picture; this.sim.hold_pace(p.picture, most(this.canvas.width, this.canvas.height)); this.watch(); this.save(); draw(); }; });
      el.querySelectorAll('[data-setup]').forEach(b => { b.onclick = () => { this.setup = new Controls.Setup(C, pads[+b.dataset.setup].id); this.setupShown = null; }; });
      el.querySelectorAll('[data-button]').forEach(q => { q.onchange = () => { const p = pads[+q.dataset.pad], m = { ...C.map(p), buttons: { ...C.map(p).buttons } }; if (q.value === '') delete m.buttons[q.dataset.button]; else m.buttons[q.dataset.button] = +q.value; C.devices[p.id] = m; C.save(); }; });
      const seen = pads.map(p => p.id).join();
      clearInterval(this.looking);
      this.looking = setInterval(() => { if (this.sheetName !== 'settings' || this.setup) return clearInterval(this.looking); if (C.pads().map(p => p.id).join() !== seen) draw(); }, 700); // Plugged in while the sheet is open
    },
    buttonsOf(pad, k) {
      const m = this.controls.map(pad).buttons || {};
      if (!pad.buttons.length) return '';
      return `<p><small>Buttons: ${[['launch', 'launch'], ['view', 'view'], ['back', 'back 5 s'], ['pause', 'pause'], ['trim', 'trim speed']].map(([q, text]) => `<label>${text} <select data-button="${q}" data-pad="${k}"><option value="">–</option>${pad.buttons.map((_, i) => `<option value="${i}" ${m[q] === i ? 'selected' : ''}>${i + 1}</option>`).join('')}</select></label>`).join(' ')}</small></p>`;
    },
    rethumb() { if (this.thumbs) { this.thumbs(); this.thumbs = this.controls.thumbs(this.over); } },
    // The device's setting up, a step each frame
    stepSetup() {
      const S = this.setup, how = S.step(), pad = S.pad(), el = this.sheetBox;
      if (!el) return;
      const key = `${S.at}|${how}`;
      if (key !== this.setupShown) {
        this.setupShown = key;
        el.innerHTML = `<button type="button" class="close" data-do="close" title="Key Esc">Close</button><h2>Setting up ${this.kit.esc(Controls.name(S.id))}</h2><meter min="0" max="1" value="${S.share}" style="width:100%"></meter><p class="hint" style="font-size:18px">${how === 'lost' ? 'It is gone. Plug it in again.' : S.ask.text}</p>${how === 'round' ? '<p><button type="button" data-ready><b>Done</b></button></p>' : ''}<p><small>What it says now:</small></p><div data-axes></div>`;
        const ready = el.querySelector('[data-ready]');
        if (ready) ready.onclick = () => { S.done(); this.setup = null; this.sheet('settings'); this.sheet('settings'); };
      }
      if (pad) el.querySelector('[data-axes]').innerHTML = pad.axes.map((v, k) => `<div class="row"><span>Axis ${k + 1}</span><progress max="2" value="${clamp(v + 1, 0, 2)}" style="width:100%"></progress><output>${fix(v, 2)}</output></div>`).join('');
    },

    ///// Lessons

    lessonsSheet(el) {
      el.insertAdjacentHTML('beforeend', `<h2>Lessons</h2><p>They build on one another. Each sets the weather and the start, tells you what to do while you fly, and measures the result.</p>${LESSONS.map(l => (this.passed[l.id] ? { ...l, ...l.again } : l)).map((l, k) => `<div class="lesson"><b>${this.passed[l.id] ? '<span class="passed" title="Passed">✓</span>' : k + 1}</b><span><b>${l.name}</b></span><button type="button" data-lesson="${l.id}">Start</button><small>${l.aim}</small></div>`).join('')}`);
    },

    ///// The debrief

    debriefSheet(el) {
      const q = this.log, n = q.length;
      if (n < 20) return el.insertAdjacentHTML('beforeend', '<h2>Debrief</h2><p>Nothing to show yet: fly for a few seconds first.</p>');
      const { chart, theme, plotDiv } = this.kit, t = theme(), last = q[n - 1], air = q.filter(p => p.phase === 1), time = q.map(p => p.time);
      const mean = k => air.reduce((s, p) => s + p[k], 0) / Math.max(1, air.length), top = q.reduce((a, p) => (p.height > a.height ? p : a));
      // The five seconds that gained the most, and those that lost the most
      const over = 50, spans = air.map((p, k) => (k >= over ? { p, rate: (p.energy - air[k - over].energy) / (p.time - air[k - over].time) } : null)).filter(Boolean);
      const best = spans.reduce((a, s) => (!a || s.rate > a.rate ? s : a), null), worst = spans.reduce((a, s) => (!a || s.rate < a.rate ? s : a), null);
      const say = (s, what) => (s ? `<li><b>${signed(s.rate, 2)} m/s</b> in the five seconds up to ${fix(s.p.time, 0)} s: ${what(s.p)}</li>` : '');
      const why = p => { const parts = [[p.push, 'the motor'], [Math.abs(p.netto), p.netto > 0 ? 'rising air' : 'sinking air'], [p.drain, p.airspeed > 1.35 * this.known.least.V ? 'the drag of flying fast' : Math.abs(p.bank) > 35 ? 'the drag of a steep turn' : 'drag']]; return parts.reduce((a, b) => (b[0] > a[0] ? b : a))[1]; };
      el.insertAdjacentHTML('beforeend', `<h2>Debrief</h2><div class="cards">${[['In the air', `${fix(air.length / 10, 0)} s`], ['Greatest height', `${fix(top.height, 1)} m`], ['Mean airspeed', `${fix(mean('airspeed'), 2)} m/s`], ['Speed of least sink', `${fix(this.known.least.V, 2)} m/s`], ['Lost to drag', `${fix(mean('drain'), 2)} m/s`], ['From the air', `${signed(mean('netto'), 2)} m/s`], ['From the motor', `${signed(mean('push'), 2)} m/s`], ['Charge used', `${fix(last.charge_used, 0)} mAh`]].map(([a, b]) => `<div class="card"><h3>${a}</h3><div class="big">${b}</div></div>`).join('')}</div>
        <ul class="plain">${say(best, p => (best.rate > 0 ? `the largest gain, by ${p.push > 0.2 ? 'the motor' : 'rising air'}` : 'the smallest loss'))}${say(worst, p => (worst.rate < 0 ? `the largest loss, mainly by ${why(p)}` : 'the smallest gain'))}</ul><div data-over></div><h3>The track</h3><div data-track></div><p><button type="button" data-do="csv">Save the flight as CSV</button></p>`);
      const line = (k, color, name, dash) => ({ type: 'scatter', mode: 'lines', x: time, y: q.map(p => p[k]), line: { color, width: 1.8, dash }, name, hovertemplate: `%{y:.2f}<extra>${name}</extra>` });
      const mark = [best, worst].filter(Boolean).map((s, k) => ({ type: 'line', yref: 'domain', x0: s.p.time, x1: s.p.time, y0: 0, y1: 1, line: { color: k ? t.a : t.b, width: 1, dash: 'dot' } }));
      chart(plotDiv(el.querySelector('[data-over]')), { xtitle: 'Time [s]', panelPx: 130, mr: 20, x: { range: [0, last.time] }, panels: [
        { title: 'Height above the ground, and energy height above the launch (dashed) [m]', traces: [line('height', t.a, 'Height'), line('energy', t.b, 'Energy height', 'dash')], y: {}, shapes: mark },
        { title: 'Airspeed [m/s]', traces: [line('airspeed', t.a, 'Airspeed')], y: {}, shapes: [] },
        { title: 'Energy rate [m/s], and the part from the air (dashed)', traces: [line('vario', t.b, 'Energy rate'), line('netto', t.a, 'Air', 'dash')], y: {}, shapes: [] },
        { title: 'Bank [°]', traces: [line('bank', t.a, 'Bank')], y: {}, shapes: [] },
      ] });
      const box = plotDiv(el.querySelector('[data-track]')), axis = extra => ({ gridcolor: t.rule || '#8884', zerolinecolor: t.ctx, color: t.ink2, ...extra });
      Plotly.react(box, [
        { type: 'scatter', mode: 'markers', x: q.map(p => p.x), y: q.map(p => p.y), marker: { size: 4, color: q.map(p => p.vario), cmin: -0.6, cmax: 0.6, colorscale: [[0, '#1f77d0'], [0.5, '#a9b0b8'], [1, '#e06a10']], colorbar: { title: { text: 'Energy<br>rate<br>[m/s]' }, thickness: 12, tickfont: { color: t.ink2 } } }, text: q.map(p => `${fix(p.time, 0)} s, ${fix(p.height, 0)} m high`), hovertemplate: '%{text}<extra></extra>', name: 'Track' },
        { type: 'scatter', mode: 'markers+text', x: [0], y: [0], text: ['launch'], textposition: 'top center', marker: { symbol: 'x', size: 9, color: t.ink }, textfont: { color: t.ink }, hoverinfo: 'skip' },
      ], { height: 380, margin: { l: 52, r: 10, t: 10, b: 44 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { color: t.ink2, size: 12 }, showlegend: false, xaxis: axis({ title: { text: 'East [m]' } }), yaxis: axis({ title: { text: 'North [m]' }, scaleanchor: 'x' }) }, this.kit.CONFIG);
    },
    csv() {
      const head = KEEP.map(k => (UNITS[k] ? `${k} [${UNITS[k]}]` : k)).join(','), rows = this.log.map(p => KEEP.map(k => +(+p[k]).toFixed(4)).join(','));
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([[head, ...rows].join('\n')], { type: 'text/csv' }));
      a.download = 'feather-flight.csv';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
    },
  });
})();
// The card of the forces' view: what is shown along the span and on the surface, its scales and colors, and the numbers that matter. It extends the flight of flight.js;
// the module draws the rest (sim/app/src/forces.rs).
'use strict';
(function () {
  const { Flight } = window.FeatherSimulator, { fix, signed } = window.FeatherParts;
  const ALONG = [['', 'None'], ['lift', 'Lift', 'The force on each strip of the wing and the tail, and on the pod and boom, for each meter of length. The curtain points the way that the force pushes'], ['profile', 'Profile drag', 'The drag of the wing’s and tail’s own sections: the air’s friction, and the pressure behind what it does not follow. The curtain goes back from the rear edge, and down from the pod and the boom, where the folded propeller and the cooling air stand out'], ['induced', 'Induced drag', 'The price of lift: the wing leaves air sinking behind it, and flies in that, so its lift tilts back. The curtain goes back from the rear edge']];
  const WALL = [['', 'None'], ['pressure', 'Pressure', 'How far the air’s pressure on the surface is above or below that of the air around. Blue sucks, orange pushes. On the pod and the boom it is an estimate'], ['shear', 'Friction', 'How hard the air rubs along the surface (wall shear stress). Where it is pink, the air at the surface runs forward: the flow has come off there. In a good glide that is a narrow bubble, behind which it lies on again. On the pod and the boom it is an estimate'], ['stall', 'Stall', 'Where the flow has come off for good, up to the rear edge. Some of that at the rear is usual in slow flight. As it spreads forward, lift is lost: the stall']];
  const seg = (name, list, now) => `<span class="seg" role="group">${list.map(([v, text, what]) => `<button type="button" data-${name}="${v}" aria-pressed="${v === now}" ${what ? `data-tip="${text}|${what}."` : ''}>${text}</button>`).join('')}</span>`;
  const row = (name, key, what) => `<tr data-tip="${name}|${what}"><th>${name}</th><td data-n="${key}"></td></tr>`;

  Object.assign(Flight.prototype, {
    forcesChoices() { return `<div class="of">Along the span ${seg('along', ALONG, this.prefs.along)}</div><div class="of">On the surface ${seg('wall', WALL, this.prefs.wall)}</div>`; },
    forcesCard(on) {
      const { box, prefs } = this;
      this.tip(null); // Not of a card that has gone
      if (this.forced) this.forced.remove();
      this.forced = null;
      if (!this.choosing) {
        this.choosing = true;
        box.addEventListener('click', e => {
          const q = (e.target.closest('button') || e.target).dataset, name = 'along' in q ? 'along' : 'wall' in q ? 'wall' : null;
          if (!name) return;
          prefs[name] = q[name];
          this.save();
          box.querySelectorAll(`[data-${name}]`).forEach(b => b.setAttribute('aria-pressed', b.dataset[name] === q[name]));
          this.sim.set_forces(prefs.along, prefs.wall);
        }, { signal: this.off.signal });
      }
      if (!on) return;
      this.sim.set_forces(prefs.along, prefs.wall);
      const el = this.forced = document.createElement('div');
      el.className = 'glass forces';
      el.innerHTML = `<button type="button" class="close" data-do="forces" title="Key F">Close</button><h3>Forces</h3>${this.forcesChoices().replace('</div><div', '<small data-curtain></small></div><div')}<div data-colors></div>
        <p class="wait">They show once Feather flies.</p><div class="flies"><table><tr><th colspan="2">Lift [mN]</th><th colspan="2">Drag [mN]</th></tr></table><div class="two"><table>${row('Wing', 'l0', 'What the wing carries. 1 mN is the weight of a tenth of a gram.')}${row('Tail', 'l1', 'Below zero it pushes down: that holds the nose up against the weight, which is ahead of the wing’s lift.')}${row('Body', 'l2', 'Of the pod and the boom: nearly nothing.')}${row('Weight', 'w', 'The white arrow.')}</table>
        <table>${row('Wing’s sections', 'd0', 'Profile drag: friction on the skin, and the pressure behind what the air does not follow.')}${row('Wing’s lift', 'd1', 'Induced drag: the lift tilts back, as the wing flies in the sinking air that it leaves. With the motor on, the propeller’s stream changes it too.')}${row('Tail', 'd2', 'All of its drag.')}${row('Pod, boom', 'd3', 'Friction on them, and the small parts that stand in the air.')}</table></div>
        <p data-tip="Center of gravity|The black and white disk. The ring behind it is the neutral point: where the lift that a small gust adds acts. As long as it is behind, a gust from below lowers the nose, and the airplane steadies itself. The share is of the wing’s mean width, front to back.">Center of gravity <b data-n="m"></b> ahead of the neutral point</p></div>`;
      this.over.append(el);
      this.eased = {};
      this.tellForces();
    },
    tellForces() {
      const el = this.forced, hand = this.ready, t = JSON.parse(this.sim.forces());
      this.sim.show('forces', !hand); // In the hand it does not fly, as the instruments have it
      // Between what is asked at the top and the sticks at the bottom
      const top = this.tellBox.offsetTop + this.tellBox.offsetHeight + (this.tellBox.offsetHeight ? 6 : 0), sticks = this.$('.sticks');
      el.style.top = `${top}px`;
      el.style.maxHeight = `${(sticks.offsetHeight ? sticks.offsetTop : this.stage.clientHeight) - top - 6}px`;
      el.classList.toggle('waits', hand || !t);
      if (hand || !t) return;
      const ease = (k, v) => (this.eased[k] = this.eased[k] == null ? v : this.eased[k] + 0.3 * (v - this.eased[k])), say = (k, text) => { const q = el.querySelector(`[data-n=${k}]`); if (q.textContent !== text) q.textContent = text; };
      t.lifts.forEach((v, k) => say(`l${k}`, signed(1000 * ease(`l${k}`, v), 0)));
      t.drags.forEach((v, k) => say(`d${k}`, fix(1000 * ease(`d${k}`, v), 1)));
      say('w', fix(1000 * t.weight, 0));
      say('m', `${fix(100 * t.margin, 0)}%`);
      const curtain = t.curtain && this.prefs.along ? `10 cm of the curtain: ${t.curtain < 0.1 ? `${fix(1000 * t.curtain, t.curtain < 0.01 ? 1 : 0)} mN` : `${fix(t.curtain, 1)} N`} on each meter` : '';
      if (curtain !== this.curtained) el.querySelector('[data-curtain]').textContent = this.curtained = curtain;
      const key = JSON.stringify(t.wall);
      if (key === this.colored && el.querySelector('[data-colors]').innerHTML) return;
      this.colored = key;
      const [low, high, stops] = t.wall || [], much = v => (high >= 1 ? fix(v, high < 10 && v % 1 ? 1 : 0) : fix(1000 * v, 0)), unit = high >= 1 ? 'Pa' : 'mPa', zero = 100 * -low / (high - low), ends = (stops || '').match(/rgb\([^)]*\)/g);
      el.querySelector('[data-colors]').innerHTML = !t.wall ? '' : this.prefs.wall === 'stall' ? `<div class="ends"><i style="background:${ends[0]}"></i>follows the surface <i style="background:${ends.at(-1)}"></i>has come off</div>`
        : `<div class="colors" style="background: linear-gradient(90deg, ${stops})"></div><div class="marks"><span>${low < 0 ? '−' : ''}${much(-low)}</span><span style="left:${zero}%">0</span>${[0.25, 0.5, 0.75].filter(f => this.prefs.wall === 'shear' && f !== 0.25 && f !== 0.75).map(f => `<span style="left:${zero + f * (100 - zero)}%">${much(f * high)}</span>`).join('')}<span>${much(high)} ${unit}</span></div><small>${this.prefs.wall === 'pressure' ? 'sucks · as the air around · pushes' : 'pink: the air at the surface runs forward'}</small>`;
    },
  });
})();
// The keys on a drawn keyboard, in a color for each thing that they are for: once over the first launch, and then with key K. Keys that are pressed light up on it, and
// Space launches. It extends the flight of flight.js.
'use strict';
(function () {
  const { Flight } = window.FeatherSimulator, { Controls } = window.FeatherParts;
  // What a key is for: its color (page.css) and, on the key, what it does
  const USED = {
    w: ['steer', 'nose down'], s: ['steer', 'nose up'], a: ['steer', 'left'], d: ['steer', 'right'],
    arrowup: ['steer', 'nose down', '↑'], arrowdown: ['steer', 'nose up', '↓'], arrowleft: ['steer', 'left', '←'], arrowright: ['steer', 'right', '→'],
    shiftleft: ['motor', 'more power', 'Shift'], controlleft: ['motor', 'less power', 'Ctrl'], x: ['motor', 'motor off'], ' ': ['motor', 'launch, then hold it to climb', 'Space'],
    c: ['mouse', 'by mouse'], 1: ['see', 'ground'], 2: ['see', 'chase'], 3: ['see', 'onboard'], 4: ['see', 'around'], t: ['steer', 'gyro'], f: ['see', 'forces'], r: ['see', 'air'], p: ['time', 'pause'], b: ['time', 'go back'],
  };
  const MORE = [['E', 'more power'], ['Q', 'less'], ['Z', 'full power: only “Aided” holds it'], ['.', 'trim nose up'], [',', 'nose down'], ['/', 'trim anew'], ['O', 'one step forward'], ['V', 'next view'], ['+ −', 'zoom'], ['H', 'hide the instruments'], ['L', 'lessons'], ['J', 'debrief'], ['N', 'sound'], ['M', 'full screen'], ['K', 'this keyboard']];
  const KINDS = [['steer', 'Steer'], ['motor', 'Motor'], ['mouse', 'Mouse'], ['see', 'See'], ['time', 'Time']];
  const U = 58; // [px] From key to key
  // Rows of [key, its width in keys]; null: a gap
  const ROWS = [
    [0, [['`', 1], ...'1234567890-='].map(k => (Array.isArray(k) ? k : [k, 1]))],
    [1.5, [...'qwertyuiop[]'].map(k => [k, 1])],
    [1.75, [...'asdfghjkl;\''].map(k => [k, 1])],
    [0, [['shiftleft', 2.25], ...[...'zxcvbnm,./'].map(k => [k, 1])]],
    [0, [['controlleft', 1.5], ['', 1.1], ['', 1.1], [' ', 6.2], ['', 1.1], ['', 1.25]]],
  ];
  const ARROWS = [['arrowup', 14.6, 3], ['arrowleft', 13.6, 4], ['arrowdown', 14.6, 4], ['arrowright', 15.6, 4]];

  function keyboard() {
    const cap = (k, x, y, w = 1) => {
      const [kind, does, name = k.toUpperCase()] = USED[k] || [], [px, py, pw, ph] = [x * U + 2, y * U + 2, w * U - 4, U - 4], middle = px + pw / 2;
      return kind ? `<g class="${kind}" data-key="${k}"><rect x="${px}" y="${py}" width="${pw}" height="${ph}" rx="7"/><text x="${middle}" y="${py + 24}" class="name">${name}</text><text x="${middle}" y="${py + 42}">${does}</text></g>` : `<rect x="${px}" y="${py}" width="${pw}" height="${ph}" rx="7"/>`;
    };
    const rows = ROWS.map(([x, keys], y) => { let at = x; return keys.map(([k, w]) => { const s = cap(k, at, y, w); at += w; return s; }).join(''); }).join('');
    // The mouse: its picture, and what it does without a key
    const [x, y] = [14.15 * U, 4];
    const mouse = `<g class="see"><path d="M${x} ${y + 40}v-12a26 26 0 0 1 52 0v44a26 26 0 0 1-52 0z"/><path d="M${x + 26} ${y + 14}v16" class="wheel"/><text x="${x + 60}" y="${y + 26}" class="by">wheel: zoom</text><text x="${x + 60}" y="${y + 66}" class="by">drag: look round</text></g>`;
    return `<svg class="keyboard" viewBox="0 0 ${17.2 * U} ${5 * U}" role="img" aria-label="The keys: ${Object.values(USED).map(([, does], i) => `${Object.keys(USED)[i].trim() || 'space'} ${does}`).join(', ')}">${rows}${ARROWS.map(a => cap(...a)).join('')}${mouse}</svg>`;
  }

  Object.assign(Flight, { keyboard, cap: (kind, name) => `<kbd class="${kind}">${name}</kbd>` });
  Object.assign(Flight.prototype, {
    keys(on) {
      if (this.keyed) this.keyed.remove();
      this.keyed = null;
      this.prefs.knows = true;
      this.save();
      if (!on) return this.stage.focus({ preventScroll: true });
      const el = this.keyed = document.createElement('div');
      el.className = 'glass keys';
      el.innerHTML = `<button type="button" class="close" data-do="keys" title="Key Esc">Close</button><div class="kinds">${KINDS.map(([kind, name]) => `<span class="${kind}">${name}</span>`).join('')}</div>${keyboard()}<div class="bar">${this.ready ? `<button type="button" data-do="throw"><b>Launch</b> ${Flight.cap('motor', 'Space')}</button>` : ''}${this.before ? '' : `<button type="button" data-do="full">Full screen ${Flight.cap('see', 'M')}</button>`}</div>
        <details><summary>More keys</summary><p>${MORE.map(([k, v]) => `<span><kbd>${k}</kbd> ${v}</span>`).join('')}</p></details>`;
      this.stage.append(el);
    },
    // A key goes down or up on the drawing
    lit(k, on) { const q = this.keyed && [...this.keyed.querySelectorAll('[data-key]')].find(g => g.dataset.key === k); if (q) q.classList.toggle('down', on); },
  });
})();
