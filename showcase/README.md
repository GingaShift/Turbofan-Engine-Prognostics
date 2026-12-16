# Turbofan visualization

[Film](../docs/turbofan.mp4) · [4K still](../docs/turbofan.png) · [Animated GLB](../docs/turbofan.glb) · [Group report](../report/Report_Group_GOMES-ELFASSY-PAE-FRAYSSE.pdf)

## Run the viewer

From the repository root, serve the prebuilt [site](../docs/) on the loopback interface.

```sh
python -m http.server 8080 --bind 127.0.0.1 --directory docs
```

Open [the viewer](http://127.0.0.1:8080/). Use **Ctrl+C** to stop the server. No training environment or package installation is needed for viewing. Opening the HTML directly from disk can block ES modules and data loading.

- Drag or use the arrow keys on the canvas to rotate. Pinch, scroll or use **+** and **−** to zoom. **↺** restores the camera.
- Switch between transparent, solid and wireframe modes. Choose an assembly under **Full engine** to isolate it. **Sensors** toggles the two schematic measurement locations.
- Move the cycle slider to freeze the traces. Press play to resume. Reduced-motion mode starts paused. A still and the results remain available without WebGL 2.
- Under **Official FD001 test**, switch metrics or select any engine from 001 to 100. The report and repository links open GitHub.

The site uses relative asset paths. The `docs/` directory is ready to serve as the project’s GitHub Pages root after approval. No deployment workflow is installed. The viewer fetches only local assets until a visitor follows an external link.

## What the animation shows

The model is an original engineering illustration in arbitrary units. The two spools, blade counts, dimensions, station positions, casing cut and speeds are illustrative. This is not a validated physical digital twin. NASA provides the simulated dataset. No sponsorship or endorsement is implied.

| Display | Data source |
|---|---|
| S03 (T30) and S04 (T50) | [FD001 training file](../data/raw/CMAPSSData/train_FD001.txt), unit 001, cycles 1–192, unmodified sensor values with separate display ranges |
| RUL trajectory | [Saved development predictions](../report/results/m4_development/predictions.csv), same unit and cycles, `m3_stacking` out-of-fold predictions in cycles |
| Test comparison and individual errors | [Official metrics](../report/results/m4_official_test/metrics.csv), [paired bootstrap intervals](../report/results/m4_official_test/bootstrap_95ci.csv) and [100 final endpoints](../report/results/m4_official_test/predictions.csv) |

The film interpolates the position of a cursor between samples. The viewer displays one recorded cycle at a time. Training engine 001 and test engine 001 belong to separate sets. The camera, spools and pulses run on a presentation clock, independent of the sensor values. The exported [data snapshot](../docs/data.json) contains no model weights.

## Edit and rebuild

The [geometry generator](../docs/model.js) defines the lathed profiles, swept airfoils, vane counts, fasteners, ducts, shafts and sensor anchors. The [Three.js renderer](../docs/renderer.js) handles instancing, analytic wire lines, lighting, cutaways and motion. The [film script](film.js) adds the camera timing, leaders, labels and traces. The [site controls](../docs/app.js) are independent of frame capture.

Import the GLB into a glTF 2.0 editor such as Blender to edit meshes and the two animated spool groups. Repeated parts share geometry. The GLB uses standard materials. The custom wire shading, dynamic cutaway and data overlays live in the browser renderer. Save manual GLB edits under a different name before rebuilding.

The optional build tools use Node.js 24 and the [locked npm packages](package-lock.json). Frame capture uses a local Chrome installation with WebGL 2, FFmpeg 7.1 with libx264 and Gifsicle 1.96 on the executable search path. To select other executable locations, set `FFMPEG` and `GIFSICLE` to absolute paths. On Windows the binaries are also available from `imageio-ffmpeg==0.6.0` and `gifsicle-bin==1.96.4` in a separate tools environment. Text rendering uses Segoe UI and Consolas with system fallbacks.

```sh
cd showcase
npm ci
npm run build
npm run still
npm run render
npm test
```

- [Build](build.mjs) regenerates the data snapshot, the animated GLB and the local [Three.js bundle](../docs/vendor/three.js) with its [MIT notice](../docs/vendor/THREE-LICENSE.txt). It only reads the scientific files.
- [Render](render.mjs) writes the 4K PNG, 2560 × 1440 H.264 film, [960 × 540 WebP](../assets/readme/turbofan.webp) and [768 × 432 GIF](../assets/readme/turbofan.gif). The ten-second loop samples 300 film frames and 125 GIF frames independently, excluding the repeated endpoint. The smaller WebP uses 150 frames from the film. The low spool turns halfway with even, rotationally symmetric blade rows. The high spool completes one revolution. Scratch frames occupy roughly 1.3 GB in ignored `showcase/.render/`. They can be removed after checking the exports.
- [Verification](verify.mjs) compares the exported samples with their sources, validates glTF, decodes the film and GIF, measures loop continuity, follows internal README paths and tests the viewer. For the extended browser checks, install Edge and Chrome locally, run `npx playwright install firefox webkit`, then `npm test -- --all`. These checks use local servers only.

