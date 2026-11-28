# StencilPath

StencilPath is an original-image workbench for checking hand-cut paper stencils on a black backboard. It retains genuinely measured pixels and independent acquisition masks.

Open sample stencil K-6 or import separate same-grid specimens. Use **Stencil window ledger** to mark and save a local blueprint on the original. Define the entry and exit in the original coordinate system when setting up a custom sample. The preview shows real paper and open locations. In **Aperture clearance**, select the actual saved window on a different image. Enter an odd centered gauge width. The ordinary check reports whether the gauge fits and can travel in the currently photographed cutout, preserving the open count, paper count and detector coverage. **Native stencil section** shows individual runs of native paper, cutout and unavailable source along a row.

The independent backing tools remeasure a physically fixed backing patch, native paper residue groups, backing bands and same-grid appearance. The stitch workbench plans a minimum-thread single circuit from a work order, records only the labels protected by the chosen circuit, then verifies an independent backing photograph against every allowed thread read hole. The workbench includes original inspection layers, verified measurements and evidence exchange.

K-6 is a procedural example. Native photo and capture masks are separate, and input exposures must already share orientation and pixel spacing. Start with `docker compose up -d` and open `http://127.0.0.1:8251`. The capture viewer, visualization, ordinary photometry and archive framework are reused. The stencil and backing checks are specific to this product.
